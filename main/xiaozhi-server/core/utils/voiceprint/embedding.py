"""声纹特征提取引擎（基于 sherpa-onnx 的 CAM++ 说话人确认模型）。

设计要点（与 core/utils/video/pipeline.py 的进程级单例风格保持一致）：
- 模型只加载一次，全进程共享；多连接并发调用通过 threading.Lock 串行化
  （sherpa 的 extractor 不保证线程安全）。
- 不依赖 librosa / soundfile / torch / modelscope pipeline：
  仅用标准库 wave 解析 WAV，采样率转换交给 sherpa 内部完成
  （实测 8kHz 输入可自动重采样到 16kHz）。
- 模型缺失时能力探测返回 False 并给出可直接复制执行的下载命令，
  由上层决定是否降级；本模块不主动抛到调用栈外。

实测数据（Windows / CPU / num_threads=1 / 3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx）：
- 特征维度 192
- 2.3s 音频 211ms；4.2s 音频 301ms；5.6s 音频 399ms
- 特征向量未归一化（L2 范数约 12~15），本模块统一做 L2 归一化
"""
from __future__ import annotations

import io
import os
import threading
import wave
from typing import Optional

import numpy as np

from config.logger import setup_logging

TAG = __name__
logger = setup_logging()

# 官方模型下载地址（k2-fsa/sherpa-onnx 的 speaker-recongition-models 发布页，
# 注意 upstream 的 tag 拼写就是 recongition，不是 recognition）
DEFAULT_MODEL_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
    "speaker-recongition-models/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx"
)
DEFAULT_MODEL_FILE = "3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx"

# 音频下界：低于该时长（毫秒）认为不足以提取稳定特征
MIN_AUDIO_MS = 300


def _module_available(name: str) -> bool:
    """只查 spec，不真正 import，避免触发重型依赖的副作用。"""
    import importlib.util

    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def wav_bytes_to_float32(wav_bytes: bytes) -> tuple[np.ndarray, int]:
    """把 WAV 字节解析成 ([-1,1] float32 单声道采样, 采样率)。

    只支持标准 PCM WAV（本项目上报链路产出的就是 16kHz 单声道 16bit PCM）。
    多声道时取第一声道并告警；不做重采样，交给 sherpa 内部处理。
    """
    if not wav_bytes:
        raise ValueError("音频数据为空")

    with wave.open(io.BytesIO(wav_bytes), "rb") as wav_file:
        channels = wav_file.getnchannels()
        sample_width = wav_file.getsampwidth()
        sample_rate = wav_file.getframerate()
        frames = wav_file.readframes(wav_file.getnframes())

    if sample_width != 2:
        raise ValueError(f"只支持 16bit PCM WAV，当前位宽 {sample_width * 8}bit")

    samples = np.frombuffer(frames, dtype=np.int16)
    if channels > 1:
        logger.bind(tag=TAG).warning(
            f"声纹音频为 {channels} 声道，仅取第一声道参与识别"
        )
        samples = samples.reshape(-1, channels)[:, 0]

    return samples.astype(np.float32) / 32768.0, int(sample_rate)


def _normalize(vector: np.ndarray) -> np.ndarray:
    """L2 归一化；零向量原样返回，避免除零。"""
    vector = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-9:
        return vector
    return vector / norm


def download_model(model_dir: str, model_file: str = DEFAULT_MODEL_FILE) -> Optional[str]:
    """下载模型到 model_dir，成功返回绝对路径，失败返回 None（只打日志不抛出）。"""
    cache_dir = os.path.dirname(os.path.abspath(model_dir.rstrip("/\\") + "/x"))
    os.makedirs(cache_dir, exist_ok=True)
    target = os.path.join(model_dir, model_file)
    url = os.environ.get("VOICEPRINT_MODEL_URL") or DEFAULT_MODEL_URL

    try:
        import urllib.request

        logger.bind(tag=TAG).info(f"正在下载声纹模型（约 28MB）: {url}")
        tmp_path = target + ".part"
        urllib.request.urlretrieve(url, tmp_path)
        os.replace(tmp_path, target)
        logger.bind(tag=TAG).info(f"声纹模型下载完成: {target}")
        return target
    except Exception as exc:  # noqa: BLE001 - 下载失败统一降级
        part = target + ".part"
        if os.path.exists(part):
            try:
                os.remove(part)
            except OSError:
                pass
        logger.bind(tag=TAG).warning(
            f"声纹模型下载失败: {exc}\n"
            f"请手动下载后放到 {target}：\n"
            f"  curl -fL {url} -o {target}"
        )
        return None


class SpeakerEmbeddingEngine:
    """CAM++ 声纹特征提取器（进程级单例，线程安全）。"""

    def __init__(
        self,
        model_path: str,
        num_threads: int = 2,
        max_audio_ms: int = 6000,
        provider: str = "cpu",
    ):
        self.model_path = model_path
        self.num_threads = max(1, int(num_threads))
        self.max_audio_ms = max(MIN_AUDIO_MS, int(max_audio_ms))
        self.provider = provider
        self._lock = threading.Lock()
        self._extractor = None
        self.dim = 0
        self._load()

    def _load(self) -> None:
        import sherpa_onnx

        config = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=self.model_path,
            num_threads=self.num_threads,
            provider=self.provider,
            debug=False,
        )
        if not config.validate():
            raise RuntimeError(
                f"声纹模型配置校验失败（文件不存在或损坏）: {self.model_path}"
            )
        extractor = sherpa_onnx.SpeakerEmbeddingExtractor(config)
        # 注意：dim 是属性不是方法，写成 extractor.dim() 会 TypeError
        self._extractor = extractor
        self.dim = int(extractor.dim)

    @property
    def ready(self) -> bool:
        return self._extractor is not None and self.dim > 0

    def embed_samples(self, samples: np.ndarray, sample_rate: int) -> np.ndarray:
        """对归一化到 [-1,1] 的 float32 采样提取 192 维（已 L2 归一化）特征。"""
        if not self.ready:
            raise RuntimeError("声纹引擎未就绪")

        samples = np.asarray(samples, dtype=np.float32).reshape(-1)
        max_samples = int(self.max_audio_ms * sample_rate / 1000)
        if max_samples > 0 and samples.size > max_samples:
            # 取末尾片段：人刚说完的内容信噪比最好，同时把单次耗时锁死
            samples = samples[-max_samples:]

        with self._lock:
            stream = self._extractor.create_stream()
            stream.accept_waveform(int(sample_rate), samples)
            stream.input_finished()
            embedding = self._extractor.compute(stream)

        return _normalize(np.asarray(embedding, dtype=np.float32))

    def embed_wav_bytes(self, wav_bytes: bytes) -> np.ndarray:
        """从 WAV 字节提取特征（不重采样，交给 sherpa 内部处理）。"""
        samples, sample_rate = wav_bytes_to_float32(wav_bytes)
        duration_ms = len(samples) * 1000.0 / max(1, sample_rate)
        if duration_ms < MIN_AUDIO_MS:
            raise ValueError(f"音频过短({duration_ms:.0f}ms)，无法提取声纹")
        return self.embed_samples(samples, sample_rate)

    def close(self) -> None:
        with self._lock:
            self._extractor = None
            self.dim = 0


# ---------------------------------------------------------------- 进程级单例
_engine: Optional[SpeakerEmbeddingEngine] = None
_engine_lock = threading.Lock()
_engine_signature: Optional[tuple] = None


def get_embedding_engine(config: Optional[dict] = None) -> Optional[SpeakerEmbeddingEngine]:
    """取进程级共享的声纹引擎；首次调用时加载模型。

    返回 None 表示不可用（sherpa_onnx 未安装 / 模型缺失且下载失败），
    调用方应当据此降级而不是抛异常。
    """
    global _engine, _engine_signature

    config = config or {}
    model_dir = config.get("model_dir") or "models/sherpa-onnx-3dspeaker-campplus-zh-cn-16k-common"
    model_file = config.get("model_file") or DEFAULT_MODEL_FILE
    num_threads = int(config.get("num_threads", 2) or 2)
    max_audio_ms = int(config.get("max_audio_ms", 6000) or 6000)
    provider = config.get("provider") or "cpu"

    custom_path = config.get("model_path")
    model_path = (
        os.path.abspath(custom_path)
        if custom_path
        else os.path.abspath(os.path.join(model_dir, model_file))
    )
    signature = (model_path, num_threads, max_audio_ms, provider)

    with _engine_lock:
        if _engine is not None and _engine_signature == signature and _engine.ready:
            return _engine

        if not _module_available("sherpa_onnx"):
            logger.bind(tag=TAG).warning(
                "未安装 sherpa_onnx：声纹识别关闭（pip install sherpa_onnx 后可启用）"
            )
            return None

        if not os.path.isfile(model_path):
            if not config.get("auto_download", True):
                logger.bind(tag=TAG).warning(
                    f"声纹模型不存在且已关闭自动下载: {model_path}"
                )
                return None
            downloaded = download_model(os.path.dirname(model_path), os.path.basename(model_path))
            if not downloaded:
                return None

        try:
            import time as _time

            started = _time.monotonic()
            engine = SpeakerEmbeddingEngine(
                model_path,
                num_threads=num_threads,
                max_audio_ms=max_audio_ms,
                provider=provider,
            )
            elapsed_ms = (_time.monotonic() - started) * 1000
            logger.bind(tag=TAG).info(
                f"声纹引擎加载完成: dim={engine.dim}, 耗时 {elapsed_ms:.0f}ms, "
                f"模型={os.path.basename(model_path)}"
            )
            _engine = engine
            _engine_signature = signature
            return _engine
        except Exception as exc:  # noqa: BLE001 - 加载失败统一降级
            logger.bind(tag=TAG).warning(f"声纹引擎加载失败，声纹识别关闭: {exc}")
            return None


def reset_embedding_engine() -> None:
    """仅供测试使用：释放单例。"""
    global _engine, _engine_signature
    with _engine_lock:
        if _engine is not None:
            try:
                _engine.close()
            except Exception:  # noqa: BLE001
                pass
        _engine = None
        _engine_signature = None
