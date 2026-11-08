"""声纹识别 Provider：本地（sherpa-onnx 内置）与远程（voiceprint-api）两种实现。

对上层（core/providers/asr/base.py 的 handle_voice_stop）暴露同一个抽象：
    await provider.identify_speaker(wav_bytes, session_id) -> Optional[str]

返回值语义（与历史实现严格保持一致，不要改）：
    命中某个已注册说话人 -> 返回该说话人的「名称」（不是 speaker_id）
    相似度低于阈值       -> 返回 "未知说话人"
    未启用 / 异常 / 音频不可用 -> 返回 None
"""
from __future__ import annotations

import asyncio
import time
from typing import Dict, Optional

from config.logger import setup_logging

TAG = __name__
logger = setup_logging()

UNKNOWN_SPEAKER = "未知说话人"


class VoiceprintProviderBase:
    """声纹识别 Provider 抽象基类。"""

    enabled: bool = False

    async def identify_speaker(
        self, audio_data: bytes, session_id: str
    ) -> Optional[str]:  # pragma: no cover - 抽象
        raise NotImplementedError

    async def identify_segments(
        self,
        wav_bytes: bytes,
        segments,
        max_segments: int = 6,
    ) -> Dict[int, Optional[str]]:
        """逐句识别：给每一句音频单独跑一次声纹。

        segments: [{"index": 1, "start_ms": 0, "end_ms": 1200, "text": "..."}]
        返回: {句子 index: 说话人名 或 None}；不支持时返回空 dict（默认实现）。

        默认空实现——远程接口只提供整段识别，不支持时上层会退化为整段身份。
        """
        return {}

    def close(self) -> None:  # pragma: no cover - 默认无资源可释放
        pass


def slice_wav_segment(
    wav_bytes: bytes, start_ms: int, end_ms: int
) -> Optional[bytes]:
    """按毫秒区间从一个 PCM WAV 里切出一段，返回新的 WAV 字节。

    只用标准库 wave，不引入 ffmpeg / soundfile。区间非法或过短时返回 None。
    """
    import io
    import wave

    if not wav_bytes:
        return None
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as source:
            channels = source.getnchannels()
            sample_width = source.getsampwidth()
            sample_rate = source.getframerate()
            total_frames = source.getnframes()
            start_frame = max(0, int(int(start_ms) * sample_rate / 1000))
            end_frame = min(total_frames, int(int(end_ms) * sample_rate / 1000))
            if end_frame <= start_frame:
                return None
            source.setpos(start_frame)
            frames = source.readframes(end_frame - start_frame)
    except Exception:  # noqa: BLE001 - 坏音频只降级
        return None

    if not frames:
        return None
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as target:
        target.setnchannels(channels)
        target.setsampwidth(sample_width)
        target.setframerate(sample_rate)
        target.writeframes(frames)
    return buffer.getvalue()


def _parse_speaker_map(speakers) -> Dict[str, Dict[str, str]]:
    """解析 speakers 配置：每项形如 "speaker_id,名称,描述"。"""
    speaker_map: Dict[str, Dict[str, str]] = {}
    for speaker_str in speakers or []:
        try:
            parts = str(speaker_str).split(",", 2)
            if len(parts) >= 2:
                speaker_id = parts[0].strip()
                name = parts[1].strip()
                description = parts[2].strip() if len(parts) >= 3 else ""
                if speaker_id:
                    speaker_map[speaker_id] = {"name": name, "description": description}
        except Exception as exc:  # noqa: BLE001
            logger.bind(tag=TAG).warning(f"解析说话人配置失败: {speaker_str}, 错误: {exc}")
    return speaker_map


class LocalVoiceprintProvider(VoiceprintProviderBase):
    """内置声纹识别：sherpa-onnx CAM++ 提特征 + SQLite 底库比对。

    不依赖任何外部服务、不依赖 MySQL、不依赖 torch。
    """

    def __init__(self, config: dict):
        config = config or {}
        self._raw_speakers = list(config.get("speakers") or [])
        self.speaker_map = _parse_speaker_map(self._raw_speakers)
        try:
            self.similarity_threshold = float(config.get("similarity_threshold", 0.45))
        except (TypeError, ValueError):
            self.similarity_threshold = 0.45
        try:
            self.identify_timeout = float(config.get("identify_timeout", 3.0))
        except (TypeError, ValueError):
            self.identify_timeout = 3.0

        self._engine = None
        self._db = None
        self.enabled = False

        try:
            from core.utils.voiceprint.embedding import get_embedding_engine
            from core.utils.voiceprint.store import get_speaker_database

            self._engine = get_embedding_engine(config)
            self._db = get_speaker_database(config.get("db_path") or "data/voiceprint/speakers.db")
        except Exception as exc:  # noqa: BLE001 - 依赖缺失统一降级
            logger.bind(tag=TAG).warning(f"声纹识别初始化失败，已关闭: {exc}")
            return

        if self._engine is None or self._db is None:
            logger.bind(tag=TAG).warning("声纹识别不可用（引擎或底库未就绪），已关闭")
            return

        self.enabled = True
        logger.bind(tag=TAG).info(
            f"声纹识别已启用（local/CAM++）: 特征维度={self._engine.dim}, "
            f"说话人={len(self.speaker_map)}个, 相似度阈值={self.similarity_threshold}, "
            f"底库={self._db.count()}条"
        )

    def _identify_sync(self, wav_bytes: bytes) -> Optional[str]:
        import numpy as np

        candidate_ids = list(self.speaker_map.keys())
        if not candidate_ids:
            # 没有候选说话人，直接跳过（不算错误）
            return None

        embedding = self._engine.embed_wav_bytes(wav_bytes)
        speaker_id, score = self._db.match(
            np.asarray(embedding, dtype=np.float32),
            candidate_ids=candidate_ids,
            threshold=self.similarity_threshold,
        )
        if speaker_id is None:
            logger.bind(tag=TAG).info(
                f"声纹未匹配到已注册说话人（最高分 {score:.3f} < 阈值 "
                f"{self.similarity_threshold}）"
            )
            return UNKNOWN_SPEAKER

        name = self.speaker_map.get(speaker_id, {}).get("name") or UNKNOWN_SPEAKER
        logger.bind(tag=TAG).info(f"声纹识别成功: {name}（相似度 {score:.3f}）")
        return name

    async def identify_segments(
        self,
        wav_bytes: bytes,
        segments,
        max_segments: int = 6,
    ) -> Dict[int, Optional[str]]:
        """逐句识别（可选）：每句单独提特征 + 比对底库。

        策略：
        - 只处理**最长的前 max_segments 段**（短句特征不稳定，且要控耗时）；
        - 单段短于 MIN_AUDIO_MS 直接跳过（不写结果，上层沿用整段身份）；
        - 任何异常只降级，绝不抛到对话主链路。
        """
        if not self.enabled or self._engine is None or self._db is None:
            return {}
        if not wav_bytes or not segments:
            return {}

        candidates = []
        for segment in segments or []:
            try:
                index = int(segment.get("index"))
                start_ms = int(segment.get("start_ms") or 0)
                end_ms = int(segment.get("end_ms") or 0)
            except (TypeError, ValueError, AttributeError):
                continue
            if end_ms <= start_ms:
                continue
            candidates.append((end_ms - start_ms, index, start_ms, end_ms))

        if not candidates:
            return {}
        # 只按"时长"降序排（稳定排序），同一时长保持原始句序
        candidates.sort(key=lambda item: item[0], reverse=True)
        limit = max(1, int(max_segments or 1))
        results: Dict[int, Optional[str]] = {}

        for _, index, start_ms, end_ms in candidates[:limit]:
            chunk = slice_wav_segment(wav_bytes, start_ms, end_ms)
            if not chunk:
                continue
            try:
                name = await self.identify_speaker(chunk, str(index))
            except Exception as exc:  # noqa: BLE001 - 单句失败只跳过
                logger.bind(tag=TAG).debug(f"逐句声纹第 {index} 句失败: {exc}")
                continue
            if name:
                results[index] = name
        return results

    async def identify_speaker(
        self, audio_data: bytes, session_id: str
    ) -> Optional[str]:
        if not self.enabled or self._engine is None or self._db is None:
            return None
        if not audio_data or len(audio_data) < 1000:
            logger.bind(tag=TAG).debug("音频数据过小，跳过声纹识别")
            return None

        started = time.monotonic()
        try:
            # 推理是 CPU 密集型同步调用，必须放到线程池，避免阻塞事件循环
            result = await asyncio.wait_for(
                asyncio.to_thread(self._identify_sync, audio_data),
                timeout=self.identify_timeout,
            )
            logger.bind(tag=TAG).debug(
                f"声纹识别耗时 {(time.monotonic() - started) * 1000:.0f}ms"
            )
            return result
        except asyncio.TimeoutError:
            logger.bind(tag=TAG).warning(
                f"声纹识别超时（>{self.identify_timeout}s），本轮按未识别处理"
            )
            return None
        except ValueError as exc:
            logger.bind(tag=TAG).debug(f"声纹音频不可用: {exc}")
            return None
        except Exception as exc:  # noqa: BLE001 - 识别失败不能影响对话
            logger.bind(tag=TAG).error(f"声纹识别失败: {exc}")
            return None


def create_voiceprint_provider(config: Optional[dict]) -> Optional[VoiceprintProviderBase]:
    """按配置创建声纹 Provider。

    分发规则：
      mode == "local"                -> 内置 sherpa-onnx
      mode == "remote"               -> 外部 voiceprint-api（老行为）
      mode 缺失但有 url              -> remote（老配置零迁移）
      mode 缺失且无 url              -> None（功能未启用）
    """
    config = dict(config or {})
    mode = str(config.get("mode") or "").strip().lower()

    if not mode:
        mode = "remote" if config.get("url") else ""

    if mode == "local":
        provider = LocalVoiceprintProvider(config)
        return provider if provider.enabled else None

    if mode == "remote":
        if not config.get("url"):
            logger.bind(tag=TAG).warning("声纹识别为 remote 模式但未配置 url，已禁用")
            return None
        from core.utils.voiceprint_provider import VoiceprintProvider

        provider = VoiceprintProvider(config)
        return provider if getattr(provider, "enabled", False) else None

    logger.bind(tag=TAG).debug("声纹识别未配置 mode，功能未启用")
    return None
