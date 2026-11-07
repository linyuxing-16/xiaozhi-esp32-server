"""声纹引擎集成测试（真实 sherpa-onnx + 真实 CAM++ 模型）。

默认 skip：没有安装 sherpa_onnx 或没有模型文件时不跑。
想在本机跑通：先让 get_embedding_engine 自动下载模型（28MB），
或手动放好 3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx。
"""
from __future__ import annotations

import io
import os
import time
import wave

import numpy as np
import pytest

pytest.importorskip("sherpa_onnx")

from core.utils.voiceprint import embedding as vp_embedding  # noqa: E402

REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
)
DEFAULT_MODEL_DIR = os.path.join(
    REPO_ROOT, "models", "sherpa-onnx-3dspeaker-campplus-zh-cn-16k-common"
)


def _model_path() -> str:
    return os.path.join(DEFAULT_MODEL_DIR, vp_embedding.DEFAULT_MODEL_FILE)


@pytest.fixture(scope="module")
def engine():
    if not os.path.isfile(_model_path()):
        pytest.skip(f"模型不存在: {_model_path()}")
    eng = vp_embedding.get_embedding_engine(
        {"model_dir": DEFAULT_MODEL_DIR, "num_threads": 2, "auto_download": False}
    )
    if eng is None:
        pytest.skip("声纹引擎加载失败")
    yield eng


def _wav(seconds: float, freq: float, seed: int, sample_rate: int = 16000) -> bytes:
    """合成一段带随机噪声的正弦波（用于验证流程，不代表真人声）。"""
    n = int(seconds * sample_rate)
    t = np.arange(n) / sample_rate
    rng = np.random.default_rng(seed)
    signal = 0.3 * np.sin(2 * np.pi * freq * t) + 0.02 * rng.normal(size=n)
    samples = (signal * 32767).astype(np.int16)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(sample_rate)
        f.writeframes(samples.tobytes())
    return buffer.getvalue()


def test_embedding_dim_is_192(engine):
    assert engine.dim == 192


def test_embedding_is_normalized(engine):
    vec = engine.embed_wav_bytes(_wav(2.0, 220, 1))
    assert vec.shape == (192,)
    assert abs(float(np.linalg.norm(vec)) - 1.0) < 1e-3


def test_same_signal_similarity_high(engine):
    a = engine.embed_wav_bytes(_wav(2.0, 220, 1))
    b = engine.embed_wav_bytes(_wav(2.0, 220, 1))
    assert float(np.dot(a, b)) > 0.99


def test_different_signal_similarity_low(engine):
    a = engine.embed_wav_bytes(_wav(2.0, 220, 1))
    b = engine.embed_wav_bytes(_wav(2.0, 900, 2))
    assert float(np.dot(a, b)) < 0.6


def test_resamples_8k_input(engine):
    """8kHz 输入由 sherpa 内部重采样，仍然能得到 192 维向量。"""
    vec = engine.embed_wav_bytes(_wav(2.0, 220, 3, sample_rate=8000))
    assert vec.shape == (192,)


def test_short_audio_raises(engine):
    with pytest.raises(ValueError):
        engine.embed_wav_bytes(_wav(0.1, 220, 4))


def test_latency_under_budget(engine):
    """3 秒音频单次提特征应远低于 1.5s（本机实测约 250ms，给 CI 留余量）。"""
    wav = _wav(3.0, 220, 5)
    started = time.monotonic()
    engine.embed_wav_bytes(wav)
    elapsed = time.monotonic() - started
    assert elapsed < 1.5, f"单次推理耗时 {elapsed:.2f}s 超预算"


def test_long_audio_truncated_by_max_audio_ms(engine):
    """超长音频会被截到 max_audio_ms，耗时不应随长度线性增长。"""
    short = _wav(3.0, 220, 6)
    long = _wav(20.0, 220, 6)
    t0 = time.monotonic()
    engine.embed_wav_bytes(short)
    short_time = time.monotonic() - t0
    t0 = time.monotonic()
    engine.embed_wav_bytes(long)
    long_time = time.monotonic() - t0
    # 20 秒音频被截到 6 秒，耗时最多约为 3 秒版本的 3 倍
    assert long_time < short_time * 4 + 0.5
