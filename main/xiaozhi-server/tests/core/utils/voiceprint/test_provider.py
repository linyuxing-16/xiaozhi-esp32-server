"""声纹 Provider 测试（用 fake 引擎/底库，不依赖真模型与网络）。

覆盖：
- local 模式：阈值上下、未知说话人语义、空候选、短音频、异常降级、超时；
- create_voiceprint_provider 的模式分发（local / remote / 缺失 / 缺失但带 url）。
"""
from __future__ import annotations

import asyncio

import numpy as np
import pytest

from core.utils.voiceprint import provider as provider_module
from core.utils.voiceprint.provider import (
    UNKNOWN_SPEAKER,
    LocalVoiceprintProvider,
    create_voiceprint_provider,
    slice_wav_segment,
)


class _FakeEngine:
    """假的特征引擎：把音频字节长度映射成可控向量。"""

    dim = 192

    def __init__(self, vector: np.ndarray | None = None, raise_exc: Exception | None = None, delay: float = 0.0):
        self._vector = vector if vector is not None else _unit(1)
        self._raise = raise_exc
        self._delay = delay
        self.calls = 0

    def embed_wav_bytes(self, wav_bytes: bytes) -> np.ndarray:
        import time

        self.calls += 1
        if self._delay:
            time.sleep(self._delay)
        if self._raise:
            raise self._raise
        return self._vector


class _FakeDB:
    def __init__(self, speaker_id: str | None = "spk_a", score: float = 0.9):
        self._speaker_id = speaker_id
        self._score = score
        self.upserts = []

    def count(self) -> int:
        return 1

    def match(self, embedding, candidate_ids=None, threshold=0.45):
        if self._speaker_id is not None and self._score >= threshold:
            return self._speaker_id, self._score
        return None, self._score

    def upsert(self, speaker_id, embedding):
        self.upserts.append(speaker_id)
        return True

    def delete(self, speaker_id):
        return True


def _unit(seed: int, dim: int = 192) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=dim).astype(np.float32)
    return v / np.linalg.norm(v)


def _make_provider(engine, db, speakers=None, **kwargs) -> LocalVoiceprintProvider:
    """绕过真实模型加载，直接注入 fake 引擎与底库。"""
    provider = LocalVoiceprintProvider.__new__(LocalVoiceprintProvider)
    provider._raw_speakers = speakers or ["spk_a,张三,程序员"]
    provider.speaker_map = {"spk_a": {"name": "张三", "description": "程序员"}}
    provider.similarity_threshold = kwargs.get("threshold", 0.45)
    provider.identify_timeout = kwargs.get("timeout", 3.0)
    provider._engine = engine
    provider._db = db
    provider.enabled = True
    return provider


def test_identify_returns_speaker_name():
    provider = _make_provider(_FakeEngine(), _FakeDB("spk_a", 0.9))
    result = asyncio.run(provider.identify_speaker(b"x" * 2000, "s1"))
    assert result == "张三"


def test_identify_below_threshold_returns_unknown():
    provider = _make_provider(_FakeEngine(), _FakeDB("spk_a", 0.2))
    result = asyncio.run(provider.identify_speaker(b"x" * 2000, "s1"))
    assert result == UNKNOWN_SPEAKER


def test_identify_no_candidates_returns_none():
    """没有候选说话人时直接跳过，不算错误。"""
    provider = _make_provider(_FakeEngine(), _FakeDB("spk_a", 0.9))
    provider.speaker_map = {}
    result = asyncio.run(provider.identify_speaker(b"x" * 2000, "s1"))
    assert result is None


def test_short_audio_skipped():
    provider = _make_provider(_FakeEngine(), _FakeDB())
    result = asyncio.run(provider.identify_speaker(b"short", "s1"))
    assert result is None


def test_empty_audio_skipped():
    provider = _make_provider(_FakeEngine(), _FakeDB())
    assert asyncio.run(provider.identify_speaker(b"", "s1")) is None


def test_engine_exception_degrades_to_none():
    provider = _make_provider(_FakeEngine(raise_exc=RuntimeError("boom")), _FakeDB())
    result = asyncio.run(provider.identify_speaker(b"x" * 2000, "s1"))
    assert result is None


def test_value_error_degrades_to_none():
    provider = _make_provider(_FakeEngine(raise_exc=ValueError("音频过短(100ms)")), _FakeDB())
    assert asyncio.run(provider.identify_speaker(b"x" * 2000, "s1")) is None


def test_timeout_degrades_to_none():
    provider = _make_provider(
        _FakeEngine(delay=0.3), _FakeDB(), timeout=0.05
    )
    result = asyncio.run(provider.identify_speaker(b"x" * 2000, "s1"))
    assert result is None


def test_disabled_provider_returns_none():
    provider = _make_provider(_FakeEngine(), _FakeDB())
    provider.enabled = False
    assert asyncio.run(provider.identify_speaker(b"x" * 2000, "s1")) is None


# --------------------------------------------------------- 工厂分发
def test_factory_unknown_mode_returns_none():
    assert create_voiceprint_provider(None) is None
    assert create_voiceprint_provider({}) is None
    assert create_voiceprint_provider({"mode": "bogus"}) is None


def test_factory_remote_without_url_returns_none():
    assert create_voiceprint_provider({"mode": "remote"}) is None


def test_factory_legacy_config_with_url_goes_remote(monkeypatch):
    """老配置没有 mode 但有 url，应走 remote（零迁移）。"""
    used = {}

    class _FakeRemote:
        enabled = True

        def __init__(self, config):
            used["config"] = config

    monkeypatch.setattr(provider_module, "RemoteVoiceprintProvider", _FakeRemote, raising=False)
    import core.utils.voiceprint_provider as legacy

    monkeypatch.setattr(legacy, "VoiceprintProvider", _FakeRemote)

    provider = create_voiceprint_provider({"url": "http://127.0.0.1:8005/voiceprint/health?key=k"})
    assert provider is not None
    assert used["config"]["url"].startswith("http://")


def test_factory_local_returns_none_when_engine_missing(monkeypatch):
    """local 模式下引擎不可用时应返回 None 而不是抛异常。"""
    monkeypatch.setattr(provider_module, "LocalVoiceprintProvider", lambda cfg: _DisabledProvider())
    assert create_voiceprint_provider({"mode": "local"}) is None


class _DisabledProvider:
    enabled = False


# ------------------------------------------------ 逐句识别 identify_segments
def _wav_bytes(duration_ms: int = 2000, sample_rate: int = 16000) -> bytes:
    """造一段静音 16bit 单声道 PCM WAV。"""
    import io
    import struct
    import wave

    frames = int(sample_rate * duration_ms / 1000)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(struct.pack("<" + "h" * frames, *([0] * frames)))
    return buffer.getvalue()


def test_slice_wav_segment_returns_valid_wav():
    import io
    import wave

    chunk = slice_wav_segment(_wav_bytes(2000), 500, 1200)
    assert chunk
    with wave.open(io.BytesIO(chunk), "rb") as handle:
        assert handle.getframerate() == 16000
        assert handle.getnframes() == int(16000 * 0.7)


def test_slice_wav_segment_rejects_bad_ranges():
    data = _wav_bytes(1000)
    assert slice_wav_segment(data, 800, 200) is None
    assert slice_wav_segment(b"", 0, 100) is None
    assert slice_wav_segment(b"not a wav", 0, 100) is None


def test_identify_segments_maps_each_sentence():
    class _PerSegmentDB:
        """前 1.2s 判成张三，之后判成李四。"""

        def __init__(self):
            self.count_calls = 0

        def count(self):
            return 2

        def match(self, embedding, candidate_ids=None, threshold=0.45):
            self.count_calls += 1
            return ("spk_a" if self.count_calls == 1 else "spk_b", 0.9)

    provider = _make_provider(_FakeEngine(), _PerSegmentDB())
    provider.speaker_map = {
        "spk_a": {"name": "张三", "description": ""},
        "spk_b": {"name": "李四", "description": ""},
    }
    segments = [
        {"index": 1, "start_ms": 0, "end_ms": 1200},
        {"index": 2, "start_ms": 1200, "end_ms": 2400},
    ]
    result = asyncio.run(provider.identify_segments(_wav_bytes(2400), segments))
    assert result[1] == "张三"
    assert result[2] == "李四"


def test_identify_segments_limits_to_longest_segments():
    provider = _make_provider(_FakeEngine(), _FakeDB("spk_a", 0.9))
    segments = [
        {"index": 1, "start_ms": 0, "end_ms": 400},
        {"index": 2, "start_ms": 400, "end_ms": 2400},
        {"index": 3, "start_ms": 2400, "end_ms": 2800},
    ]
    result = asyncio.run(
        provider.identify_segments(_wav_bytes(3000), segments, max_segments=1)
    )
    assert list(result.keys()) == [2], "只应处理最长的那一段"


def test_identify_segments_ignores_invalid_ranges():
    provider = _make_provider(_FakeEngine(), _FakeDB("spk_a", 0.9))
    segments = [
        {"index": 1, "start_ms": 900, "end_ms": 100},
        {"index": 2, "start_ms": 0, "end_ms": 0},
    ]
    assert asyncio.run(provider.identify_segments(_wav_bytes(1000), segments)) == {}


def test_identify_segments_returns_empty_when_disabled():
    provider = _make_provider(_FakeEngine(), _FakeDB())
    provider.enabled = False
    result = asyncio.run(
        provider.identify_segments(_wav_bytes(1000), [{"index": 1, "start_ms": 0, "end_ms": 900}])
    )
    assert result == {}


def test_identify_segments_degrades_on_engine_error():
    provider = _make_provider(_FakeEngine(raise_exc=RuntimeError("boom")), _FakeDB())
    result = asyncio.run(
        provider.identify_segments(
            _wav_bytes(1000), [{"index": 1, "start_ms": 0, "end_ms": 900}]
        )
    )
    assert result == {}, "单句失败必须降级为空，不影响主链路"


def test_base_provider_identify_segments_returns_empty():
    from core.utils.voiceprint.provider import VoiceprintProviderBase

    class _P(VoiceprintProviderBase):
        async def identify_speaker(self, audio_data, session_id):
            return None

    provider = _P()
    assert asyncio.run(provider.identify_segments(b"", [])) == {}
