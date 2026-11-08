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
        # 自动编号：scope -> {cluster_id: vector}
        self.clusters: dict[str, dict[str, np.ndarray]] = {}
        self.enrolled = []
        self.touched = []
        self.evicted = []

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

    # ------------------------------------------------ 自动编号（fake 版）
    def match_cluster(self, embedding, scope="default", threshold=0.55):
        best_id, best = None, -1.0
        for cluster_id, vector in self.clusters.get(scope, {}).items():
            score = float(np.dot(embedding, vector))
            if score > best:
                best, best_id = score, cluster_id
        if best_id is None:
            return None, 0.0
        if best < threshold:
            return None, best
        return best_id, best

    def enroll_cluster(self, embedding, scope="default", prefix="unk_"):
        cluster_id = f"{prefix}{len(self.enrolled):08x}"
        self.clusters.setdefault(scope, {})[cluster_id] = np.asarray(
            embedding, dtype=np.float32
        )
        self.enrolled.append(cluster_id)
        return cluster_id

    def touch_cluster(self, scope, cluster_id, embedding=None, alpha=0.2):
        if cluster_id not in self.clusters.get(scope, {}):
            return False
        self.touched.append(cluster_id)
        return True

    def evict_lru(self, scope, keep):
        existing = list(self.clusters.get(scope, {}).keys())
        keep = max(0, int(keep))
        doomed = existing[keep:]
        for cluster_id in doomed:
            self.clusters[scope].pop(cluster_id, None)
        self.evicted.append((scope, keep))
        return len(doomed)

    def count_clusters(self, scope=None):
        if scope is None:
            return sum(len(v) for v in self.clusters.values())
        return len(self.clusters.get(scope, {}))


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
    # 未注册说话人自动编号：默认关闭，保持与历史用例一致
    provider.unknown_mode = kwargs.get("unknown_mode", "off")
    provider.unknown_threshold = kwargs.get("unknown_threshold", 0.55)
    provider.unknown_max_speakers = kwargs.get("unknown_max_speakers", 50)
    provider.unknown_id_prefix = kwargs.get("unknown_id_prefix", "unk_")
    provider.cluster_scope = kwargs.get("cluster_scope", "default")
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


# ------------------------------------------------ 未注册说话人自动编号
def test_unknown_mode_off_keeps_legacy_behaviour():
    """默认关闭时行为必须与历史完全一致：认不出就返回「未知说话人」。"""
    provider = _make_provider(_FakeEngine(), _FakeDB("spk_a", 0.2))
    result = asyncio.run(provider.identify_speaker(b"x" * 2000, "s1"))
    assert result == UNKNOWN_SPEAKER
    assert provider._db.enrolled == [], "off 模式不应写任何自动编号"


def test_unknown_mode_cluster_assigns_stable_id():
    """同一段音频两次识别必须拿到同一个自动编号。"""
    engine = _FakeEngine(_unit(5))
    db = _FakeDB("spk_a", 0.2)
    provider = _make_provider(engine, db, unknown_mode="cluster")
    first = asyncio.run(provider.identify_speaker(b"x" * 2000, "s1"))
    second = asyncio.run(provider.identify_speaker(b"x" * 2000, "s2"))
    assert first.startswith("unk_")
    assert first == second
    assert len(db.enrolled) == 1, "第二次应复用而不是新建"
    assert db.touched == [first]


def test_unknown_mode_cluster_different_audio_gets_different_id():
    """不同声音（向量差异大）必须拿到不同编号。"""

    class _VaryingEngine(_FakeEngine):
        def __init__(self):
            super().__init__()
            self.vectors = [_unit(101), _unit(202)]
            self.calls = 0

        def embed_wav_bytes(self, wav_bytes):
            vector = self.vectors[min(self.calls, len(self.vectors) - 1)]
            self.calls += 1
            return vector

    db = _FakeDB("spk_a", 0.1)
    provider = _make_provider(_VaryingEngine(), db, unknown_mode="cluster")
    first = asyncio.run(provider.identify_speaker(b"x" * 2000, "s1"))
    second = asyncio.run(provider.identify_speaker(b"x" * 2000, "s2"))
    assert first != second
    assert len(db.enrolled) == 2


def test_registered_speaker_wins_over_cluster():
    """已注册命中优先，绝不能被自动编号抢走。"""
    db = _FakeDB("spk_a", 0.9)
    provider = _make_provider(_FakeEngine(_unit(7)), db, unknown_mode="cluster")
    result = asyncio.run(provider.identify_speaker(b"x" * 2000, "s1"))
    assert result == "张三"
    assert db.enrolled == []


def test_cluster_works_without_any_registered_speaker():
    """一个已注册的人都没有时，cluster 模式仍要给陌生人编号。"""
    db = _FakeDB(None, 0.0)
    provider = _make_provider(_FakeEngine(_unit(9)), db, unknown_mode="cluster")
    provider.speaker_map = {}
    result = asyncio.run(provider.identify_speaker(b"x" * 2000, "s1"))
    assert result.startswith("unk_")


def test_cluster_disabled_without_candidates_in_off_mode():
    """off 模式且没有任何候选时，仍返回 None（保持历史语义）。"""
    db = _FakeDB(None, 0.0)
    provider = _make_provider(_FakeEngine(_unit(9)), db, unknown_mode="off")
    provider.speaker_map = {}
    assert asyncio.run(provider.identify_speaker(b"x" * 2000, "s1")) is None


def test_cluster_max_speakers_evicts_before_enroll():
    """容量上限为 1 时，第二个陌生人应先淘汰旧编号再入库。"""
    db = _FakeDB("spk_a", 0.1)
    db.enroll_cluster(_unit(1000), scope="default")  # 先占一个名额
    provider = _make_provider(
        _FakeEngine(_unit(2000)), db, unknown_mode="cluster", unknown_max_speakers=1
    )
    result = asyncio.run(provider.identify_speaker(b"x" * 2000, "s1"))
    assert db.evicted == [("default", 0)]
    assert result in db.clusters["default"]
    assert db.count_clusters("default") == 1


def test_cluster_max_speakers_zero_disables_enrollment():
    """上限为 0 表示明确关闭自动编号，避免配置成 0 却仍在写库。"""
    db = _FakeDB("spk_a", 0.1)
    provider = _make_provider(
        _FakeEngine(_unit(3000)), db, unknown_mode="cluster", unknown_max_speakers=0
    )
    assert asyncio.run(provider.identify_speaker(b"x" * 2000, "s1")) == UNKNOWN_SPEAKER
    assert db.enrolled == []


def test_cluster_db_failure_degrades_to_unknown():
    """底库写失败时要降级成「未知说话人」，绝不能返回 None。"""

    class _BrokenDB(_FakeDB):
        def match_cluster(self, embedding, scope="default", threshold=0.55):
            raise RuntimeError("db corrupted")

    provider = _make_provider(_FakeEngine(_unit(11)), _BrokenDB("spk_a", 0.1), unknown_mode="cluster")
    assert asyncio.run(provider.identify_speaker(b"x" * 2000, "s1")) == UNKNOWN_SPEAKER


def test_cluster_scope_defaults_and_overrides():
    """scope 来自配置 agent_id，缺失时落 default。"""
    provider = _make_provider(_FakeEngine(), _FakeDB(), cluster_scope="agent_42")
    assert provider.cluster_scope == "agent_42"


def _build_real_provider(monkeypatch, config: dict) -> LocalVoiceprintProvider:
    """走真实构造器，但把引擎/底库换成 fake（不加载模型）。"""
    import core.utils.voiceprint.embedding as vp_embedding
    import core.utils.voiceprint.store as vp_store

    monkeypatch.setattr(vp_embedding, "get_embedding_engine", lambda cfg=None: _FakeEngine())
    monkeypatch.setattr(vp_store, "get_speaker_database", lambda path=None: _FakeDB())
    return LocalVoiceprintProvider(config)


def test_unknown_threshold_is_raised_above_similarity_threshold(monkeypatch):
    """构造器必须把 unknown_threshold 抬到 similarity_threshold + 0.05。"""
    provider = _build_real_provider(
        monkeypatch,
        {
            "similarity_threshold": 0.6,
            "unknown_mode": "cluster",
            "unknown_threshold": 0.4,
            "speakers": ["spk_a,张三,程序员"],
            "agent_id": "agent_x",
        },
    )
    assert provider.unknown_threshold == pytest.approx(0.65)
    assert provider.cluster_scope == "agent_x"


def test_unknown_mode_invalid_value_falls_back_to_off(monkeypatch):
    provider = _build_real_provider(monkeypatch, {"unknown_mode": "bogus"})
    assert provider.unknown_mode == "off"


def test_cluster_scope_defaults_to_default_when_agent_id_missing(monkeypatch):
    provider = _build_real_provider(monkeypatch, {"unknown_mode": "cluster"})
    assert provider.cluster_scope == "default"


def test_remote_mode_with_cluster_logs_and_ignores(monkeypatch):
    """remote 模式做不到聚类，必须忽略而不是静默假装生效。"""
    import core.utils.voiceprint.provider as provider_module

    class _FakeRemote:
        enabled = True

        def __init__(self, config):
            self.config = config

    import core.utils.voiceprint_provider as legacy

    monkeypatch.setattr(provider_module, "RemoteVoiceprintProvider", _FakeRemote, raising=False)
    monkeypatch.setattr(legacy, "VoiceprintProvider", _FakeRemote)

    provider = create_voiceprint_provider(
        {
            "mode": "remote",
            "url": "http://127.0.0.1:8005/voiceprint/health?key=k",
            "unknown_mode": "cluster",
        }
    )
    assert provider is not None
    assert isinstance(provider, _FakeRemote), "remote 仍按原逻辑创建"
