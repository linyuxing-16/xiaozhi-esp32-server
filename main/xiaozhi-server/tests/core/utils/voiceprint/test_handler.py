"""声纹 HTTP 接口测试（aiohttp TestClient，不依赖真模型）。

关键点：智控台 Java 侧用 String.contains 判断响应体，
因此这里必须验证响应文本里真的含有 "healthy" / "true"。
"""
from __future__ import annotations

import asyncio
import io
import wave

import numpy as np
import pytest
from aiohttp import FormData, web
from aiohttp.test_utils import TestClient, TestServer

import core.utils.voiceprint.embedding as vp_embedding
import core.utils.voiceprint.store as vp_store
from core.api.voiceprint_handler import VoiceprintHandler

TOKEN = "test-token-abcdefghijklmnopqrstuvwxyz"

# ---------------------------------------------------------------------------
# 预热全局配置缓存。
# BaseHandler.__init__ 会调 setup_logging()，它在缓存为空时会 asyncio.run(load_config())；
# 在 async 测试（已有事件循环）里那会直接抛 RuntimeError。
# 这里在模块导入（同步上下文）时把 CONFIG 灌进缓存，之后所有 setup_logging() 都命中缓存。
# 注意 conftest 已把 load_config 替换为返回本地合并配置，不会触发远程调用。
# ---------------------------------------------------------------------------
import asyncio as _asyncio  # noqa: E402

from config.config_loader import load_config as _load_config  # noqa: E402
from core.utils.cache.config import CacheType as _CacheType  # noqa: E402
from core.utils.cache.manager import cache_manager as _cache_manager  # noqa: E402

if _cache_manager.get(_CacheType.CONFIG, "main_config") is None:
    _cache_manager.set(_CacheType.CONFIG, "main_config", _asyncio.run(_load_config()))


class _FakeEngine:
    """假引擎：按音频内容（字节长度+内容哈希）产出稳定的 192 维向量。"""

    dim = 192

    def embed_wav_bytes(self, wav_bytes: bytes) -> np.ndarray:
        seed = abs(hash(wav_bytes)) % (2**32)
        rng = np.random.default_rng(seed)
        v = rng.normal(size=192).astype(np.float32)
        return v / np.linalg.norm(v)


class _FakeDB:
    def __init__(self):
        self._data: dict[str, np.ndarray] = {}
        # 自动编号：scope -> {cluster_id: 元信息}
        self._clusters: dict[str, dict[str, dict]] = {}

    def count(self) -> int:
        return len(self._data)

    def upsert(self, speaker_id, embedding):
        self._data[speaker_id] = np.asarray(embedding, dtype=np.float32)
        return True

    def delete(self, speaker_id):
        return self._data.pop(speaker_id, None) is not None

    def match(self, embedding, candidate_ids=None, threshold=0.45):
        allowed = [x for x in (candidate_ids or []) if x in self._data]
        if not allowed:
            return None, 0.0
        query = np.asarray(embedding, dtype=np.float32)
        best_id, best = None, -1.0
        for sid in allowed:
            vec = self._data[sid]
            score = float(
                np.dot(query, vec) / (np.linalg.norm(query) * np.linalg.norm(vec))
            )
            if score > best:
                best, best_id = score, sid
        if best < threshold:
            return None, best
        return best_id, best

    # ------------------------------------------------ 自动编号（运维接口用）
    def list_clusters(self, scope=None):
        items = []
        for scope_key, mapping in self._clusters.items():
            if scope is not None and scope_key != scope:
                continue
            for cluster_id, meta in mapping.items():
                items.append({"scope": scope_key, "cluster_id": cluster_id, **meta})
        return items

    def delete_cluster(self, scope, cluster_id):
        return self._clusters.get(scope, {}).pop(cluster_id, None) is not None


def _make_wav(seconds: float = 2.0, seed: int = 0, sample_rate: int = 16000) -> bytes:
    frames = int(seconds * sample_rate)
    rng = np.random.default_rng(seed)
    samples = (rng.normal(size=frames) * 2000).astype(np.int16)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(sample_rate)
        f.writeframes(samples.tobytes())
    return buffer.getvalue()


def _form(speaker_id: str | None, wav: bytes, filename: str = "VoicePrint.WAV") -> FormData:
    form = FormData()
    if speaker_id is not None:
        form.add_field("speaker_id", speaker_id)
    form.add_field("file", wav, filename=filename, content_type="audio/wav")
    return form


@pytest.fixture()
def fake_db():
    return _FakeDB()


@pytest.fixture()
async def client(fake_db, monkeypatch):
    monkeypatch.setattr(vp_embedding, "get_embedding_engine", lambda cfg=None: _FakeEngine())
    monkeypatch.setattr(vp_store, "get_speaker_database", lambda path=None: fake_db)

    config = {
        "server": {"auth_key": TOKEN},
        "voiceprint": {"similarity_threshold": 0.45, "db_path": "unused"},
    }
    handler = VoiceprintHandler(config)
    # 构造时不加载模型（懒加载），首次请求才初始化
    assert handler._init_attempted is False
    assert await asyncio.to_thread(handler._ensure_ready) is True

    app = web.Application()
    app.router.add_get("/voiceprint/health", handler.handle_health)
    app.router.add_post("/voiceprint/register", handler.handle_register)
    app.router.add_post("/voiceprint/identify", handler.handle_identify)
    # 顺序与 core/http_server.py 保持一致：unknown 必须在 {speaker_id} 之前
    app.router.add_get("/voiceprint/unknown", handler.handle_unknown_list)
    app.router.add_delete(
        "/voiceprint/unknown/{cluster_id}", handler.handle_unknown_delete
    )
    app.router.add_delete("/voiceprint/{speaker_id}", handler.handle_delete)

    test_client = TestClient(TestServer(app))
    await test_client.start_server()
    try:
        yield test_client
    finally:
        await test_client.close()


AUTH = {"Authorization": f"Bearer {TOKEN}"}


async def test_health_ok(client):
    resp = await client.get(f"/voiceprint/health?key={TOKEN}")
    assert resp.status == 200
    body = await resp.text()
    # Java 侧用 contains("healthy") 判断
    assert "healthy" in body
    payload = await resp.json()
    assert payload["status"] == "healthy"
    assert payload["total_voiceprints"] == 0


async def test_health_wrong_key(client):
    resp = await client.get("/voiceprint/health?key=wrong")
    assert resp.status == 401


async def test_register_then_count(client, fake_db):
    wav = _make_wav()
    resp = await client.post("/voiceprint/register", data=_form("spk_a", wav), headers=AUTH)
    assert resp.status == 200
    # Java 侧用 contains("true") 判断
    assert "true" in (await resp.text())
    assert fake_db.count() == 1

    health = await client.get(f"/voiceprint/health?key={TOKEN}")
    assert (await health.json())["total_voiceprints"] == 1


async def test_register_requires_auth(client):
    resp = await client.post("/voiceprint/register", data=_form("spk_a", _make_wav()))
    assert resp.status == 401


async def test_register_rejects_non_wav(client):
    resp = await client.post(
        "/voiceprint/register", data=_form("spk_a", b"not a wav", "a.mp3"), headers=AUTH
    )
    assert resp.status == 400


async def test_register_rejects_empty_speaker_id(client):
    resp = await client.post("/voiceprint/register", data=_form("", _make_wav()), headers=AUTH)
    assert resp.status == 400


async def test_identify_returns_speaker_and_score(client):
    wav = _make_wav()
    await client.post("/voiceprint/register", data=_form("spk_a", wav), headers=AUTH)

    form = FormData()
    form.add_field("speaker_ids", "spk_a")
    form.add_field("file", wav, filename="b.wav", content_type="audio/wav")
    resp = await client.post("/voiceprint/identify", data=form, headers=AUTH)

    assert resp.status == 200
    payload = await resp.json()
    assert payload["speaker_id"] == "spk_a"
    assert payload["score"] > 0.9


async def test_identify_returns_raw_score_when_below_threshold(client):
    """未过阈值也必须返回 score —— 智控台靠 score > 0.5 判重。"""
    await client.post("/voiceprint/register", data=_form("spk_a", _make_wav(seed=1)), headers=AUTH)

    form = FormData()
    form.add_field("speaker_ids", "spk_a")
    form.add_field("file", _make_wav(seed=2), filename="b.wav", content_type="audio/wav")
    resp = await client.post("/voiceprint/identify", data=form, headers=AUTH)

    assert resp.status == 200
    payload = await resp.json()
    assert payload["speaker_id"] == ""
    assert isinstance(payload["score"], float)
    assert payload["score"] < 0.45


async def test_identify_requires_candidates(client):
    form = FormData()
    form.add_field("speaker_ids", "")
    form.add_field("file", _make_wav(), filename="a.wav", content_type="audio/wav")
    resp = await client.post("/voiceprint/identify", data=form, headers=AUTH)
    assert resp.status == 400


async def test_delete_existing_and_missing(client):
    await client.post("/voiceprint/register", data=_form("spk_a", _make_wav()), headers=AUTH)

    ok = await client.delete("/voiceprint/spk_a", headers=AUTH)
    assert ok.status == 200
    assert "true" in (await ok.text())

    missing = await client.delete("/voiceprint/spk_a", headers=AUTH)
    assert missing.status == 404


async def test_not_ready_returns_503(monkeypatch):
    """引擎不可用时，写接口返回 503 而不是崩。"""
    monkeypatch.setattr(vp_embedding, "get_embedding_engine", lambda cfg=None: None)
    monkeypatch.setattr(vp_store, "get_speaker_database", lambda path=None: _FakeDB())
    handler = VoiceprintHandler({"server": {"auth_key": TOKEN}, "voiceprint": {}})
    assert await asyncio.to_thread(handler._ensure_ready) is False

    app = web.Application()
    app.router.add_post("/voiceprint/register", handler.handle_register)
    test_client = TestClient(TestServer(app))
    await test_client.start_server()
    try:
        resp = await test_client.post(
            "/voiceprint/register", data=_form("spk_a", _make_wav()), headers=AUTH
        )
        assert resp.status == 503
    finally:
        await test_client.close()


# ------------------------------------------------ 未注册说话人自动编号运维接口
async def test_unknown_list_requires_key(client):
    resp = await client.get("/voiceprint/unknown?key=wrong")
    assert resp.status == 401


async def test_unknown_list_returns_clusters(client, fake_db):
    fake_db._clusters["default"] = {
        "unk_00000001": {
            "seen_count": 3,
            "last_seen_at": 1700000000.0,
            "created_at": 1699999000.0,
        }
    }
    resp = await client.get(f"/voiceprint/unknown?key={TOKEN}")
    assert resp.status == 200
    payload = await resp.json()
    assert payload["total"] == 1
    assert payload["scope"] == "default"
    assert payload["clusters"][0]["cluster_id"] == "unk_00000001"
    assert payload["clusters"][0]["seen_count"] == 3


async def test_unknown_list_does_not_leak_registered_speakers(client, fake_db):
    """自动编号接口只能看到 speaker_clusters，不能把已注册声纹列出来。"""
    await client.post(
        "/voiceprint/register", data=_form("spk_a", _make_wav()), headers=AUTH
    )
    resp = await client.get(f"/voiceprint/unknown?key={TOKEN}")
    payload = await resp.json()
    assert payload["total"] == 0


async def test_unknown_delete_ok_and_missing(client, fake_db):
    fake_db._clusters["default"] = {
        "unk_00000002": {
            "seen_count": 1,
            "last_seen_at": 1700000000.0,
            "created_at": 1700000000.0,
        }
    }
    ok = await client.delete("/voiceprint/unknown/unk_00000002", headers=AUTH)
    assert ok.status == 200
    assert "true" in (await ok.text())

    missing = await client.delete("/voiceprint/unknown/unk_00000002", headers=AUTH)
    assert missing.status == 404


async def test_unknown_delete_requires_auth(client):
    resp = await client.delete("/voiceprint/unknown/unk_x")
    assert resp.status == 401


async def test_identify_candidates_exclude_clusters(client, fake_db):
    """自动编号绝不进 /voiceprint/identify 的候选集，否则智控台会把陌生人当已注册。"""
    fake_db._clusters["default"] = {
        "unk_00000003": {
            "seen_count": 1,
            "last_seen_at": 1700000000.0,
            "created_at": 1700000000.0,
        }
    }
    form = FormData()
    form.add_field("speaker_ids", "unk_00000003")
    form.add_field("file", _make_wav(), filename="probe.wav", content_type="audio/wav")
    resp = await client.post("/voiceprint/identify", data=form, headers=AUTH)
    payload = await resp.json()
    assert payload["speaker_id"] == "", "自动编号不应参与已注册候选比对"
    assert payload["score"] == 0.0
