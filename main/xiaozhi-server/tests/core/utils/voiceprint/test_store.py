"""声纹底库测试（SQLite，不依赖真模型）。

覆盖：同人命中、异人不命中、upsert 覆盖、delete、重开 db 持久化、
候选集隔离（不同智能体之间不串）。
"""
from __future__ import annotations

import numpy as np
import pytest

from core.utils.voiceprint.store import SpeakerDatabase


def _embedding(seed: int, dim: int = 192) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vector = rng.normal(size=dim).astype(np.float32)
    return vector / np.linalg.norm(vector)


@pytest.fixture()
def db(tmp_path):
    database = SpeakerDatabase(path=str(tmp_path / "speakers.db"))
    try:
        yield database
    finally:
        database.close()


def test_upsert_and_match_same_speaker(db):
    db.upsert("spk_a", _embedding(1))
    noisy = _embedding(1) + np.random.default_rng(99).normal(
        scale=0.02, size=192
    ).astype(np.float32)
    speaker_id, score = db.match(noisy, candidate_ids=["spk_a"], threshold=0.4)
    assert speaker_id == "spk_a"
    assert score >= 0.4


def test_different_speaker_below_threshold(db):
    db.upsert("spk_a", _embedding(1))
    speaker_id, score = db.match(_embedding(2), candidate_ids=["spk_a"], threshold=0.45)
    assert speaker_id is None
    # 即使未命中，也必须返回原始最高分（智控台靠它判重）
    assert score != 0.0


def test_upsert_overwrites(db):
    db.upsert("spk_a", _embedding(1))
    db.upsert("spk_a", _embedding(7))
    assert db.count() == 1
    speaker_id, _ = db.match(_embedding(7), candidate_ids=["spk_a"], threshold=0.9)
    assert speaker_id == "spk_a"
    # 旧向量已经不匹配了
    old_id, _ = db.match(_embedding(1), candidate_ids=["spk_a"], threshold=0.9)
    assert old_id is None


def test_delete_removes_speaker(db):
    db.upsert("spk_a", _embedding(1))
    assert db.delete("spk_a") is True
    assert db.count() == 0
    assert db.match(_embedding(1), candidate_ids=["spk_a"], threshold=0.1)[0] is None
    # 删除不存在的条目返回 False
    assert db.delete("spk_a") is False


def test_candidate_isolation(db):
    """只应在传入的候选 id 集合内比对，避免跨智能体串人。"""
    db.upsert("spk_a", _embedding(1))
    db.upsert("spk_b", _embedding(2))
    speaker_id, _ = db.match(_embedding(1), candidate_ids=["spk_b"], threshold=0.45)
    assert speaker_id is None
    speaker_id, _ = db.match(_embedding(1), candidate_ids=["spk_a", "spk_b"], threshold=0.45)
    assert speaker_id == "spk_a"


def test_persists_across_reopen(tmp_path):
    path = str(tmp_path / "speakers.db")
    first = SpeakerDatabase(path=path)
    first.upsert("spk_a", _embedding(3))
    first.close()

    second = SpeakerDatabase(path=path)
    try:
        assert second.count() == 1
        speaker_id, _ = second.match(_embedding(3), candidate_ids=["spk_a"], threshold=0.9)
        assert speaker_id == "spk_a"
    finally:
        second.close()


def test_empty_database_returns_none(tmp_path):
    database = SpeakerDatabase(path=str(tmp_path / "empty.db"))
    try:
        speaker_id, score = database.match(_embedding(1), candidate_ids=["spk_a"])
        assert speaker_id is None
        assert score == 0.0
    finally:
        database.close()


# ------------------------------------------------ 未注册说话人自动聚类
def test_cluster_enroll_and_match_same_speaker(db):
    cluster_id = db.enroll_cluster(_embedding(11), scope="agent_a")
    assert cluster_id and cluster_id.startswith("unk_")

    noisy = _embedding(11) + np.random.default_rng(7).normal(
        scale=0.02, size=192
    ).astype(np.float32)
    matched, score = db.match_cluster(noisy, scope="agent_a", threshold=0.55)
    assert matched == cluster_id
    assert score >= 0.55


def test_cluster_different_speaker_below_threshold(db):
    db.enroll_cluster(_embedding(11), scope="agent_a")
    matched, score = db.match_cluster(_embedding(12), scope="agent_a", threshold=0.55)
    assert matched is None
    # 未命中也要返回原始最高分，调用方据此判断"新建一个编号"
    assert score != 0.0


def test_cluster_scope_isolation(db):
    """不同智能体的自动编号必须互不可见，避免跨智能体串陌生人。"""
    id_a = db.enroll_cluster(_embedding(21), scope="agent_a")
    matched, _ = db.match_cluster(_embedding(21), scope="agent_b", threshold=0.4)
    assert matched is None, "agent_b 不应看到 agent_a 的编号"
    matched, _ = db.match_cluster(_embedding(21), scope="agent_a", threshold=0.4)
    assert matched == id_a


def test_cluster_does_not_touch_registered_speakers(db):
    """自动编号绝不能污染 speakers 表（/voiceprint 契约与 count() 依赖它）。"""
    db.upsert("spk_a", _embedding(31))
    db.enroll_cluster(_embedding(32), scope="agent_a")
    assert db.count() == 1, "count() 只统计已注册说话人"
    assert db.count_clusters("agent_a") == 1
    matched, _ = db.match(_embedding(32), candidate_ids=["spk_a"], threshold=0.4)
    assert matched is None, "自动编号不应进入已注册候选集"


def test_cluster_touch_updates_stats_and_ema(db):
    cluster_id = db.enroll_cluster(_embedding(41), scope="default")
    before = db.list_clusters("default")[0]
    assert before["seen_count"] == 1

    # 命中一次：seen_count + 1，且 EMA 后仍能被认成同一个人
    assert db.touch_cluster("default", cluster_id, _embedding(41)) is True
    after = db.list_clusters("default")[0]
    assert after["seen_count"] == 2
    assert after["last_seen_at"] >= before["last_seen_at"]
    matched, score = db.match_cluster(_embedding(41), scope="default", threshold=0.9)
    assert matched == cluster_id
    assert score > 0.95


def test_cluster_touch_unknown_id_returns_false(db):
    assert db.touch_cluster("default", "unk_notexist") is False


def test_cluster_delete(db):
    cluster_id = db.enroll_cluster(_embedding(51), scope="default")
    assert db.delete_cluster("default", cluster_id) is True
    assert db.count_clusters("default") == 0
    assert db.delete_cluster("default", cluster_id) is False


def test_cluster_evict_lru_keeps_newest(db):
    """容量满了先淘汰最久没出现的编号，保留最近活跃的。"""
    ids = []
    for seed in range(3):
        cid = db.enroll_cluster(_embedding(60 + seed), scope="default")
        ids.append(cid)
        db._conn.execute(
            "UPDATE speaker_clusters SET last_seen_at = ? WHERE cluster_id = ?",
            (1000.0 + seed, cid),
        )
        db._conn.commit()

    removed = db.evict_lru("default", keep=1)
    assert removed == 2
    remaining = [item["cluster_id"] for item in db.list_clusters("default")]
    assert remaining == [ids[-1]], "应只保留 last_seen_at 最新的那个"


def test_cluster_persists_across_reopen(tmp_path):
    path = str(tmp_path / "clusters.db")
    first = SpeakerDatabase(path=path)
    cluster_id = first.enroll_cluster(_embedding(71), scope="agent_a")
    first.close()

    second = SpeakerDatabase(path=path)
    try:
        matched, _ = second.match_cluster(_embedding(71), scope="agent_a", threshold=0.9)
        assert matched == cluster_id
    finally:
        second.close()


def test_cluster_list_scoped_and_unscoped(db):
    db.enroll_cluster(_embedding(81), scope="agent_a")
    db.enroll_cluster(_embedding(82), scope="agent_b")
    assert len(db.list_clusters("agent_a")) == 1
    assert len(db.list_clusters()) == 2
    assert db.count_clusters() == 2
    assert db.count_clusters("agent_a") == 1
