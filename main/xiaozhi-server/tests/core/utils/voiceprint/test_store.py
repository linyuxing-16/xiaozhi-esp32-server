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
