"""声纹底库（SQLite）：speaker_id -> 192 维特征向量。

设计与 core/utils/video/face.py 的 FaceDatabase 一致：
- 单文件 SQLite，check_same_thread=False + threading.Lock 保证并发安全；
- 特征向量以 float32 BLOB 存，只存已 L2 归一化的向量，比对时用点积即余弦相似度；
- 只在「候选 speaker_id 集合」内比对，避免一个智能体串到另一个智能体的声纹。
"""
from __future__ import annotations

import os
import sqlite3
import threading
import time
from typing import Iterable, List, Optional, Tuple

import numpy as np

from config.logger import setup_logging

TAG = __name__
logger = setup_logging()

DEFAULT_DB_PATH = "data/voiceprint/speakers.db"


def _normalize(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-9:
        return vector
    return vector / norm


class SpeakerDatabase:
    """声纹特征底库。"""

    def __init__(self, path: str = DEFAULT_DB_PATH):
        self.path = path
        directory = os.path.dirname(os.path.abspath(path))
        if directory:
            os.makedirs(directory, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS speakers (
                speaker_id TEXT PRIMARY KEY,
                embedding  BLOB NOT NULL,
                dim        INTEGER NOT NULL,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL
            )
            """
        )
        self._conn.commit()

    def upsert(self, speaker_id: str, embedding: np.ndarray) -> bool:
        """新增或覆盖某个说话人的声纹特征。"""
        if not speaker_id:
            return False
        vector = _normalize(embedding)
        if vector.size == 0:
            return False
        now = time.time()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO speakers (speaker_id, embedding, dim, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(speaker_id) DO UPDATE SET
                    embedding = excluded.embedding,
                    dim = excluded.dim,
                    updated_at = excluded.updated_at
                """,
                (speaker_id, vector.tobytes(), int(vector.size), now, now),
            )
            self._conn.commit()
        return True

    def delete(self, speaker_id: str) -> bool:
        """删除某个说话人的声纹特征，返回是否真的删掉了行。"""
        with self._lock:
            cursor = self._conn.execute(
                "DELETE FROM speakers WHERE speaker_id = ?", (speaker_id,)
            )
            self._conn.commit()
            return cursor.rowcount > 0

    def get(self, speaker_id: str) -> Optional[np.ndarray]:
        with self._lock:
            row = self._conn.execute(
                "SELECT embedding, dim FROM speakers WHERE speaker_id = ?", (speaker_id,)
            ).fetchone()
        if not row:
            return None
        blob, dim = row
        vector = np.frombuffer(blob, dtype=np.float32)
        return vector if vector.size == int(dim) else None

    def _load_candidates(self, candidate_ids: Optional[Iterable[str]]) -> List[Tuple[str, np.ndarray]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT speaker_id, embedding, dim FROM speakers"
            ).fetchall()
        allowed = None if candidate_ids is None else {str(x) for x in candidate_ids}
        result: List[Tuple[str, np.ndarray]] = []
        for speaker_id, blob, dim in rows:
            if allowed is not None and speaker_id not in allowed:
                continue
            vector = np.frombuffer(blob, dtype=np.float32)
            if vector.size == int(dim):
                result.append((speaker_id, vector))
        return result

    def match(
        self,
        embedding: np.ndarray,
        candidate_ids: Optional[Iterable[str]] = None,
        threshold: float = 0.45,
    ) -> Tuple[Optional[str], float]:
        """在候选集内按余弦相似度找最像的说话人。

        返回 (speaker_id 或 None, 最高分)。最高分始终返回，
        即使低于阈值 —— 上层（智控台查重）需要未过阈值的原始分数。
        """
        query = _normalize(embedding)
        if query.size == 0:
            return None, 0.0

        best_id: Optional[str] = None
        best_score = -1.0
        for speaker_id, vector in self._load_candidates(candidate_ids):
            if vector.size != query.size:
                continue
            score = float(np.dot(query, _normalize(vector)))
            if score > best_score:
                best_score = score
                best_id = speaker_id

        if best_id is None:
            return None, 0.0
        if best_score < threshold:
            return None, best_score
        return best_id, best_score

    def count(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) FROM speakers").fetchone()
        return int(row[0]) if row else 0

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except Exception:  # noqa: BLE001
                pass


# 进程级单例（每次识别都会用到，避免反复开关文件）
_db: Optional[SpeakerDatabase] = None
_db_lock = threading.Lock()
_db_path: Optional[str] = None


def get_speaker_database(path: str = DEFAULT_DB_PATH) -> Optional[SpeakerDatabase]:
    """取进程级共享的声纹底库；打开失败返回 None（调用方降级）。"""
    global _db, _db_path
    abs_path = os.path.abspath(path)
    with _db_lock:
        if _db is not None and _db_path == abs_path:
            return _db
        try:
            _db = SpeakerDatabase(abs_path)
            _db_path = abs_path
            logger.bind(tag=TAG).info(f"声纹底库已打开: {abs_path}")
            return _db
        except Exception as exc:  # noqa: BLE001
            logger.bind(tag=TAG).warning(f"声纹底库打开失败: {exc}")
            return None


def reset_speaker_database() -> None:
    """仅供测试使用：关闭并释放单例。"""
    global _db, _db_path
    with _db_lock:
        if _db is not None:
            _db.close()
        _db = None
        _db_path = None
