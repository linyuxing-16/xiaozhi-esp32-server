"""声纹底库（SQLite）：speaker_id -> 192 维特征向量。

设计与 core/utils/video/face.py 的 FaceDatabase 一致：
- 单文件 SQLite，check_same_thread=False + threading.Lock 保证并发安全；
- 特征向量以 float32 BLOB 存，只存已 L2 归一化的向量，比对时用点积即余弦相似度；
- 只在「候选 speaker_id 集合」内比对，避免一个智能体串到另一个智能体的声纹。

两张表职责严格分离：
- speakers         已注册说话人（配置文件 speakers 名单 / 智控台下发的登记人），
                   是 /voiceprint 接口契约与 count() 的数据源，**不写自动编号**；
- speaker_clusters 未注册说话人的自动聚类编号（voiceprint.unknown_mode=cluster
                   时才使用），按 scope（智能体 id 或 default）隔离，并带
                   last_seen_at / seen_count 供 LRU 淘汰与命中统计。

自动编号与已注册说话人是两条独立的判定链：自动编号永远不会进入 /voiceprint
接口的候选集，因此不会污染智控台的「这个声音是否已注册」判断（详见 provider）。
"""
from __future__ import annotations

import os
import sqlite3
import threading
import time
import uuid
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

from config.logger import setup_logging

TAG = __name__
logger = setup_logging()

DEFAULT_DB_PATH = "data/voiceprint/speakers.db"
# 自动编号前缀：同时被 provider 用来判断「这个返回值是不是自动编号」
DEFAULT_CLUSTER_PREFIX = "unk_"
# 单模块部署拿不到智能体 id，统一落到这个 scope
DEFAULT_CLUSTER_SCOPE = "default"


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
        # 未注册说话人的自动聚类编号：与 speakers 完全并立，
        # 保证 /voiceprint 契约与 count() 不被自动编号污染。
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS speaker_clusters (
                scope        TEXT NOT NULL,
                cluster_id   TEXT NOT NULL,
                embedding    BLOB NOT NULL,
                dim          INTEGER NOT NULL,
                created_at   REAL NOT NULL,
                last_seen_at REAL NOT NULL,
                seen_count   INTEGER NOT NULL DEFAULT 1,
                PRIMARY KEY (scope, cluster_id)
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

    # ------------------------------------------------ 未注册说话人自动聚类
    #
    # 这一组方法与上面的 speakers 完全隔离：
    # - 只查/写 speaker_clusters 表；
    # - 每个方法都带 scope，等价于"按智能体隔离"，避免 A 智能体的陌生人
    #   串到 B 智能体（与 match() 的 candidate_ids 隔离是同一思路）。
    def _load_cluster_candidates(self, scope: str) -> List[Tuple[str, np.ndarray]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT cluster_id, embedding, dim FROM speaker_clusters WHERE scope = ?",
                (str(scope),),
            ).fetchall()
        result: List[Tuple[str, np.ndarray]] = []
        for cluster_id, blob, dim in rows:
            vector = np.frombuffer(blob, dtype=np.float32)
            if vector.size == int(dim):
                result.append((cluster_id, vector))
        return result

    def match_cluster(
        self,
        embedding: np.ndarray,
        scope: str = DEFAULT_CLUSTER_SCOPE,
        threshold: float = 0.55,
    ) -> Tuple[Optional[str], float]:
        """在某个 scope 的自动编号里找最像的一个。

        返回 (cluster_id 或 None, 最高分)。与 match() 一样，最高分始终返回，
        即使低于阈值 —— 调用方要据它决定"新建一个编号"。
        """
        query = _normalize(embedding)
        if query.size == 0:
            return None, 0.0

        best_id: Optional[str] = None
        best_score = -1.0
        for cluster_id, vector in self._load_cluster_candidates(scope):
            if vector.size != query.size:
                continue
            score = float(np.dot(query, _normalize(vector)))
            if score > best_score:
                best_score = score
                best_id = cluster_id

        if best_id is None:
            return None, 0.0
        if best_score < threshold:
            return None, best_score
        return best_id, best_score

    def enroll_cluster(
        self,
        embedding: np.ndarray,
        scope: str = DEFAULT_CLUSTER_SCOPE,
        prefix: str = DEFAULT_CLUSTER_PREFIX,
    ) -> Optional[str]:
        """新建一个自动编号，返回 cluster_id；向量为空时返回 None。"""
        vector = _normalize(embedding)
        if vector.size == 0:
            return None
        cluster_id = f"{prefix}{uuid.uuid4().hex[:8]}"
        now = time.time()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO speaker_clusters
                    (scope, cluster_id, embedding, dim, created_at, last_seen_at, seen_count)
                VALUES (?, ?, ?, ?, ?, ?, 1)
                """,
                (str(scope), cluster_id, vector.tobytes(), int(vector.size), now, now),
            )
            self._conn.commit()
        return cluster_id

    def touch_cluster(
        self,
        scope: str,
        cluster_id: str,
        embedding: Optional[np.ndarray] = None,
        alpha: float = 0.2,
    ) -> bool:
        """命中一次：刷新 last_seen_at、seen_count + 1，可选做 EMA 质心更新。

        为什么需要 EMA：第一次注册到某个编号的音频可能是很差的样本（噪声、
        只说了两个字）。后续命中用 0.8*旧 + 0.2*新 缓慢替换，既不会被单个
        坏样本带偏，也能随录音条件变化慢慢校准。
        """
        now = time.time()
        with self._lock:
            if embedding is not None:
                vector = _normalize(embedding)
                if vector.size:
                    row = self._conn.execute(
                        "SELECT embedding, dim FROM speaker_clusters"
                        " WHERE scope = ? AND cluster_id = ?",
                        (str(scope), cluster_id),
                    ).fetchone()
                    if row and int(row[1]) == int(vector.size):
                        old = np.frombuffer(row[0], dtype=np.float32)
                        weight = min(1.0, max(0.0, float(alpha)))
                        merged = _normalize(old * (1.0 - weight) + vector * weight)
                        self._conn.execute(
                            "UPDATE speaker_clusters SET embedding = ?"
                            " WHERE scope = ? AND cluster_id = ?",
                            (merged.tobytes(), str(scope), cluster_id),
                        )
            cursor = self._conn.execute(
                "UPDATE speaker_clusters SET last_seen_at = ?, seen_count = seen_count + 1"
                " WHERE scope = ? AND cluster_id = ?",
                (now, str(scope), cluster_id),
            )
            self._conn.commit()
            return cursor.rowcount > 0

    def get_cluster(
        self, scope: str, cluster_id: str
    ) -> Optional[np.ndarray]:
        with self._lock:
            row = self._conn.execute(
                "SELECT embedding, dim FROM speaker_clusters"
                " WHERE scope = ? AND cluster_id = ?",
                (str(scope), cluster_id),
            ).fetchone()
        if not row:
            return None
        vector = np.frombuffer(row[0], dtype=np.float32)
        return vector if vector.size == int(row[1]) else None

    def list_clusters(self, scope: Optional[str] = None) -> List[Dict[str, object]]:
        """列出自动编号（不带向量），按 last_seen_at 倒序。scope=None 表示全部。"""
        sql = (
            "SELECT scope, cluster_id, created_at, last_seen_at, seen_count"
            " FROM speaker_clusters"
        )
        params: Tuple = ()
        if scope is not None:
            sql += " WHERE scope = ?"
            params = (str(scope),)
        sql += " ORDER BY last_seen_at DESC"
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [
            {
                "scope": row[0],
                "cluster_id": row[1],
                "created_at": float(row[2]),
                "last_seen_at": float(row[3]),
                "seen_count": int(row[4]),
            }
            for row in rows
        ]

    def delete_cluster(self, scope: str, cluster_id: str) -> bool:
        with self._lock:
            cursor = self._conn.execute(
                "DELETE FROM speaker_clusters WHERE scope = ? AND cluster_id = ?",
                (str(scope), cluster_id),
            )
            self._conn.commit()
            return cursor.rowcount > 0

    def count_clusters(self, scope: Optional[str] = None) -> int:
        with self._lock:
            if scope is None:
                row = self._conn.execute(
                    "SELECT COUNT(*) FROM speaker_clusters"
                ).fetchone()
            else:
                row = self._conn.execute(
                    "SELECT COUNT(*) FROM speaker_clusters WHERE scope = ?",
                    (str(scope),),
                ).fetchone()
        return int(row[0]) if row else 0

    def evict_lru(self, scope: str, keep: int) -> int:
        """把某个 scope 的自动编号裁到最多 keep 个，按 last_seen_at 从旧到新删。

        返回实际删除条数。keep <= 0 表示清空该 scope。
        """
        keep = max(0, int(keep))
        with self._lock:
            rows = self._conn.execute(
                "SELECT cluster_id FROM speaker_clusters WHERE scope = ?"
                " ORDER BY last_seen_at DESC, cluster_id DESC",
                (str(scope),),
            ).fetchall()
            doomed = [row[0] for row in rows[keep:]]
            if not doomed:
                return 0
            self._conn.executemany(
                "DELETE FROM speaker_clusters WHERE scope = ? AND cluster_id = ?",
                [(str(scope), cluster_id) for cluster_id in doomed],
            )
            self._conn.commit()
        return len(doomed)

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
