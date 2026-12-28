"""实时视频识别线程：说话期间持续识别，永远只处理"最新那一帧"。

核心规则（与配置 `video.scheduler` 对应）：

1. 处理完一帧后，期间新到的帧**不再逐帧检测**，下一次直接取最新帧；
2. 被跳过的帧仍然逐帧推进跟踪器，用 ByteTrack 外推补 bbox（`detected=false`），
   保证视频与逐帧 JSON 里"每一帧都有人物框"的既有口径不变；
3. 相邻两次检测之间至少隔 `min_gap_frames` 帧（频率上限，可配）；
4. 相邻两次检测的间隔超过 `max_skip_frames` 时**只告警**，不改变任何数据
   （它回答的是"这台机器是不是已经跟不上推流帧率了"，不是用来丢帧的）；
5. 识别频率由**实测处理速度**自然决定：处理越慢 -> 一次消费时跳过的帧越多 -> 频率越低。
   这里没有任何"按毫秒预算反推频率"的逻辑。

分层：
- `RealtimeRound`：无任何线程的**纯同步**逻辑，所有行为都能用确定性单测覆盖；
- `RealtimeVideoWorker`：线程外壳，只负责"取最新帧 -> 调 RealtimeRound"。
"""
from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, List, Optional, Sequence, Tuple

from config.logger import setup_logging
from core.utils.video.frames import VideoFrame
from core.utils.video.pipeline import PipelineConfig, VideoPipeline
from core.utils.video.scheduler import LatestFramePolicy, SchedulerConfig
from core.utils.video.speaker import SpeechSegment

TAG = __name__
logger = setup_logging()


@dataclass
class RealtimeRecord:
    """实时线程为某一帧产出的结构化结果。"""

    timestamp_ms: int
    span: Optional[str]  # "user" / "tts" / None（空闲）
    persons: List[dict] = field(default_factory=list)
    # 说话人判定的原始线索（ASR 区间要到轮末才有，导出时统一打分）
    clues: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "timestamp_ms": int(self.timestamp_ms),
            "persons": self.persons,
            "clues": self.clues,
        }


class RealtimeRound:
    """一轮视频的实时分析状态（纯同步、无线程，便于确定性测试）。"""

    def __init__(
        self,
        config: Optional[PipelineConfig] = None,
        segments: Optional[Sequence[SpeechSegment]] = None,
        pipeline: Optional[VideoPipeline] = None,
    ):
        self.config = config or PipelineConfig()
        self.policy = LatestFramePolicy(self.config.scheduler)
        self.pipeline = pipeline
        # 与 VideoPipeline._new_state 保持同一套有状态对象：直接复用管线的方法，
        # 避免"两处各写一份状态"导致口径漂移。
        self.state = _new_pipeline_state(self.policy)
        self.voiceprint_history: dict = {}
        self.segments: List[SpeechSegment] = list(segments or [])
        self._records: List[RealtimeRecord] = []
        self._skipped_since_detect = 0
        self._warned_gap = False
        self.failed = False
        self.error: Optional[str] = None
        # 统计：真的跑过检测 / 被测速逻辑跳过的帧数
        self.processed = 0
        self.skipped = 0
        self._presence_lock = threading.Lock()
        self._latest_person_present: Optional[bool] = None
        self._last_presence_detection_at: Optional[float] = None

    # ------------------------------------------------------------ 输入
    def feed_skipped(self, frames: Sequence[VideoFrame], span: Optional[str] = None) -> None:
        """把"来不及检测"的帧按顺序推进跟踪器（外推补框），不做任何重计算。

        若此刻还没有任何跟踪轨迹（冷启动）且本帧是唯一可用的种子帧，
        则必须真检测一次——否则这些帧永远拿不到 bbox，"每帧都有人物框"的口径会破。
        """
        from core.utils.video import annotator

        for frame in frames:
            try:
                image = annotator.decode_jpeg(frame.data)
                if image is None:
                    continue
                if self.policy.detects == 0:
                    # 冷启动无轨迹：这一帧只能真检测，否则后续外推全是空
                    self.process(frame, span)
                    continue
                # 明确"本帧不检测"：只推进跟踪器外推，绝不触发检测
                plan = self.policy.skip()
                objects = self._analyze_frame(image, frame, plan)
                self._skipped_since_detect += 1
                self.skipped += 1
                self._records.append(
                    RealtimeRecord(
                        timestamp_ms=int(frame.timestamp_ms),
                        span=span,
                        persons=objects,
                        clues=self._pop_clues(int(frame.timestamp_ms)),
                    )
                )
            except Exception as exc:  # noqa: BLE001 - 单帧失败不拖垮整轮
                logger.bind(tag=TAG).debug(f"[video] 跳帧外推失败: {exc}")

    def process(
        self,
        frame: VideoFrame,
        span: Optional[str] = None,
        pipeline: Optional[VideoPipeline] = None,
    ) -> bool:
        """处理"最新一帧"：若策略判定该检测就真跑，否则退化为外推。

        返回是否真的跑了检测。
        """
        from core.utils.video import annotator

        image = annotator.decode_jpeg(frame.data)
        if image is None:
            return False
        plan = self.policy.step(self._skipped_since_detect)
        self._skipped_since_detect = 0 if plan.run_detect else self._skipped_since_detect + 1
        if plan.gap_warning and not self._warned_gap:
            self._warned_gap = True
            logger.bind(tag=TAG).warning(
                f"[video] 相邻两次识别间隔 {plan.gap_frames} 帧，超过 max_skip_frames="
                f"{self.policy.config.max_skip_frames}：本机处理速度已低于设备推流帧率"
                f"（仅告警，视频与 JSON 内容不受影响）"
            )
        objects = self._analyze_frame(image, frame, plan)
        if plan.run_detect:
            self.processed += 1
            with self._presence_lock:
                self._latest_person_present = any(
                    person.get("detected") is True for person in objects
                )
                self._last_presence_detection_at = time.monotonic()
        else:
            self.skipped += 1
        self._records.append(
            RealtimeRecord(
                timestamp_ms=int(frame.timestamp_ms),
                span=span,
                persons=objects,
                clues=self._pop_clues(int(frame.timestamp_ms)),
            )
        )
        return plan.run_detect

    def _analyze_frame(self, image, frame: VideoFrame, plan) -> List[dict]:
        """复用 VideoPipeline 的单帧实现（检测 -> 跟踪 -> 人脸 -> 说话 -> 嘴部）。

        defer_speaking=True：实时阶段拿不到 ASR 句级区间，先存线索、轮末统一判定。
        """
        analyzer = _analyzer()
        owner = self.pipeline
        return analyzer(
            owner,
            image,
            frame,
            plan,
            self.segments,
            self.voiceprint_history,
            self.state,
            None,
            True,
        )

    def _pop_clues(self, timestamp_ms: int) -> dict:
        """取出该帧的说话人判定线索（_analyze_frame 在 defer_speaking 模式下写入）。"""
        clues = self.state.get("clues") or {}
        return clues.pop(timestamp_ms, {})

    # ------------------------------------------------------------ 输出
    def snapshot(self) -> List[dict]:
        return [record.as_dict() for record in self._records]

    def records_for(self, span: Optional[str]) -> List[dict]:
        return [r.as_dict() for r in self._records if r.span == span]

    def flush(self) -> None:
        """收尾：没有新的帧可喂时只需把状态清干净（记录已实时写入）。"""
        return None

    def policy_stats(self) -> dict:
        return self.policy.stats()

    def presence_snapshot(
        self, max_age_seconds: float, now: Optional[float] = None
    ) -> Optional[bool]:
        """Return the most recent actual detection, or None when it is stale."""
        current_time = time.monotonic() if now is None else float(now)
        with self._presence_lock:
            detected_at = self._last_presence_detection_at
            if detected_at is None or current_time - detected_at > max_age_seconds:
                return None
            return self._latest_person_present


# 直接复用 VideoPipeline 的私有单帧实现与状态构造，保证"实时"和"离线重放"
# 两条路径的结构化口径完全一致（同一份代码，不分叉）。
_ANALYZER = None


def _analyzer():
    global _ANALYZER
    if _ANALYZER is None:
        _ANALYZER = VideoPipeline._analyze_frame
    return _ANALYZER


def _new_pipeline_state(policy: LatestFramePolicy) -> dict:
    """与 VideoPipeline._new_state 同源，避免两处各写一份状态。"""
    from core.utils.video.detector import ByteTrackTracker
    from core.utils.video.speaker import MouthMotionTracker

    # 同 VideoPipeline._new_state：丢失容忍覆盖最长识别间隔
    max_misses = max(15, int(policy.config.max_skip_frames) + 5)
    return {
        "tracker": ByteTrackTracker(max_misses=max_misses),
        "scheduler": policy,
        "elapsed": [],
        "faces": {},
        "face_ids": {},
        "mouth_tracker": MouthMotionTracker(),
    }


class RealtimeVideoWorker:
    """把 RealtimeRound 包成后台线程：入队只做内存操作，绝不阻塞事件循环。"""

    def __init__(
        self,
        config: Optional[PipelineConfig] = None,
        pipeline: Optional[VideoPipeline] = None,
        session_id: str = "",
    ):
        self.config = config or PipelineConfig()
        self.pipeline = pipeline
        self.session_id = session_id
        # 必须把管线实例传进 round：_analyze_frame 是管线的未绑定方法，
        # 需要 self.detector / self.recognizer / self.speaker_detector 才能工作。
        self.round = RealtimeRound(self.config, pipeline=pipeline)
        self._queue: Deque[Tuple[VideoFrame, Optional[str]]] = deque()
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self.degraded = False
        self._consumed = 0
        # 入队总数 / 已处理总数：flush() 用它判断"处理完"而不只是"队列空了"
        self._pushed = 0
        self._done = 0

    # ------------------------------------------------------------ 生命周期
    def start(self) -> bool:
        if self._running:
            return True
        try:
            self._running = True
            self._thread = threading.Thread(
                target=self._loop, name=f"video-rt-{self.session_id or 'x'}", daemon=True
            )
            self._thread.start()
            return True
        except Exception as exc:  # noqa: BLE001
            self._running = False
            self.degraded = True
            logger.bind(tag=TAG).error(f"[video] 实时识别线程启动失败，降级为离线重放: {exc}")
            return False

    def stop(self, timeout: float = 2.0) -> None:
        with self._cond:
            self._running = False
            self._cond.notify_all()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)
            if thread.is_alive():
                logger.bind(tag=TAG).warning("[video] 实时识别线程未在超时内退出")
        self._thread = None

    def is_alive(self) -> bool:
        thread = self._thread
        return bool(thread is not None and thread.is_alive())

    # ------------------------------------------------------------ 输入
    def push(self, frame: VideoFrame, span: Optional[str] = None) -> None:
        with self._cond:
            self._queue.append((frame, span))
            self._pushed += 1
            self._cond.notify()

    def pending(self) -> int:
        with self._cond:
            return len(self._queue)

    def flush(self, timeout: float = 0.2) -> bool:
        """等"已入队的帧全部处理完"（带超时）；返回是否真的处理完。

        注意必须等 `_done` 追上 `_pushed`：只等队列空是不够的——
        批出队后仍在处理中，此时记录还没写全。
        """
        deadline = time.monotonic() + max(0.0, timeout)
        with self._cond:
            while self._running and self._done < self._pushed:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._cond.wait(remaining)
            return self._done >= self._pushed

    # ------------------------------------------------------------ 主循环
    def _loop(self) -> None:
        while True:
            with self._cond:
                while self._running and not self._queue:
                    self._cond.wait(1.0)
                if not self._running:
                    return
                batch = list(self._queue)
                self._queue.clear()
                self._cond.notify_all()
            self._consume(batch)

    def _consume(self, batch: Sequence[Tuple[VideoFrame, Optional[str]]]) -> None:
        """关键：一次消费里只检测**最新**那一帧，其余全部按跳过外推。

        唯一例外是冷启动（还没有任何跟踪轨迹时）：先检测最新帧把轨迹建起来，
        再把同一批里更早的帧当外推处理。否则"批内先到的帧"会因为无轨迹可循
        而全部拿不到 bbox，破坏"每一帧都有人物框"的口径。
        """
        if not batch:
            return
        try:
            rest = list(batch)
            if self.round.policy.detects == 0 and len(rest) > 1:
                # 冷启动：必须先真检测一帧把跟踪轨迹建起来，否则同批更早的帧
                # 无轨迹可循、拿不到 bbox。严格按到达顺序处理，避免时间轴倒流。
                first_frame, first_span = rest.pop(0)
                self.round.process(first_frame, first_span, self.pipeline)
            # 中间帧全部按"跳过"外推，只对最新那一帧再判一次要不要检测
            for frame, span in rest[:-1]:
                self.round.feed_skipped([frame], span)
            latest_frame, latest_span = rest[-1]
            self.round.process(latest_frame, latest_span, self.pipeline)
            self._consumed += len(batch)
            with self._cond:
                self._done += len(batch)
                self._cond.notify_all()
        except Exception as exc:  # noqa: BLE001 - 任何异常都只降级
            self.degraded = True
            logger.bind(tag=TAG).error(f"[video] 实时识别失败，将回退离线重放: {exc}")
            with self._cond:
                self._done += len(batch)
                self._cond.notify_all()

    # ------------------------------------------------------------ 轮次
    def reset_round(self) -> None:
        """一轮渲染完毕后重置：records / 策略计数 / 跟踪状态全部归零。

        线程本身复用（避免每轮新建线程），但轮次状态必须隔离，
        否则上一轮的人物、face_id、检测计数会污染下一轮。
        """
        with self._cond:
            self.round = RealtimeRound(self.config, pipeline=self.pipeline)
            self._pushed = 0
            self._done = 0
            self._consumed = 0
            self.degraded = False

    # ------------------------------------------------------------ 输出
    def snapshot(self) -> List[dict]:
        return self.round.snapshot()

    def presence_snapshot(
        self, max_age_seconds: float, now: Optional[float] = None
    ) -> Optional[bool]:
        return self.round.presence_snapshot(max_age_seconds, now=now)

    def records_for(self, span: Optional[str]) -> List[dict]:
        return self.round.records_for(span)

    def stats(self) -> dict:
        stats = self.round.policy_stats()
        stats["mode"] = "realtime"
        stats["consumed_frames"] = self._consumed
        stats["degraded"] = self.degraded
        return stats
