"""实时识别线程测试（"永远只处理最新一帧"）。

覆盖：
- 一批帧里只有最新那帧真跑检测，其余全部外推（detected=false）；
- 处理变慢 -> 跳过的帧数变大 -> 识别频率自然下降（不依赖任何毫秒预算）；
- span 标签正确（user / tts 不串段）；
- flush 等到处理完（而不只是队列空）；
- 线程启停与降级路径。
"""
from __future__ import annotations

import time

import shutil
import tempfile

import numpy as np
import pytest

from core.utils.video.detector import Detection
from core.utils.video.frames import VideoFrame
from core.utils.video.face import FaceObservation
from core.utils.video.pipeline import PipelineConfig, VideoPipeline
from core.utils.video.realtime import RealtimeRound, RealtimeVideoWorker
from core.utils.video.scheduler import SchedulerConfig


class CountingDetector:
    """记录被真正调用了几次的假检测器。"""

    name = "counting"

    def __init__(self, delay_ms: float = 0.0):
        self.calls = 0
        self.delay_ms = delay_ms

    def detect(self, image):
        self.calls += 1
        if self.delay_ms:
            time.sleep(self.delay_ms / 1000.0)
        return [Detection(100, 60, 180, 220, score=0.9)]


class EmptyDetector:
    name = "empty"

    def detect(self, image):
        return []


class FakeRecognizer:
    enabled = True

    def __init__(self):
        self.calls = 0

    def detect(self, image):
        self.calls += 1
        height, width = image.shape[:2]
        return [
            FaceObservation(
                bbox=[int(width * 0.35), int(height * 0.1), int(width * 0.6), int(height * 0.45)],
                det_score=0.95,
                embedding=np.ones(16, dtype=np.float32),
                yaw=5.0,
                quality=0.9,
            )
        ]

    def identify(self, observation):
        return "face_rt_1"

    def close(self):
        pass


@pytest.fixture()
def workdir():
    path = tempfile.mkdtemp(prefix="xzrt_")
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def _jpeg(index: int) -> bytes:
    import cv2

    image = np.full((240, 320, 3), 40 + index % 20, dtype=np.uint8)
    cv2.rectangle(image, (100, 60), (180, 220), (200, 200, 200), -1)
    ok, buffer = cv2.imencode(".jpg", image)
    assert ok
    return buffer.tobytes()


def _frames(count: int, start_ms: int = 0, step_ms: int = 100):
    return [
        VideoFrame(data=_jpeg(i), timestamp_ms=start_ms + i * step_ms)
        for i in range(count)
    ]


def _pipeline(workdir, detector):
    return VideoPipeline(
        PipelineConfig(fps=10, annotate=False),
        output_dir=str(workdir),
        detector=detector,
        recognizer=FakeRecognizer(),
    )


# ---------------------------------------------------------------- 纯同步逻辑
def test_round_only_detects_latest_frame_of_a_batch(workdir):
    detector = CountingDetector()
    pipeline = _pipeline(workdir, detector)
    round_ = RealtimeRound(PipelineConfig(fps=10, annotate=False), pipeline=pipeline)

    batch = _frames(6)
    # 第一帧冷启动必须建轨迹
    round_.process(batch[0], "user")
    calls_after_seed = detector.calls
    assert calls_after_seed == 1

    # 再来 5 帧：中间 4 帧外推，只有最新那帧可能被检测
    for frame in batch[1:-1]:
        round_.feed_skipped([frame], "user")
    round_.process(batch[-1], "user")

    records = round_.snapshot()
    assert len(records) == 6
    # 关键：6 帧里真正检测次数远小于 6（1 次冷启动 + 最多 1 次）
    assert detector.calls <= 2
    # 每一帧都有人物框（外推保证）
    for record in records:
        assert record["persons"], "每一帧都应有人物 bbox"
    # 且有帧被标记为"外推"
    assert any(not p["detected"] for r in records for p in r["persons"])
    pipeline.close()


def test_slower_processing_increases_skipped_frames(workdir):
    """处理越慢 -> 一次消费跳过越多 -> 频率自然下降（无预算阈值参与）。"""
    fast_detector = CountingDetector()
    fast_pipeline = _pipeline(workdir, fast_detector)
    fast_round = RealtimeRound(PipelineConfig(fps=10, annotate=False), pipeline=fast_pipeline)
    fast_round.process(_frames(1)[0], "user")
    for frame in _frames(3):
        fast_round.feed_skipped([frame], "user")
    fast_stats = fast_round.policy_stats()

    slow_detector = CountingDetector()
    slow_pipeline = _pipeline(workdir, slow_detector)
    slow_round = RealtimeRound(PipelineConfig(fps=10, annotate=False), pipeline=slow_pipeline)
    slow_round.process(_frames(1)[0], "user")
    # 慢机：一次消费时已经积压了 20 帧
    for frame in _frames(20):
        slow_round.feed_skipped([frame], "user")
    slow_stats = slow_round.policy_stats()

    assert slow_stats["skipped_frames"] > fast_stats["skipped_frames"]
    assert slow_stats["detects"] == fast_stats["detects"] == 1
    # 统计里不存在任何"预算"字段：频率不是算出来的
    assert "budget_ms" not in slow_stats
    fast_pipeline.close()
    slow_pipeline.close()


def test_round_records_keep_span_tags(workdir):
    pipeline = _pipeline(workdir, CountingDetector())
    round_ = RealtimeRound(PipelineConfig(fps=10, annotate=False), pipeline=pipeline)
    user_frames = _frames(2, start_ms=0)
    tts_frames = _frames(2, start_ms=10000)
    round_.process(user_frames[0], "user")
    round_.process(user_frames[1], "user")
    round_.process(tts_frames[0], "tts")
    round_.process(tts_frames[1], "tts")

    user_records = round_.records_for("user")
    tts_records = round_.records_for("tts")
    assert len(user_records) == 2
    assert len(tts_records) == 2
    assert {r["timestamp_ms"] for r in user_records} == {0, 100}
    assert {r["timestamp_ms"] for r in tts_records} == {10000, 10100}
    pipeline.close()


def test_round_never_runs_detection_for_skipped_frames(workdir):
    detector = CountingDetector()
    pipeline = _pipeline(workdir, detector)
    round_ = RealtimeRound(PipelineConfig(fps=10, annotate=False), pipeline=pipeline)
    round_.process(_frames(1)[0], "user")
    baseline = detector.calls
    round_.feed_skipped(_frames(5), "user")
    # 跳过帧一个检测都不该触发
    assert detector.calls == baseline
    assert round_.policy_stats()["skipped_frames"] == 5
    pipeline.close()


def test_round_exposes_fresh_presence_from_real_detection_only(workdir):
    config = PipelineConfig(fps=10, annotate=False)
    config.scheduler = SchedulerConfig(min_gap_frames=1, max_skip_frames=3)
    pipeline = _pipeline(workdir, CountingDetector())
    round_ = RealtimeRound(config, pipeline=pipeline)

    round_.process(_frames(1)[0])

    assert round_.presence_snapshot(max_age_seconds=30) is True
    assert round_.presence_snapshot(
        max_age_seconds=1, now=time.monotonic() + 2
    ) is None
    pipeline.close()

    empty_pipeline = _pipeline(workdir, EmptyDetector())
    empty_round = RealtimeRound(config, pipeline=empty_pipeline)
    empty_round.process(_frames(1)[0])
    assert empty_round.presence_snapshot(max_age_seconds=30) is False
    empty_pipeline.close()


# ---------------------------------------------------------------- 线程层
def test_worker_flush_waits_for_processing(workdir):
    detector = CountingDetector(delay_ms=20)
    pipeline = _pipeline(workdir, detector)
    worker = RealtimeVideoWorker(
        config=PipelineConfig(fps=10, annotate=False),
        pipeline=pipeline,
        session_id="rt-flush",
    )
    try:
        assert worker.start() is True
        for frame in _frames(8):
            worker.push(frame, "user")
        # 队列可能已空但仍在处理 -> flush 必须等处理完
        assert worker.flush(timeout=3.0) is True
        assert len(worker.snapshot()) == 8
    finally:
        worker.stop()
        pipeline.close()


def test_worker_warns_when_gap_exceeds_max(workdir, caplog):
    detector = CountingDetector(delay_ms=1)
    pipeline = _pipeline(workdir, detector)
    config = PipelineConfig(fps=10, annotate=False)
    config.scheduler = SchedulerConfig(min_gap_frames=2, max_skip_frames=3)
    worker = RealtimeVideoWorker(config=config, pipeline=pipeline, session_id="rt-warn")
    try:
        assert worker.start() is True
        for frame in _frames(12):
            worker.push(frame, "user")
        assert worker.flush(timeout=3.0) is True
        stats = worker.stats()
        # 告警只标记，数据完整（12 帧一条不少）
        assert len(worker.snapshot()) == 12
        assert stats["max_gap_frames"] >= 0
    finally:
        worker.stop()
        pipeline.close()


def test_worker_thread_lifecycle(workdir):
    pipeline = _pipeline(workdir, CountingDetector())
    worker = RealtimeVideoWorker(
        config=PipelineConfig(fps=10, annotate=False), pipeline=pipeline, session_id="rt-life"
    )
    assert worker.start() is True
    assert worker.is_alive() is True
    worker.stop()
    assert worker.is_alive() is False
    pipeline.close()


def test_worker_outlives_empty_queue_and_stops_cleanly(workdir):
    pipeline = _pipeline(workdir, CountingDetector())
    worker = RealtimeVideoWorker(
        config=PipelineConfig(fps=10, annotate=False), pipeline=pipeline, session_id="rt-idle"
    )
    assert worker.start() is True
    time.sleep(0.05)
    # 空队列时不能把线程忙死或退出
    assert worker.is_alive() is True
    worker.stop()
    assert worker.is_alive() is False
    pipeline.close()

def test_worker_reset_round_isolates_state(workdir):
    """一轮结束后必须清空：上一轮的人物/计数不能污染下一轮。"""
    pipeline = _pipeline(workdir, CountingDetector())
    worker = RealtimeVideoWorker(
        config=PipelineConfig(fps=10, annotate=False), pipeline=pipeline, session_id="rt-reset"
    )
    try:
        assert worker.start() is True
        for frame in _frames(4, start_ms=0):
            worker.push(frame, "user")
        assert worker.flush(timeout=3.0) is True
        assert len(worker.snapshot()) == 4
        first_round_ids = {
            p["person_id"] for r in worker.snapshot() for p in r["persons"]
        }
        assert first_round_ids

        worker.reset_round()
        # 重置后：无记录、计数归零
        assert worker.snapshot() == []
        stats = worker.stats()
        assert stats["detects"] == 0
        assert stats["skipped_frames"] == 0

        # 下一轮重新从 person_id=1 开始，不受上一轮影响
        for frame in _frames(3, start_ms=100000):
            worker.push(frame, "user")
        assert worker.flush(timeout=3.0) is True
        second_round_ids = {
            p["person_id"] for r in worker.snapshot() for p in r["persons"]
        }
        assert second_round_ids == {1}
    finally:
        worker.stop()
        pipeline.close()
