"""视觉分析管线的单元测试（逐帧人物/人脸/说话信息 + 实时调度）。

覆盖：
- 跟踪补帧：降频下每一帧仍有 bbox，且可用 detected 区分真检测/外推；
- person_id 在单段视频内不跳变；
- 人脸不可识别时 face_id 字段缺失（不写空串、不猜）；
- 结构化 JSON 通过 schema 校验；
- 实时性统计可用。
"""
from __future__ import annotations

import numpy as np
import pytest

from core.utils.video.detector import ByteTrackTracker, Detection
from core.utils.video.face import FaceObservation
from core.utils.video.frames import VideoFrame
from core.utils.video.pipeline import PipelineConfig, VideoPipeline
from core.utils.video.scheduler import LatestFramePolicy, SchedulerConfig
from core.utils.video.speaker import (
    HeuristicSpeakerDetector,
    SpeechSegment,
    SpeakerCandidate,
)


class FakeDetector:
    """返回固定人数与位置的假检测器（可移动）。"""

    name = "fake"

    def __init__(self, boxes):
        self.boxes = boxes
        self.calls = 0

    def detect(self, image):
        self.calls += 1
        return [Detection(*box, score=0.9) for box in self.boxes]


class FakeRecognizer:
    """可配置"能否识别"的假人脸识别器。"""

    enabled = True

    def __init__(self, recognizable=True):
        self.recognizable = recognizable
        self.calls = 0

    def detect(self, image):
        self.calls += 1
        height, width = image.shape[:2]
        return [
            FaceObservation(
                bbox=[int(width * 0.35), int(height * 0.1), int(width * 0.6), int(height * 0.45)],
                det_score=0.95 if self.recognizable else 0.3,
                embedding=np.ones(16, dtype=np.float32) if self.recognizable else None,
                yaw=5.0,
                quality=0.9 if self.recognizable else 0.1,
            )
        ]

    def identify(self, observation):
        return "face_global_1" if self.recognizable and observation.recognizable() else None

    def close(self):
        pass


@pytest.fixture(autouse=True)
def _clean_output_dir():
    """测试产物写到系统临时目录，避免污染仓库 tmp/。"""
    import shutil
    import tempfile

    path = tempfile.mkdtemp(prefix="xzpipe_")
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def _jpeg_frames(count=12, width=320, height=240):
    import cv2

    frames = []
    for index in range(count):
        image = np.full((height, width, 3), 40, dtype=np.uint8)
        cv2.rectangle(image, (100, 60), (180, 220), (200, 200, 200), -1)
        ok, buffer = cv2.imencode(".jpg", image)
        assert ok
        frames.append(
            VideoFrame(data=buffer.tobytes(), timestamp_ms=index * 100, width=width, height=height)
        )
    return frames


def test_policy_min_gap_cadence():
    """min_gap_frames=3：每 3 帧最多识别 1 次。"""
    policy = LatestFramePolicy(SchedulerConfig(min_gap_frames=3, face_every_n_detects=5))
    # 模拟"每帧都到达、且处理足够快"：gap 依次为 0,1,2,0,1,2...
    plans = []
    gap = 0
    for _ in range(7):
        plan = policy.step(gap)
        plans.append(plan)
        gap = 0 if plan.run_detect else gap + 1
    # 第一帧必检测（建立跟踪轨迹），之后每 3 帧一次
    assert [p.run_detect for p in plans] == [True, False, False, True, False, False, True]


def test_policy_gap_drives_detection_not_time_budget():
    """识别频率由"跳过了几帧"决定，与任何毫秒预算无关。"""
    policy = LatestFramePolicy(SchedulerConfig(min_gap_frames=2))
    # 处理很快：每次只跳过 1 帧 -> 每帧都检测
    assert policy.step(1).run_detect is True
    assert policy.step(1).run_detect is True
    # 处理很慢：一次跳过 9 帧 -> 照样只检测"最新那一帧"
    assert policy.step(9).run_detect is True
    stats = policy.stats()
    assert stats["detects"] == 3
    assert stats["max_gap_frames"] == 9
    # 策略自身不做任何"按耗时调间隔"的动作：不存在 target_budget_ms 参与
    assert "target_budget_ms" not in stats


def test_policy_warns_when_gap_exceeds_max_but_keeps_data():
    """超过 max_skip_frames 只告警，不改变记录。"""
    policy = LatestFramePolicy(SchedulerConfig(min_gap_frames=2, max_skip_frames=12))
    assert policy.step(20).gap_warning is True
    assert policy.stats()["gap_warnings"] == 1
    # 告警不影响"这帧仍然被检测"这一事实
    assert policy.stats()["detects"] == 1


def test_policy_skip_never_detects():
    policy = LatestFramePolicy(SchedulerConfig(min_gap_frames=2))
    plan = policy.skip()
    assert plan.run_detect is False
    assert plan.run_face is False
    assert policy.stats()["skipped_frames"] == 1
    assert policy.stats()["detects"] == 0


def test_policy_face_runs_every_n_detects():
    policy = LatestFramePolicy(SchedulerConfig(min_gap_frames=1, face_every_n_detects=3))
    # 第 1 次检测就跑人脸，之后每 3 次检测一次
    faces = [policy.step(0).run_face for _ in range(7)]
    assert faces == [True, False, False, True, False, False, True]


def test_scheduler_backward_compatible_old_keys():
    """旧配置（detect_every_n_frames / max_detect_interval）仍能构造等价配置。"""
    config = SchedulerConfig.from_config(
        {"detect_every_n_frames": 6, "max_detect_interval": 12, "face_every_n_frames": 15}
    )
    assert config.min_gap_frames == 6
    assert config.max_skip_frames == 12
    assert config.face_every_n_detects == 3  # round(15 / 6) = 3
    # 旧名只读别名仍可读
    assert config.detect_every_n_frames == 6
    assert config.max_detect_interval == 12


def test_scheduler_bounds_are_corrected():
    config = SchedulerConfig.from_config(
        {"min_gap_frames": 10, "max_skip_frames": 3}
    )
    assert config.min_gap_frames == 10
    assert config.max_skip_frames == 10  # 抬升到 min，不抛异常


def test_tracker_keeps_id_when_detection_skipped():
    tracker = ByteTrackTracker()
    first = tracker.step([Detection(100, 60, 180, 220, 0.9)], detected=True)
    assert len(first) == 1
    pid = first[0].track_id

    second = tracker.step([], detected=False)
    assert len(second) == 1
    assert second[0].track_id == pid
    assert second[0].detected is False
    assert second[0].detection.as_bbox() == [100, 60, 180, 220]


def test_pipeline_every_frame_has_bbox_and_detected_flag(_clean_output_dir):
    pipeline = VideoPipeline(
        PipelineConfig(fps=10, annotate=True),
        output_dir=_clean_output_dir,
        detector=FakeDetector([(100, 60, 180, 220)]),
        recognizer=FakeRecognizer(recognizable=True),
    )
    frames = _jpeg_frames(12)
    result = pipeline.analyze(frames, session_id="s1", name="unit")
    assert result.ok
    assert len(result.frames) == 12

    # 每一帧都要有 bbox；降频下用 detected 区分真检测与外推
    for entry in result.frames:
        assert entry["persons"], "每一帧都应有人物 bbox（跟踪补帧）"
        for person in entry["persons"]:
            assert len(person["bbox"]) == 4
            assert "person_id" in person
            assert "speaking" in person
            assert "detected" in person

    detected = [p["detected"] for entry in result.frames for p in entry["persons"]]
    assert any(detected)
    assert not all(detected), "降频下应存在跟踪外推帧（detected=false）"

    # 降采样判据：detected=false 帧占比由 min_gap_frames 决定（默认 2 -> 最多 1/2）
    min_gap = PipelineConfig().scheduler.min_gap_frames
    assert result.stats["tracked_only_ratio"] <= 1.0 - 1.0 / min_gap + 1e-3

    # person_id 全程不跳变
    ids = {p["person_id"] for entry in result.frames for p in entry["persons"]}
    assert len(ids) == 1

    # schema 校验
    validate_frames_schema(result.frames)
    pipeline.close()


def test_pipeline_omits_face_id_when_not_recognizable(_clean_output_dir):
    pipeline = VideoPipeline(
        PipelineConfig(fps=10, annotate=False),
        output_dir=_clean_output_dir,
        detector=FakeDetector([(100, 60, 180, 220)]),
        recognizer=FakeRecognizer(recognizable=False),
    )
    result = pipeline.analyze(_jpeg_frames(4), session_id="s2", name="unit")
    assert result.ok
    for entry in result.frames:
        for person in entry["persons"]:
            # 口径：没露出可识别人脸就不做人脸识别，face_id 字段缺失
            assert "face_id" not in person
    pipeline.close()


def test_pipeline_attaches_face_id_when_recognizable(_clean_output_dir):
    pipeline = VideoPipeline(
        PipelineConfig(fps=10, annotate=False),
        output_dir=_clean_output_dir,
        detector=FakeDetector([(100, 60, 180, 220)]),
        recognizer=FakeRecognizer(recognizable=True),
    )
    result = pipeline.analyze(_jpeg_frames(4), session_id="s3", name="unit")
    assert result.ok
    face_ids = {
        person.get("face_id") for entry in result.frames for person in entry["persons"]
    }
    assert face_ids == {"face_global_1"}
    pipeline.close()


def test_heuristic_speaker_prefers_frontal_moving_mouth():
    detector = HeuristicSpeakerDetector({"threshold": 0.5})
    candidates = [
        SpeakerCandidate(
            person_id=1,
            face_box=[0, 0, 160, 160],
            frame_width=320,
            frame_height=240,
            frontal_score=1.0,
            mouth_motion=0.9,
            face_id="face_a",
        ),
        SpeakerCandidate(
            person_id=2,
            face_box=[0, 0, 40, 40],
            frame_width=320,
            frame_height=240,
            frontal_score=0.2,
            mouth_motion=0.0,
            face_id="face_b",
        ),
    ]
    segment = SpeechSegment(start_ms=0, end_ms=1000, voiceprint_id="spk_1")
    scores = detector.score(candidates, segment, voiceprint_history={"face_a": "spk_1"})
    assert scores[0].person_id == 1
    assert detector.decide(scores, detector.threshold) == 1


def test_heuristic_speaker_marks_nobody_when_below_threshold():
    detector = HeuristicSpeakerDetector({"threshold": 0.99})
    candidates = [
        SpeakerCandidate(
            person_id=7,
            face_box=[0, 0, 32, 32],
            frame_width=320,
            frame_height=240,
            frontal_score=0.1,
            mouth_motion=0.0,
        )
    ]
    scores = detector.score(candidates, SpeechSegment(0, 1000))
    assert detector.decide(scores, detector.threshold) is None


def validate_frames_schema(frames):
    """逐帧结构化 schema 校验（每帧每人物的必需字段）。"""
    assert isinstance(frames, list)
    for entry in frames:
        assert "timestamp_ms" in entry and isinstance(entry["timestamp_ms"], int)
        assert "persons" in entry and isinstance(entry["persons"], list)
        for person in entry["persons"]:
            assert isinstance(person["person_id"], int)
            assert isinstance(person["bbox"], list) and len(person["bbox"]) == 4
            assert all(isinstance(v, int) for v in person["bbox"])
            assert isinstance(person["speaking"], bool)
            assert isinstance(person["detected"], bool)
            if "face_id" in person:
                assert isinstance(person["face_id"], str) and person["face_id"]
                assert person["face_id"] not in ("", "unknown", "None")