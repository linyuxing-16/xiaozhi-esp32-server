"""分镜在 VideoSession 里的接线：模式开关、产物登记、会话结束清理。

这一层容易出的问题是"分镜产物没进 VideoStore"——那样会话结束后图片会永远留在磁盘上（违反⑥）。
另外要守住"mode=video_url 时零副作用"：不走分镜的会话不应该多出任何图片。
"""
from __future__ import annotations

import os

import numpy as np
import pytest

from core.utils.video.frames import VideoFrame
from core.utils.video.session import RoundArtifacts, VideoSession
from core.utils.video.store import VideoStore


def _jpeg(seed: int, width: int = 320, height: int = 240) -> bytes:
    import cv2

    rng = np.random.default_rng(seed * 17 + 3)
    base = rng.integers(30, 200, (6, 8, 3), dtype=np.uint8)
    img = np.repeat(np.repeat(base, height // 6 + 1, axis=0), width // 8 + 1, axis=1)
    img = img[:height, :width, :]
    noise = rng.integers(-8, 9, (height, width, 3), dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


class FakePipeline:
    """分镜路径不需要 YOLO/人脸；给一个最小可用的假管线，避免加载真实模型。"""

    class _Config:
        annotate = False
        jpeg_quality = 80
        fps = 10
        scheduler = None

    config = _Config()

    def analyze(self, frames, **kwargs):
        from core.utils.video.pipeline import AnalysisResult

        return AnalysisResult(ok=False, error="fake pipeline not used")

    def render_round(self, frames, records, **kwargs):
        from core.utils.video.pipeline import AnalysisResult

        return AnalysisResult(ok=False, error="fake pipeline not used")

    def close(self):
        pass


def _session(tmp_path, mode: str, analyze: bool = False):
    config = {
        "video": {
            "enable": True,
            "output_dir": str(tmp_path / "out"),
            "fps": 10,
            "analyze": analyze,
            "max_segment_ms": 60000,
            "max_buffer_frames": 600,
            "image_fallback_max_ms": 500,
            "multimodal": {"mode": mode, "max_images": 2, "strategy": "compact"},
        }
    }
    session = VideoSession(
        config,
        session_id="sess-sb",
        output_dir=str(tmp_path / "out"),
        store=VideoStore(),
        pipeline=FakePipeline() if analyze else None,
    )
    session.storyboard_mode = mode
    return session


def _push(session, count=200, interval_ms=100, scene_every=40):
    cache = {}
    for index in range(count):
        seed = index // scene_every
        if seed not in cache:
            cache[seed] = _jpeg(seed)
        session.push_frame_bytes(
            __import__("core.utils.video.frames", fromlist=["build_video_frame"]).build_video_frame(
                cache[seed], index * interval_ms
            ),
            timestamp_ms=index * interval_ms,
        )


@pytest.fixture()
def tmp_out(tmp_path):
    (tmp_path / "out").mkdir()
    return tmp_path


def test_storyboard_mode_produces_images(tmp_out):
    """storyboard 模式下，一轮结束应产出分镜图与清单。"""
    session = _session(tmp_out, "storyboard")
    _push(session)
    session.on_user_speech_start(0)
    session.on_user_speech_stop(19900)
    artifacts = session.build_round()
    assert artifacts.user_storyboard is not None
    assert artifacts.user_storyboard["images"]
    assert "cell 1" in artifacts.user_storyboard["manifest"]
    assert artifacts.has_video is True
    session.close()


def test_video_url_mode_produces_no_storyboard(tmp_out):
    """mode=video_url 时零副作用：不产分镜，不留下 PNG。"""
    session = _session(tmp_out, "video_url")
    _push(session)
    session.on_user_speech_start(0)
    session.on_user_speech_stop(19900)
    artifacts = session.build_round()
    assert artifacts.user_storyboard is None
    assert artifacts.tts_storyboard is None
    session.close()


def test_storyboard_images_are_registered_in_store(tmp_out):
    """分镜图必须登记进 VideoStore（否则会话结束后永远留在磁盘上，违反⑥）。"""
    session = _session(tmp_out, "storyboard")
    _push(session)
    session.on_user_speech_start(0)
    session.on_user_speech_stop(19900)
    artifacts = session.build_round()
    images = artifacts.user_storyboard["images"]
    assert images
    for path in images:
        assert session.store.refcount(path) >= 1
    session.close()


def test_session_close_deletes_storyboard_images(tmp_out):
    """会话结束：分镜图与视频一起删干净。"""
    session = _session(tmp_out, "storyboard")
    _push(session)
    session.on_user_speech_start(0)
    session.on_user_speech_stop(19900)
    artifacts = session.build_round()
    images = list(artifacts.user_storyboard["images"])
    assert all(os.path.exists(path) for path in images)
    session.close()
    assert all(not os.path.exists(path) for path in images)


def test_storyboard_attachment_shape(tmp_out):
    """分镜附件在 Message.attachments 里的形态：type=storyboard + images + manifest。"""
    session = _session(tmp_out, "storyboard")
    _push(session)
    session.on_user_speech_start(0)
    session.on_user_speech_stop(19900)
    artifacts = session.build_round()
    attachments = artifacts.attachments()
    storyboards = [a for a in attachments if a["type"] == "storyboard"]
    assert len(storyboards) == 1
    assert storyboards[0]["kind"] == "user"
    assert storyboards[0]["images"]
    assert storyboards[0]["manifest"]
    session.close()


def test_short_clip_prefers_image_fallback_over_storyboard(tmp_out):
    """<500ms 的片段优先走既有短视频兜底（已有实测依据），不分镜。"""
    session = _session(tmp_out, "storyboard")
    _push(session, count=4, interval_ms=100, scene_every=1)
    session.on_user_speech_start(0)
    session.on_user_speech_stop(350)
    artifacts = session.build_round()
    assert artifacts.user_storyboard is None
    assert artifacts.user_images          # 走的是抽帧图片路径
    session.close()


def test_off_mode_skips_rendering_entirely(tmp_out):
    """off 模式：不渲染、不分析、不落 mp4/PNG（画面反正不会发出去）。"""
    session = _session(tmp_out, "off")
    _push(session)
    session.on_user_speech_start(0)
    session.on_user_speech_stop(19900)
    artifacts = session.build_round()
    assert artifacts.user_video is None
    assert artifacts.user_images == []
    assert artifacts.user_storyboard is None
    assert artifacts.has_video is False
    session.close()


def test_span_over_max_span_ms_skips_storyboard(tmp_out):
    """段时长超过 multimodal.max_span_ms 时跳过出图（事前约束，避免一张图塞几分钟）。"""
    session = _session(tmp_out, "storyboard")
    session.multimodal_config["max_span_ms"] = 5000
    _push(session, count=300, interval_ms=100)
    session.on_user_speech_start(0)
    session.on_user_speech_stop(29900)          # 29.9 秒 > 5 秒上限
    artifacts = session.build_round()
    assert artifacts.user_storyboard is None
    assert any("max_span_ms" in note for note in artifacts.notes)
    session.close()


def test_span_within_max_span_ms_produces_storyboard(tmp_out):
    session = _session(tmp_out, "storyboard")
    session.multimodal_config["max_span_ms"] = 30000
    _push(session, count=200, interval_ms=100)
    session.on_user_speech_start(0)
    session.on_user_speech_stop(19900)
    artifacts = session.build_round()
    assert artifacts.user_storyboard is not None
    session.close()


def test_round_artifacts_media_attachments_include_storyboard():
    """media_attachments 同时保留分镜与视频两个候选，由 mode 在组装时二选一。"""
    attachments = RoundArtifacts.media_attachments(
        "user",
        "data/video/x.mp4",
        [],
        None,
        {"images": ["a.png"], "manifest": "m"},
    )
    types = [a["type"] for a in attachments]
    assert "storyboard" in types
    assert "video" in types
