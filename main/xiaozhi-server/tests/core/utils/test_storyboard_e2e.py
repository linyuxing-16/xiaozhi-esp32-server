"""端到端：帧 → 会话 → 对话 → 发给 LLM 的 content 数组。

这是"普通视觉模型能看视频"这条需求的**最终验收口径**：

- 走 storyboard 模式时，发给 LLM 的消息里**一个 video_url 块都没有**，取而代之的是 image_url + 清单；
- 清单里的格子时间码能对上"第几秒发生了什么"；
- 小智输出段（⑤）在消息列表中的索引仍严格小于用户说话段（④）—— 这个顺序不能被分镜打乱；
- 走 video_url 模式时，行为与改动前完全一致（同一份产物，只是发送形态不同）。
"""
from __future__ import annotations

import re

import numpy as np
import pytest

from core.utils.dialogue import Dialogue
from core.utils.video.frames import VideoFrame, build_video_frame
from core.utils.video.round import put_round_messages
from core.utils.video.session import VideoSession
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
    class _Config:
        annotate = False
        jpeg_quality = 80
        fps = 10
        scheduler = None

    config = _Config()

    def analyze(self, frames, **kwargs):
        from core.utils.video.pipeline import AnalysisResult

        return AnalysisResult(ok=False, error="not used")

    def render_round(self, frames, records, **kwargs):
        from core.utils.video.pipeline import AnalysisResult

        return AnalysisResult(ok=False, error="not used")

    def close(self):
        pass


def _make_session(tmp_path, mode: str):
    out = tmp_path / "out"
    out.mkdir(exist_ok=True)
    config = {
        "video": {
            "enable": True,
            "output_dir": str(out),
            "fps": 10,
            "analyze": False,
            "max_segment_ms": 60000,
            "max_buffer_frames": 600,
            "image_fallback_max_ms": 500,
            "multimodal": {"mode": mode, "max_images": 2, "strategy": "compact", "min_frames": 4},
        }
    }
    session = VideoSession(
        config, session_id="e2e", output_dir=str(out),
        store=VideoStore(), pipeline=FakePipeline(),
    )
    session.storyboard_mode = mode
    return session


def _feed(session, count=200, interval_ms=100, scene_every=40):
    cache = {}
    for index in range(count):
        seed = index // scene_every
        if seed not in cache:
            cache[seed] = _jpeg(seed)
        session.push_frame_bytes(
            build_video_frame(cache[seed], index * interval_ms),
            timestamp_ms=index * interval_ms,
        )


def test_storyboard_round_has_no_video_url_blocks(tmp_path):
    """核心验收：storyboard 模式下发给 LLM 的内容里没有 video_url。"""
    session = _make_session(tmp_path, "storyboard")
    _feed(session)
    session.on_user_speech_start(0)
    session.on_user_speech_stop(19900)
    artifacts = session.build_round()
    assert artifacts.user_storyboard, "没有生成分镜"

    dialogue = Dialogue()
    dialogue.multimodal_mode = "storyboard"
    put_round_messages(dialogue, "用户说的话", artifacts)
    messages = dialogue.get_llm_dialogue()

    user_messages = [m for m in messages if m["role"] == "user"]
    assert user_messages
    types = []
    for message in user_messages:
        content = message["content"]
        if isinstance(content, list):
            types.extend(block["type"] for block in content)
    assert "video_url" not in types, "普通视觉模型收到 video_url 会报错"
    assert "image_url" in types, "必须至少有一张分镜图"
    session.close()


def test_storyboard_manifest_is_sent_as_text(tmp_path):
    """清单必须真的进到消息里（否则模型无法把格子号对应到时间）。"""
    session = _make_session(tmp_path, "storyboard")
    _feed(session)
    session.on_user_speech_start(0)
    session.on_user_speech_stop(19900)
    artifacts = session.build_round()

    dialogue = Dialogue()
    dialogue.multimodal_mode = "storyboard"
    put_round_messages(dialogue, "用户说的话", artifacts)
    messages = dialogue.get_llm_dialogue()

    texts = []
    for message in messages:
        content = message["content"]
        if isinstance(content, list):
            texts.extend(b["text"] for b in content if b["type"] == "text")
    joined = "\n".join(texts)
    assert "<storyboard" in joined, "清单头没有发出去"
    assert re.search(r"cell \d+ = \d\d:\d\d\.\d\d-\d\d:\d\d\.\d\d", joined), "清单里没有时间码"
    session.close()


def test_video_url_mode_still_sends_video_block(tmp_path):
    """对照：video_url 模式下同一份产物仍然发 video_url（旧行为不回归）。"""
    session = _make_session(tmp_path, "video_url")
    _feed(session)
    session.on_user_speech_start(0)
    session.on_user_speech_stop(19900)
    artifacts = session.build_round()
    assert artifacts.user_storyboard is None
    assert artifacts.user_video, "video_url 模式必须仍然产出 mp4"

    dialogue = Dialogue()
    put_round_messages(dialogue, "用户说的话", artifacts)
    messages = dialogue.get_llm_dialogue()
    types = []
    for message in messages:
        content = message["content"]
        if isinstance(content, list):
            types.extend(block["type"] for block in content)
    assert "video_url" in types
    session.close()


def test_tts_message_index_still_before_user_message(tmp_path):
    """⑤ 的硬要求不被分镜打乱：小智输出段索引 < 用户说话段索引。"""
    session = _make_session(tmp_path, "storyboard")
    _feed(session, count=400, scene_every=60)
    # 先走一段 TTS（小智说话时段的录像），再走用户说话段
    session.on_tts_start(0)
    session.on_tts_stop(8000)
    session.on_user_speech_start(9000)
    session.on_user_speech_stop(28000)
    artifacts = session.build_round()
    assert artifacts.tts_storyboard, "小智输出段也应该有分镜"
    assert artifacts.user_storyboard, "用户说话段应该有分镜"

    dialogue = Dialogue()
    dialogue.multimodal_mode = "storyboard"
    put_round_messages(dialogue, "用户说的话", artifacts)
    messages = dialogue.get_llm_dialogue()

    def has_block(message, want):
        content = message["content"]
        if not isinstance(content, list):
            return False
        return any(b["type"] == want for b in content)

    tts_text = "[小智（设备）输出音频时段的摄像头录像，无声]"
    indices = {}
    for position, message in enumerate(messages):
        if message["role"] != "user":
            continue
        if message["content"] == tts_text if isinstance(message["content"], str) else False:
            indices["tts"] = position
        elif isinstance(message["content"], list):
            # 两条消息都是 content 数组，用文本块区分：TTS 段的正文是固定那句话
            texts = [b.get("text", "") for b in message["content"] if b["type"] == "text"]
            if any(tts_text in t for t in texts):
                indices["tts"] = position
            elif any("用户说的话" in t for t in texts):
                indices["user"] = position
    assert "tts" in indices and "user" in indices, indices
    assert indices["tts"] < indices["user"]
    session.close()
