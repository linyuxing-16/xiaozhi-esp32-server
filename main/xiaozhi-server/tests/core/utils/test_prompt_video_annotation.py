"""系统提示词里的 <video_annotation> 标注说明（契约 + 门控）。

覆盖：
- video.enable=false 时渲染结果与模板原文渲染逐字节相同（关闭零变化）；
- video.enable=true 时出现 <video_annotation>，且包含画面标注与摘要行语义；
- video.analyze / video.annotate 的两级细分门控；
- 必须走真实的 PromptManager：只改模板而不传渲染变量时，条件块永远不渲染；
- 契约测试：说明里提到的每个 token 都能在代码实际输出里复现，
  防止以后改标签文案（annotator.build_label）却忘记同步提示词。
"""
from __future__ import annotations

import os
import re
import uuid

import pytest
from jinja2 import Template

from core.utils.prompt_manager import EMOJI_List, PromptManager
from core.utils.video.annotator import build_label, short_face_id
from core.utils.video.multimodal import analysis_to_text
from core.utils.video.round import TTS_MESSAGE_TEXT

TEMPLATE_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__)))),
    "agent-base-prompt.txt",
)
LOCAL_TEMPLATE_PATH = os.path.join(os.path.dirname(TEMPLATE_PATH), "data", "prompt-local.txt")

BLOCK_OPEN = "<video_annotation>"

# 固定时间信息：否则 "关闭时逐字节相同" 的对比可能跨天失败
FIXED_TIME_INFO = ("2026-11-10", "星期一", "乙巳年十月廿一\n")


@pytest.fixture(autouse=True)
def _fixed_clock(monkeypatch):
    monkeypatch.setattr(
        PromptManager, "_get_current_time_info", lambda self: FIXED_TIME_INFO
    )


def _device_id() -> str:
    """每例用独立 device_id：PromptManager 有 device_prompt 缓存，复用会互相污染。"""
    return "dev_" + uuid.uuid4().hex[:12]


def _render(video_config: dict | None, template_path: str = TEMPLATE_PATH) -> str:
    config = {"prompt_template": template_path}
    if video_config is not None:
        config["video"] = video_config
    manager = PromptManager(config)
    return manager.build_enhanced_prompt(
        "你是小智。", _device_id(), emoji_enabled=True
    )


def _render_reference(template_path: str = TEMPLATE_PATH) -> str:
    """模板原文 + 完全相同的渲染参数，作为"改造前"的基准。"""
    with open(template_path, "r", encoding="utf-8") as handle:
        template_source = handle.read()
    manager = PromptManager({"prompt_template": template_path})
    today_date, today_weekday, lunar_date = manager._get_current_time_info()
    return Template(template_source).render(
        base_prompt="你是小智。",
        current_time="{{current_time}}",
        today_date=today_date,
        today_weekday=today_weekday,
        lunar_date=lunar_date,
        local_address="",
        weather_info="",
        emojiList=EMOJI_List,
        device_id="",
        client_ip=None,
        dynamic_context={},
        language="中文",
        emoji_enabled=True,
    )


def test_template_file_exists():
    assert os.path.exists(TEMPLATE_PATH), f"缺少默认模板: {TEMPLATE_PATH}"


def test_prompt_unchanged_when_video_disabled():
    """关闭视频时，渲染结果必须与"没有这段说明"逐字节相同。"""
    assert _render({"enable": False}) == _render_reference()


def test_prompt_unchanged_when_video_section_absent():
    """完全不配置 video 节时也一样——默认必须是关闭。"""
    assert _render(None) == _render_reference()


def test_block_present_when_video_enabled():
    prompt = _render({"enable": True})
    assert BLOCK_OPEN in prompt and "</video_annotation>" in prompt
    # 画框图例
    assert "Red box" in prompt and "Green box" in prompt
    assert "light-blue box" in prompt
    # 标签 token
    assert "id=<n>" in prompt
    assert "face=<xxxxxx>" in prompt
    assert "speaking" in prompt and "silent" in prompt
    # 摘要行语义
    assert "人物1" in prompt
    assert "说话帧" in prompt
    assert "未露出可识别人脸" in prompt
    # 输出形态
    assert "two clips" in prompt
    assert TTS_MESSAGE_TEXT in prompt


def test_block_hidden_when_analyze_off():
    prompt = _render({"enable": True, "analyze": False, "annotate": True})
    assert BLOCK_OPEN in prompt
    # 没有视觉分析就没有摘要、也不会画框
    assert "20/30" not in prompt
    assert "Red box" not in prompt
    # 但"两段无声录像"这层仍然需要，否则模型不知道画面从哪来
    assert "two clips" in prompt


def test_block_without_legend_when_annotate_off():
    prompt = _render({"enable": True, "analyze": True, "annotate": False})
    assert BLOCK_OPEN in prompt
    assert "20/30" in prompt
    assert "Red box" not in prompt
    assert "face=<xxxxxx>" not in prompt


def test_no_stray_jinja_left_in_rendered_prompt():
    for config in (
        {"enable": True},
        {"enable": True, "analyze": False},
        {"enable": True, "analyze": True, "annotate": False},
        {"enable": False},
    ):
        prompt = _render(config)
        assert "{%" not in prompt
        assert "{{" not in prompt.replace("{{current_time}}", "")


def test_prompt_manager_injects_flag_from_config():
    """守住关键坑：只把条件块写进模板、不传渲染变量时，块永远不出现。"""
    config = {"enable": True}
    manager = PromptManager({"prompt_template": TEMPLATE_PATH, "video": config})
    prompt = manager.build_enhanced_prompt("你是小智。", _device_id(), emoji_enabled=True)
    assert BLOCK_OPEN in prompt


def test_flag_defaults_match_video_session():
    """提示词门控的默认值必须与 VideoSession 一致（enable=False/analyze=True/annotate=True）。"""
    from core.utils.video.session import VideoSession

    session = VideoSession({}, session_id="prompt-contract")
    prompt = _render({"enable": True})
    assert session.analyze is True
    assert "Red box" in prompt  # annotate 默认 True 才有图例
    assert _render({}) == _render_reference()  # enable 默认 False


# --------------------------------------------------------------------------
# 契约：提示词里说的，必须是代码真做出来的
# --------------------------------------------------------------------------
@pytest.fixture()
def sample_analysis() -> dict:
    return {
        "type": "video",
        "kind": "user",
        "analysis": {
            "frames": [
                {
                    "persons": [
                        {"person_id": 1, "speaking": True, "face_id": "face_ab12cd34ef56"},
                        {"person_id": 2, "speaking": False, "detected": False},
                    ]
                }
            ]
        },
    }


def test_annotation_tokens_match_code_output(sample_analysis):
    prompt = _render({"enable": True})

    # 1) 摘要行：提示词里引用的 [用户说话视频] / 人物N / 说话帧 / 未露出可识别人脸
    summary = analysis_to_text([sample_analysis])
    assert summary.startswith("[用户说话视频]")
    assert "人物1" in summary
    assert "说话帧 1/1" in summary
    assert "未露出可识别人脸" in summary
    for token in ("[用户说话视频]", "人物1", "说话帧", "未露出可识别人脸"):
        assert token in prompt, f"提示词漏了摘要 token: {token}"
    assert "小智说话" in analysis_to_text([{**sample_analysis, "kind": "tts"}])

    # 2) 画面标签：提示词里写的 id= / face= / speaking / silent
    assert build_label(1, "face_ab12cd34ef56", True) == "id=1 face=34ef56 speaking"
    assert build_label(2, None, False) == "id=2 silent"
    assert "id=<n>" in prompt
    assert "face=<xxxxxx>" in prompt
    assert short_face_id("face_ab12cd34ef56") == "34ef56"
    assert "last 6 characters" in prompt  # 说明里必须写明"后 6 位"

    # 3) 两段录像的文案来自 round.TTS_MESSAGE_TEXT，说明里必须原文引用
    assert TTS_MESSAGE_TEXT == "[小智（设备）输出音频时段的摄像头录像，无声]"
    assert TTS_MESSAGE_TEXT in prompt


def test_legend_colors_match_annotator_constants():
    """提示词说的红/绿/浅蓝必须与 annotator 的颜色常量一致（BGR）。"""
    from core.utils.video import annotator

    prompt = _render({"enable": True})
    # BGR：(0,0,255)=红(说话) / (0,200,0)=绿(未说话) / (255,160,0)=浅蓝(人脸)
    assert annotator.PERSON_SPEAKING_COLOR == (0, 0, 255)
    assert annotator.PERSON_COLOR == (0, 200, 0)
    assert annotator.FACE_COLOR == (255, 160, 0)
    assert "Red box" in prompt and "that person is speaking" in prompt
    assert "Green box" in prompt and "not speaking" in prompt


def test_local_template_in_sync():
    """本机个人模板（git 忽略）也必须带同一段说明，否则本地跑起来会缺说明。"""
    if not os.path.exists(LOCAL_TEMPLATE_PATH):
        pytest.skip("没有 data/prompt-local.txt（个人本地模板）")
    with open(LOCAL_TEMPLATE_PATH, "r", encoding="utf-8") as handle:
        source = handle.read()
    assert "{%- if video_enabled %}" in source
    assert BLOCK_OPEN in source
    # 与默认模板的说明正文必须一致（只允许外层空白差异）
    local_body = re.search(r"<video_annotation>(.*?)</video_annotation>", source, re.S)
    with open(TEMPLATE_PATH, "r", encoding="utf-8") as handle:
        default_body = re.search(
            r"<video_annotation>(.*?)</video_annotation>", handle.read(), re.S
        )
    assert local_body and default_body
    assert local_body.group(1).strip() == default_body.group(1).strip()
