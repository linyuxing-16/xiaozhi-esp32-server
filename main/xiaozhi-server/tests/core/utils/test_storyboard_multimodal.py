"""多模态投喂形态：video_url（旧行为）/ storyboard（分镜图）/ off / auto。

这一层是"视频以什么形式发给 LLM"的唯一开关。核心契约：

- **video_url 模式必须与改动前逐字节相同**（老网关不受影响）；
- **storyboard 模式的消息里不能出现任何 video_url 块**（否则普通视觉模型会报错）；
- auto 按供应商的 supports_video 分流；认不出来的配置值退回 video_url。
"""
from __future__ import annotations

import base64

import pytest

from core.utils.dialogue import Dialogue, Message
from core.utils.video.multimodal import (
    build_content_blocks,
    resolve_mode,
    storyboard_attachment,
)


@pytest.fixture()
def video_file(tmp_path):
    path = tmp_path / "clip.mp4"
    path.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"payload" * 20)
    return str(path)


@pytest.fixture()
def png_files(tmp_path):
    paths = []
    for index in range(2):
        path = tmp_path / ("sheet%d.png" % (index + 1))
        path.write_bytes(b"\x89PNG\r\n\x1a\n" + bytes(64))
        paths.append(str(path))
    return paths


MANIFEST = '<storyboard kind="user" span="30.00" frames="10" images="2">\ncell 1 = 00:00.00-00:03.00  k=2'


# ---------------------------------------------------------------- resolve_mode


@pytest.mark.parametrize(
    "configured,supports_video,expected",
    [
        ("video_url", True, "video_url"),
        ("video_url", False, "video_url"),      # 显式配置永远生效，不看能力
        ("storyboard", True, "storyboard"),
        ("storyboard", False, "storyboard"),
        ("off", True, "off"),
        ("auto", True, "video_url"),           # 能力优先：支持视频就走旧路径
        ("auto", False, "storyboard"),         # 不支持视频就自动分镜
        (None, True, "video_url"),             # 未配置 = auto
        (None, False, "storyboard"),
        ("nonsense", True, "video_url"),       # 认不出来退回旧行为
        ("nonsense", False, "storyboard"),
    ],
)
def test_resolve_mode(configured, supports_video, expected):
    config = {} if configured is None else {"multimodal": {"mode": configured}}
    assert resolve_mode(config, supports_video) == expected


def test_resolve_mode_without_config():
    assert resolve_mode({}, True) == "video_url"
    assert resolve_mode(None, False) == "storyboard"


# ---------------------------------------------------------------- video_url 模式


def test_video_url_mode_emits_video_block(video_file):
    """默认模式（video_url）必须原样发出 video_url 内容块。"""
    blocks = build_content_blocks(
        "用户说的话", [{"type": "video", "kind": "user", "path": video_file}]
    )
    types = [block["type"] for block in blocks]
    assert "video_url" in types
    video_block = next(block for block in blocks if block["type"] == "video_url")
    assert video_block["video_url"]["url"].startswith("data:video/mp4;base64,")
    # 解码后与原文件逐字节一致
    encoded = video_block["video_url"]["url"].split(",", 1)[1]
    with open(video_file, "rb") as handle:
        assert base64.b64decode(encoded) == handle.read()


def test_default_mode_is_video_url(video_file):
    """不传 mode 时与改动前完全一致（向后兼容的硬契约）。"""
    attachments = [{"type": "video", "kind": "user", "path": video_file}]
    assert build_content_blocks("hi", attachments) == build_content_blocks(
        "hi", attachments, "video_url"
    )


# ---------------------------------------------------------------- storyboard 模式


def test_storyboard_mode_emits_images_and_manifest(png_files, video_file):
    """分镜模式：发 image_url 块 + 清单文本块，**不发 video_url**。"""
    attachments = [
        {"type": "video", "kind": "user", "path": video_file},
        storyboard_attachment(png_files, MANIFEST, "user"),
    ]
    blocks = build_content_blocks("用户说的话", attachments, "storyboard")
    types = [block["type"] for block in blocks]
    assert "video_url" not in types
    assert types.count("image_url") == len(png_files)
    texts = [block["text"] for block in blocks if block["type"] == "text"]
    assert any("cell 1 = 00:00.00-00:03.00" in text for text in texts)


def test_storyboard_images_are_data_urls(png_files):
    blocks = build_content_blocks(
        "", [storyboard_attachment(png_files, MANIFEST, "user")], "storyboard"
    )
    image_blocks = [block for block in blocks if block["type"] == "image_url"]
    assert image_blocks
    for block in image_blocks:
        assert block["image_url"]["url"].startswith("data:image/png;base64,")


def test_storyboard_skips_missing_images(tmp_path):
    """清单仍然发，缺图只跳过（不能因为一张图丢了整条消息）。"""
    attachment = storyboard_attachment([str(tmp_path / "missing.png")], MANIFEST, "user")
    blocks = build_content_blocks("hi", [attachment], "storyboard")
    assert all(block["type"] != "image_url" for block in blocks)
    assert any(block["type"] == "text" and "cell 1" in block["text"] for block in blocks)


def test_storyboard_mode_ignores_video_attachment(video_file):
    """只有视频、没有分镜附件时，storyboard 模式不该把 video_url 发出去。"""
    blocks = build_content_blocks(
        "hi", [{"type": "video", "kind": "user", "path": video_file}], "storyboard"
    )
    assert all(block["type"] != "video_url" for block in blocks)


# ---------------------------------------------------------------- off 模式


def test_off_mode_emits_text_only(png_files, video_file):
    """off：画面一律不发，只留文本。"""
    attachments = [
        {"type": "video", "kind": "user", "path": video_file},
        {"type": "image", "kind": "user", "path": png_files[0]},
        storyboard_attachment(png_files, MANIFEST, "user"),
    ]
    blocks = build_content_blocks("用户说的话", attachments, "off")
    assert [block["type"] for block in blocks] == ["text"]
    assert blocks[0]["text"] == "用户说的话"


# ---------------------------------------------------------------- 无附件


def test_no_attachments_is_single_text_block():
    for mode in ("video_url", "storyboard", "off"):
        assert build_content_blocks("hi", [], mode) == [{"type": "text", "text": "hi"}]


# ---------------------------------------------------------------- Dialogue 接线


def test_dialogue_defaults_to_video_url_mode(video_file):
    """未设置 multimodal_mode 时，Dialogue 必须走旧行为。"""
    dialogue = Dialogue()
    dialogue.put(
        Message(
            role="user",
            content="hi",
            attachments=[{"type": "video", "kind": "user", "path": video_file}],
        )
    )
    messages = dialogue.get_llm_dialogue()
    types = [block["type"] for block in messages[0]["content"]]
    assert "video_url" in types


def test_dialogue_respects_storyboard_mode(png_files, video_file):
    dialogue = Dialogue()
    dialogue.multimodal_mode = "storyboard"
    dialogue.put(
        Message(
            role="user",
            content="hi",
            attachments=[
                {"type": "video", "kind": "user", "path": video_file},
                storyboard_attachment(png_files, MANIFEST, "user"),
            ],
        )
    )
    messages = dialogue.get_llm_dialogue()
    types = [block["type"] for block in messages[0]["content"]]
    assert "video_url" not in types
    assert "image_url" in types


# ---------------------------------------------------------------- supports_video 默认值


def test_llm_base_declares_no_video_support():
    """普通 LLM 适配器默认不支持视频 —— 这是 auto 分流的依据。"""
    from core.providers.llm.base import LLMProviderBase

    assert LLMProviderBase.supports_video is False


def test_video_capable_providers_override_flag():
    """声明了支持视频的适配器必须覆盖这个默认值。"""
    from core.providers.llm.video_url.video_url import LLMProvider as VideoProvider

    assert VideoProvider.supports_video is True
