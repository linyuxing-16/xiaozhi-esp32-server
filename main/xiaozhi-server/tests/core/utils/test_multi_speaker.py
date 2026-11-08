"""多说话人身份格式化纯函数测试。

覆盖：三种 turn_format、名字转义、逐句合并/拆行、三种 roster 模式、
配置解析与缺省值、记忆行格式、ASR 文本拆包。
"""
from __future__ import annotations

import json

from core.utils.multi_speaker import (
    UNKNOWN_SPEAKER,
    build_speakers_info,
    extract_speaker_and_content,
    format_memory_content,
    format_memory_line,
    format_turn_content,
    format_turn_sentences,
    get_speaker_options,
    normalize_speaker,
    parse_speakers_config,
)

SPEAKERS = [
    "test1,张三,张三是一个程序员",
    "test2,李四,李四是一个产品经理",
    "test3,王五,王五是一个设计师",
]


# --------------------------------------------------------------- turn_format
def test_format_turn_content_json_is_parseable():
    raw = format_turn_content("张三", "今天吃什么")
    assert json.loads(raw) == {"speaker": "张三", "content": "今天吃什么"}


def test_format_turn_content_text_mode():
    assert format_turn_content("张三", "今天吃什么", "text") == "张三：今天吃什么"


def test_format_turn_content_none_mode_returns_body():
    assert format_turn_content("张三", "今天吃什么", "none") == "今天吃什么"


def test_format_turn_content_without_speaker_is_plain_text():
    """声纹关闭时必须与改造前逐字节一致。"""
    for mode in ("json", "text", "none"):
        assert format_turn_content(None, "今天吃什么", mode) == "今天吃什么"


def test_format_turn_content_escapes_quotes_and_newlines():
    raw = format_turn_content('张"三', "第一行\n第二行")
    parsed = json.loads(raw)
    assert parsed["speaker"] == '张"三'
    assert parsed["content"] == "第一行\n第二行"


def test_format_turn_content_unknown_format_falls_back_to_json():
    assert json.loads(format_turn_content("张三", "嗨", "bogus"))["speaker"] == "张三"


# ------------------------------------------------------------- 逐句多人渲染
def test_format_turn_sentences_merges_consecutive_same_speaker():
    sentences = [
        {"text": "我下周出差。", "voiceprint_id": "张三"},
        {"text": "大概三天。", "voiceprint_id": "张三"},
    ]
    raw = format_turn_sentences(sentences, default_speaker="张三")
    parsed = json.loads(raw)
    assert parsed == {"speaker": "张三", "content": "我下周出差。大概三天。"}


def test_format_turn_sentences_splits_when_speaker_changes():
    sentences = [
        {"text": "我下周出差。", "voiceprint_id": "张三"},
        {"text": "他出差我能放假吗？", "voiceprint_id": "李四"},
        {"text": "三天太久了。", "voiceprint_id": "李四"},
    ]
    lines = format_turn_sentences(sentences, default_speaker="张三").split("\n")
    assert len(lines) == 2, "连续同一人应合并成一行"
    assert json.loads(lines[0]) == {"speaker": "张三", "content": "我下周出差。"}
    assert json.loads(lines[1]) == {
        "speaker": "李四",
        "content": "他出差我能放假吗？三天太久了。",
    }


def test_format_turn_sentences_falls_back_to_default_speaker():
    sentences = [{"text": "你好", "voiceprint_id": None}]
    parsed = json.loads(format_turn_sentences(sentences, default_speaker="张三"))
    assert parsed["speaker"] == "张三"


def test_format_turn_sentences_without_sentences_uses_plain_content():
    assert format_turn_sentences(None, default_speaker=None) == ""


def test_format_turn_sentences_supports_object_sentences():
    class _Sentence:
        text = "你好"
        voiceprint_id = "张三"

    parsed = json.loads(format_turn_sentences([_Sentence()], default_speaker="张三"))
    assert parsed == {"speaker": "张三", "content": "你好"}


# ---------------------------------------------------------- speakers_info
def test_build_speakers_info_current_mode_lists_only_speaker():
    info = build_speakers_info("李四", SPEAKERS)
    assert "<speakers_info>" in info and "</speakers_info>" in info
    assert "当前说话人：李四" in info
    assert "李四是一个产品经理" in info
    assert "张三" not in info, "current 模式不应列别人的资料"


def test_build_speakers_info_full_mode_lists_roster_and_truncates():
    info = build_speakers_info("张三", SPEAKERS, roster_mode="full", roster_max_speakers=2)
    assert "张三是一个程序员" in info
    assert "李四是一个产品经理" in info
    assert "王五" not in info, "应按 roster_max_speakers 截断"


def test_build_speakers_info_none_mode_has_no_profile():
    info = build_speakers_info("张三", SPEAKERS, roster_mode="none")
    assert "当前说话人：张三" in info
    assert "程序员" not in info


def test_build_speakers_info_empty_without_speaker():
    assert build_speakers_info(None, SPEAKERS) == ""
    assert build_speakers_info("", SPEAKERS) == ""


def test_build_speakers_info_unknown_speaker_has_no_roster():
    info = build_speakers_info(UNKNOWN_SPEAKER, SPEAKERS)
    assert "当前说话人：未知说话人" in info
    assert "程序员" not in info


# --------------------------------------------------- 未注册说话人自动编号标注
def test_build_speakers_info_marks_auto_id():
    """自动编号要标明"未登记姓名"，避免大模型把它当成人名。"""
    info = build_speakers_info("unk_a1b2c3d4", SPEAKERS, auto_id_prefix="unk_")
    assert "当前说话人：unk_a1b2c3d4" in info
    assert "尚未登记姓名" in info
    assert "不要把它当作真实姓名" in info


def test_build_speakers_info_auto_id_prefix_empty_keeps_legacy():
    """不传前缀（默认）时行为必须与历史完全一致，不能凭空多出一行。"""
    info = build_speakers_info("unk_a1b2c3d4", SPEAKERS)
    assert "尚未登记姓名" not in info


def test_build_speakers_info_registered_name_not_marked_as_unknown():
    """已注册的人名不能被标成"未登记"。"""
    info = build_speakers_info("张三", SPEAKERS, auto_id_prefix="unk_")
    assert "尚未登记姓名" not in info
    assert "- 张三：张三是一个程序员" in info


# ------------------------------------------------------------- 配置与归一化
def test_get_speaker_options_defaults():
    options = get_speaker_options({})
    assert options["turn_format"] == "json"
    assert options["roster_mode"] == "current"
    assert options["per_sentence"] is False


def test_get_speaker_options_normalizes_values():
    options = get_speaker_options(
        {
            "turn_format": "TEXT",
            "roster_mode": "bogus",
            "per_sentence": "true",
            "roster_max_speakers": "5",
            "max_sentences": 0,
        }
    )
    assert options["turn_format"] == "text"
    assert options["roster_mode"] == "current"  # 非法值回落默认
    assert options["per_sentence"] is True
    assert options["roster_max_speakers"] == 5
    assert options["max_sentences"] >= 1


def test_parse_speakers_config_skips_bad_entries():
    parsed = parse_speakers_config(["test1,张三,程序员", "只有id", ""])
    assert parsed == [{"id": "test1", "name": "张三", "description": "程序员"}]


def test_normalize_speaker_handles_unknown():
    assert normalize_speaker(None) is None
    assert normalize_speaker("  ") is None
    assert normalize_speaker(UNKNOWN_SPEAKER) == UNKNOWN_SPEAKER
    assert normalize_speaker(UNKNOWN_SPEAKER, include_unknown=False) is None
    assert normalize_speaker(" 张三 ") == "张三"


# ------------------------------------------------------------------- 记忆
def test_format_memory_line_marks_user_speaker():
    assert format_memory_line("user", "张三", "你好") == "User(张三): 你好"
    assert format_memory_line("user", None, "你好") == "User: 你好"
    assert format_memory_line("assistant", "张三", "你好呀") == "Assistant: 你好呀"


def test_format_memory_content_only_prefixes_user():
    assert format_memory_content("user", "张三", "你好") == "[张三] 你好"
    assert format_memory_content("assistant", "张三", "你好") == "你好"


# ------------------------------------------------------------- ASR 文本拆包
def test_extract_speaker_and_content_from_json():
    assert extract_speaker_and_content(
        '{"speaker":"张三","content":"在吗"}'
    ) == ("张三", "在吗")


def test_extract_speaker_and_content_strips_funasr_json():
    speaker, content = extract_speaker_and_content(
        '{"content":"在吗","language":"zh","emotion":"neutral"}'
    )
    assert speaker is None
    assert content == "在吗"


def test_extract_speaker_and_content_plain_text():
    assert extract_speaker_and_content("在吗") == (None, "在吗")
