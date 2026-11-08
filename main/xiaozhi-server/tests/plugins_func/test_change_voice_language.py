"""说话语言切换插件（change_voice_language）测试。

覆盖：
- 纯函数：语言归一、映射表解析（dict / 字符串 / 脏数据）、音色解析；
- 工具调用：命中普通话 / 闽南语、未配置、不支持的语言、恢复默认、
  供应商不支持切换、TTS 未初始化、异常不外抛。

全部用假 conn / 假 tts，不联网、不读真实配置。
"""
from __future__ import annotations

import pytest

from plugins_func.functions.change_voice_language import (
    FUNCTION_NAME,
    LANGUAGE_MANDARIN,
    LANGUAGE_MINNAN,
    SUPPORTED_LANGUAGES,
    change_voice_language,
    list_configured_languages,
    normalize_language,
    parse_voice_map,
    resolve_voice,
)
from plugins_func.register import Action, all_function_registry


# ------------------------------------------------------------------ 语言归一
@pytest.mark.parametrize(
    "raw, expected",
    [
        ("普通话", LANGUAGE_MANDARIN),
        ("国语", LANGUAGE_MANDARIN),
        ("中文", LANGUAGE_MANDARIN),
        ("zh", LANGUAGE_MANDARIN),
        ("zh-CN", LANGUAGE_MANDARIN),
        ("Mandarin", LANGUAGE_MANDARIN),
        ("闽南语", LANGUAGE_MINNAN),
        ("闽南话", LANGUAGE_MINNAN),
        ("台语", LANGUAGE_MINNAN),
        ("nan", LANGUAGE_MINNAN),
        ("Hokkien", LANGUAGE_MINNAN),
        (" 闽南语 ", LANGUAGE_MINNAN),
        ("日语", None),
        ("English", None),
        ("", None),
        (None, None),
    ],
)
def test_normalize_language(raw, expected):
    assert normalize_language(raw) == expected


def test_supported_languages_are_just_two():
    assert SUPPORTED_LANGUAGES == (LANGUAGE_MANDARIN, LANGUAGE_MINNAN)


# ------------------------------------------------------------------ 映射解析
def test_parse_voice_map_dict_form():
    raw = {
        "普通话": "longxiaochun_v3",
        "闽南语": {"voice": "longanmin_v3", "model": "cosyvoice-v3-flash"},
    }
    parsed = parse_voice_map(raw)
    assert parsed[LANGUAGE_MANDARIN] == {"voice": "longxiaochun_v3"}
    assert parsed[LANGUAGE_MINNAN] == {
        "voice": "longanmin_v3",
        "model": "cosyvoice-v3-flash",
    }


def test_parse_voice_map_string_form():
    parsed = parse_voice_map("普通话=lc_v3;闽南语=lan_v3")
    assert parsed == {
        LANGUAGE_MANDARIN: {"voice": "lc_v3"},
        LANGUAGE_MINNAN: {"voice": "lan_v3"},
    }


def test_parse_voice_map_string_with_colon_separator():
    parsed = parse_voice_map("台语: lan_v3")
    assert parsed == {LANGUAGE_MINNAN: {"voice": "lan_v3"}}


def test_parse_voice_map_skips_dirty_entries():
    parsed = parse_voice_map(
        {
            "普通话": "",  # 空值 -> 视为未配置，不写入
            "闽南语": None,  # 同上
            "不存在的语言": "x",  # 认识不了的语言 -> 归一后原样保留但值有效
            "": "y",  # 空键 -> 跳过
        }
    )
    # 空值/空键被丢弃；未知语言保留键但值有效（便于日志排查）
    assert LANGUAGE_MANDARIN not in parsed
    assert LANGUAGE_MINNAN not in parsed
    assert parsed["不存在的语言"] == {"voice": "x"}


def test_parse_voice_map_garbage_returns_empty():
    assert parse_voice_map(None) == {}
    assert parse_voice_map(123) == {}
    assert parse_voice_map([1, 2, 3]) == {}
    assert parse_voice_map("没有分隔符") == {}


def test_list_configured_languages_keeps_supported_order():
    parsed = parse_voice_map({"闽南语": "lan"})
    assert list_configured_languages(parsed) == [LANGUAGE_MINNAN]


# ------------------------------------------------------------------ 音色解析
def test_resolve_voice_hits_after_normalize():
    parsed = parse_voice_map({"普通话": "lc", "闽南语": "lan"})
    entry, reason = resolve_voice(parsed, "台语")
    assert entry == {"voice": "lan"}
    assert reason is None


def test_resolve_voice_unconfigured_vs_unsupported():
    parsed = parse_voice_map({"闽南语": "lan"})
    assert resolve_voice(parsed, "普通话") == (None, "unconfigured")
    assert resolve_voice(parsed, "日语") == (None, "unsupported")


# ------------------------------------------------------------------ 假对象
class FakeTTS:
    def __init__(self, voice="lan_minnan", model="cosyvoice-v3-flash", set_voice_ok=True):
        self.voice = voice
        self.model = model
        self.set_voice_ok = set_voice_ok
        self.set_voice_calls = []
        self.restart_calls = 0

    def get_voice(self):
        return self.voice

    def set_voice(self, voice):
        self.set_voice_calls.append(voice)
        if not self.set_voice_ok:
            return False
        self.voice = voice
        return True

    def restart_stream_for_voice_switch(self):
        self.restart_calls += 1


class FakeConn:
    def __init__(self, config=None, tts=None):
        self.config = config or {}
        self.tts = tts
        self._initial_tts_voice = "lan_minnan"
        self.tts_voice_language = None
        self.sentence_id = "sess-1"


def _conn_with_map(voices, tts=None, default_voice=None):
    plugin_config = {"voices": voices}
    if default_voice:
        plugin_config["default_voice"] = default_voice
    return FakeConn(
        config={"plugins": {FUNCTION_NAME: plugin_config}},
        tts=tts or FakeTTS(),
    )


# ------------------------------------------------------------------ 工具调用
def test_switch_to_mandarin_ok():
    tts = FakeTTS()
    conn = _conn_with_map({"普通话": "lc_v3", "闽南语": "lan_v3"}, tts=tts)
    result = change_voice_language(conn, language="普通话")
    assert result.action == Action.RESPONSE
    assert "普通话" in result.response
    assert tts.voice == "lc_v3"
    assert tts.set_voice_calls == ["lc_v3"]
    assert tts.restart_calls == 1
    assert conn.tts_voice_language == LANGUAGE_MANDARIN


def test_switch_to_minnan_ok_via_alias():
    tts = FakeTTS(voice="lc_v3")
    conn = _conn_with_map({"普通话": "lc_v3", "闽南语": "lan_v3"}, tts=tts)
    result = change_voice_language(conn, language="台语")
    assert result.action == Action.RESPONSE
    assert "闽南语" in result.response
    assert tts.voice == "lan_v3"
    assert conn.tts_voice_language == LANGUAGE_MINNAN


def test_switch_updates_model_when_configured():
    tts = FakeTTS(model="cosyvoice-v2")
    conn = _conn_with_map(
        {"普通话": {"voice": "lc_v3", "model": "cosyvoice-v3-flash"}}, tts=tts
    )
    change_voice_language(conn, language="普通话")
    assert tts.model == "cosyvoice-v3-flash"
    assert tts.voice == "lc_v3"


def test_unconfigured_language_does_not_switch():
    tts = FakeTTS()
    conn = _conn_with_map({"闽南语": "lan_v3"}, tts=tts)
    result = change_voice_language(conn, language="普通话")
    assert result.action == Action.RESPONSE
    assert "还没配置" in result.response
    assert tts.set_voice_calls == []
    assert tts.voice == "lan_minnan"


def test_unsupported_language_does_not_switch():
    tts = FakeTTS()
    conn = _conn_with_map({"普通话": "lc_v3", "闽南语": "lan_v3"}, tts=tts)
    result = change_voice_language(conn, language="日语")
    assert result.action == Action.RESPONSE
    assert "普通话" in result.response and "闽南语" in result.response
    assert tts.set_voice_calls == []


def test_restore_without_language_argument():
    """restore=true 时模型可以不传 language（schema 未强制 required）。"""
    tts = FakeTTS(voice="lan_v3")
    conn = _conn_with_map({"闽南语": "lan_v3"}, tts=tts, default_voice="lc_v3")
    result = change_voice_language(conn, restore=True)
    assert result.action == Action.RESPONSE
    assert tts.voice == "lc_v3"


def test_restore_uses_default_voice_from_config():
    tts = FakeTTS(voice="lc_v3")
    conn = _conn_with_map(
        {"普通话": "lc_v3", "闽南语": "lan_v3"}, tts=tts, default_voice="lan_v3"
    )
    result = change_voice_language(conn, restore=True)
    assert result.action == Action.RESPONSE
    assert tts.voice == "lan_v3"
    assert conn.tts_voice_language is None


def test_restore_falls_back_to_initial_snapshot():
    tts = FakeTTS(voice="lc_v3")
    conn = _conn_with_map({"普通话": "lc_v3"}, tts=tts)
    conn._initial_tts_voice = "snapshot_voice"
    change_voice_language(conn, restore=True)
    assert tts.voice == "snapshot_voice"


def test_restore_without_any_target_keeps_voice():
    tts = FakeTTS(voice="lc_v3")
    conn = _conn_with_map({"普通话": "lc_v3"}, tts=tts)
    conn._initial_tts_voice = None
    result = change_voice_language(conn, restore=True)
    assert result.action == Action.RESPONSE
    assert tts.set_voice_calls == []


def test_same_voice_does_not_restart_session():
    """已经是目标音色：不重开会话、不白打断当前播放。"""
    tts = FakeTTS(voice="lan_v3")
    conn = _conn_with_map({"闽南语": "lan_v3"}, tts=tts)
    result = change_voice_language(conn, language="闽南语")
    assert result.action == Action.RESPONSE
    assert tts.set_voice_calls == []
    assert tts.restart_calls == 0


def test_restore_when_already_initial_does_not_restart():
    tts = FakeTTS(voice="lan_v3")
    conn = _conn_with_map({"闽南语": "lan_v3"}, tts=tts)
    conn._initial_tts_voice = "lan_v3"
    result = change_voice_language(conn, restore=True)
    assert result.action == Action.RESPONSE
    assert tts.restart_calls == 0


def test_provider_not_supporting_switch():
    tts = FakeTTS(set_voice_ok=False)
    conn = _conn_with_map({"普通话": "lc_v3"}, tts=tts)
    result = change_voice_language(conn, language="普通话")
    assert result.action == Action.RESPONSE
    assert "不支持" in result.response


def test_tts_not_ready_does_not_raise():
    conn = FakeConn(config={}, tts=None)
    result = change_voice_language(conn, language="普通话")
    assert result.action == Action.RESPONSE
    assert result.response


def test_exception_is_swallowed():
    class BoomTTS(FakeTTS):
        def get_voice(self):
            raise RuntimeError("boom")

        def set_voice(self, voice):
            raise RuntimeError("boom")

    conn = _conn_with_map({"普通话": "lc_v3"}, tts=BoomTTS())
    result = change_voice_language(conn, language="普通话")
    assert result.action == Action.NONE


# ------------------------------------------------------------------ 注册
def test_plugin_is_registered_with_conn_arg():
    item = all_function_registry.get(FUNCTION_NAME)
    assert item is not None
    # SYSTEM_CTL 才会把 conn 传进来
    assert item.type is not None and item.type.code == 4
    assert item.description["function"]["name"] == FUNCTION_NAME
    enum = item.description["function"]["parameters"]["properties"]["language"]["enum"]
    assert enum == list(SUPPORTED_LANGUAGES)
