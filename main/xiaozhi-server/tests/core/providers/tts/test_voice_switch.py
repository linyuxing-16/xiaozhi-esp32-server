"""TTS 供应商换音色接口测试。

覆盖：
- 基类 TTSProviderBase 的 get_voice / set_voice / restart_stream_for_voice_switch；
- 音色不在 self.voice 的供应商覆写（minimax / paddle / tencent / fishspeech）；
- 不支持在线切换的供应商（gpt_sovits_v2 / v3 / DefaultTTS）返回 False；
- 双流式供应商 alibl_stream 换音色后重开会话的时机（下一句之前、只重开一次）。

构造一律用 object.__new__ 绕开 __init__（真构造要联网/读密钥），
不联网、不发请求。
"""
from __future__ import annotations

import asyncio

import pytest

from core.providers.tts.base import TTSProviderBase


# EdgeTTS 没有覆写换音色方法，等价于"基类行为"（基类是抽象类，无法直接实例化）
from core.providers.tts.edge import TTSProvider as _EdgeTTS


# ------------------------------------------------------------------ 基类
def _bare_provider(cls, voice="base_voice"):
    """构造一个只填了必需属性的 provider 实例（不跑 __init__）。"""
    obj = object.__new__(cls)
    if voice is not None:
        obj.voice = voice
    obj.model = "test-model"
    return obj


def test_base_get_voice_reads_voice_attr():
    provider = _bare_provider(_EdgeTTS, voice="v1")
    assert provider.get_voice() == "v1"


def test_base_get_voice_returns_none_when_missing():
    provider = _bare_provider(_EdgeTTS, voice=None)
    assert provider.get_voice() is None


def test_base_set_voice_updates_voice_attr():
    provider = _bare_provider(_EdgeTTS, voice="v1")
    assert provider.set_voice("v2") is True
    assert provider.voice == "v2"
    assert provider.get_voice() == "v2"


@pytest.mark.parametrize("bad", [None, "", "   "])
def test_base_set_voice_rejects_empty(bad):
    provider = _bare_provider(_EdgeTTS, voice="v1")
    assert provider.set_voice(bad) is False
    assert provider.voice == "v1"


def test_base_restart_is_noop():
    provider = _bare_provider(_EdgeTTS, voice="v1")
    assert provider.restart_stream_for_voice_switch() is None


# ------------------------------------------------------------------ minimax
def test_minimax_syncs_voice_setting():
    from core.providers.tts.minimax_httpstream import TTSProvider as MiniMaxTTS

    provider = _bare_provider(MiniMaxTTS, voice="old")
    provider.voice_setting = {"voice_id": "old", "speed": 1}
    assert provider.get_voice() == "old"
    assert provider.set_voice("new") is True
    assert provider.voice == "new"
    assert provider.voice_setting["voice_id"] == "new"
    # 其它音色参数不能被顺手改掉
    assert provider.voice_setting["speed"] == 1


def test_minimax_rejects_empty():
    from core.providers.tts.minimax_httpstream import TTSProvider as MiniMaxTTS

    provider = _bare_provider(MiniMaxTTS, voice="old")
    provider.voice_setting = {"voice_id": "old"}
    assert provider.set_voice("") is False
    assert provider.voice_setting["voice_id"] == "old"


# ------------------------------------------------------------------ paddle / tencent（整数音色）
def test_paddle_set_voice_converts_to_int():
    from core.providers.tts.paddle_speech import TTSProvider as PaddleTTS

    provider = _bare_provider(PaddleTTS, voice=None)
    provider.spk_id = 0
    assert provider.set_voice("3") is True
    assert provider.spk_id == 3
    assert provider.get_voice() == "3"


def test_paddle_set_voice_rejects_non_int():
    from core.providers.tts.paddle_speech import TTSProvider as PaddleTTS

    provider = _bare_provider(PaddleTTS, voice=None)
    provider.spk_id = 0
    assert provider.set_voice("not-a-number") is False
    assert provider.spk_id == 0


def test_tencent_set_voice_converts_to_int():
    from core.providers.tts.tencent import TTSProvider as TencentTTS

    provider = _bare_provider(TencentTTS, voice=None)
    provider.voice = 101
    assert provider.set_voice("502001") is True
    assert provider.voice == 502001


def test_tencent_set_voice_rejects_non_int():
    from core.providers.tts.tencent import TTSProvider as TencentTTS

    provider = _bare_provider(TencentTTS, voice=None)
    provider.voice = 101
    assert provider.set_voice("voice-id-string") is False
    assert provider.voice == 101


# ------------------------------------------------------------------ fishspeech
def test_fishspeech_writes_reference_id():
    from core.providers.tts.fishspeech import TTSProvider as FishTTS

    provider = _bare_provider(FishTTS, voice=None)
    provider.reference_id = None
    assert provider.get_voice() is None
    assert provider.set_voice("ref-123") is True
    assert provider.reference_id == "ref-123"
    assert provider.get_voice() == "ref-123"


# ------------------------------------------------------------------ 不支持切换的供应商
@pytest.mark.parametrize(
    "module_name, cls_name",
    [
        ("core.providers.tts.gpt_sovits_v2", "TTSProvider"),
        ("core.providers.tts.gpt_sovits_v3", "TTSProvider"),
    ],
)
def test_reference_audio_providers_reject_switch(module_name, cls_name):
    import importlib

    module = importlib.import_module(module_name)
    provider = _bare_provider(getattr(module, cls_name), voice=None)
    assert provider.get_voice() is None
    assert provider.set_voice("any") is False


def test_default_tts_rejects_switch():
    from core.providers.tts.default import DefaultTTS

    provider = _bare_provider(DefaultTTS, voice=None)
    assert provider.set_voice("any") is False


# ------------------------------------------------------------------ alibl 重开会话
class _StubAliBL:
    """只保留 alibl 换音色相关方法的桩，用来验证重开时机。"""

    def __init__(self):
        self.voice = "old_voice"
        self.model = "cosyvoice-v3-flash"
        self.ws = object()  # 非空：表示连接已建立
        self.conn = type("Conn", (), {"sentence_id": "sess-1"})()
        self._voice_reload_pending = False
        self.calls = []

    restart_stream_for_voice_switch = None  # 由测试绑定真方法
    _reload_session_for_voice_switch = None


def _make_alibl_with_real_methods():
    from core.providers.tts.alibl_stream import TTSProvider as AliBLTTS

    stub = _StubAliBL()

    async def finish_session(session_id):
        stub.calls.append(("finish", session_id))

    async def start_session(session_id):
        stub.calls.append(("start", session_id, stub.voice))

    stub.finish_session = finish_session
    stub.start_session = start_session
    stub.restart_stream_for_voice_switch = (
        AliBLTTS.restart_stream_for_voice_switch.__get__(stub)
    )
    stub._reload_session_for_voice_switch = (
        AliBLTTS._reload_session_for_voice_switch.__get__(stub)
    )
    # text_to_speak 会用到基类的流式分片方法，桩也要接上真实实现
    stub._match_stream_text = TTSProviderBase._match_stream_text.__get__(stub)
    stub.correct_words = {}
    stub._pending_prefix = ""
    return stub


def test_alibl_restart_marks_pending_without_touching_ws():
    stub = _make_alibl_with_real_methods()
    stub.restart_stream_for_voice_switch()
    assert stub._voice_reload_pending is True
    # 工具线程里不碰 ws：此时还没有任何会话动作
    assert stub.calls == []


def test_alibl_reload_reopens_session_with_new_voice():
    stub = _make_alibl_with_real_methods()
    stub.voice = "longanmin_v3"
    stub._voice_reload_pending = True
    asyncio.run(stub._reload_session_for_voice_switch())
    assert stub._voice_reload_pending is False
    assert stub.calls == [
        ("finish", "sess-1"),
        ("start", "sess-1", "longanmin_v3"),
    ]


def test_alibl_reload_skips_when_no_connection():
    stub = _make_alibl_with_real_methods()
    stub.ws = None
    asyncio.run(stub._reload_session_for_voice_switch())
    # 没连上时交给 start_session 自己建立连接，这里不做任何事
    assert stub.calls == []
    assert stub._voice_reload_pending is False


def test_alibl_reload_survives_finish_failure():
    stub = _make_alibl_with_real_methods()

    async def broken_finish(session_id):
        stub.calls.append(("finish-failed", session_id))
        raise RuntimeError("ws 已断开")

    stub.finish_session = broken_finish
    asyncio.run(stub._reload_session_for_voice_switch())
    # 结束旧会话失败也要继续重开，否则新音色永远不生效
    assert stub.calls == [
        ("finish-failed", "sess-1"),
        ("start", "sess-1", "old_voice"),
    ]


def test_alibl_text_to_speak_triggers_reload_before_sending():
    """text_to_speak 入口必须先重开会话、再发文本。"""
    from core.providers.tts.alibl_stream import TTSProvider as AliBLTTS

    stub = _make_alibl_with_real_methods()
    stub._voice_reload_pending = True
    stub.ws = None  # 让重开后 text_to_speak 以"连接不存在"提前返回，聚焦重开时机
    stub._correct_words_pattern = None
    stub._pending_prefix = ""

    class _WSStub:
        def __init__(self):
            self.sent = []

        async def send(self, payload):
            self.sent.append(payload)

    stub.ws = _WSStub()
    asyncio.run(AliBLTTS.text_to_speak(stub, "你好", None))
    # 重开会话发生在前，然后才是 continue-task
    assert stub.calls[0] == ("finish", "sess-1")
    assert stub.calls[1][0] == "start"
    assert stub._voice_reload_pending is False
    assert stub.ws.sent, "重开之后仍然要把文本发出去"
