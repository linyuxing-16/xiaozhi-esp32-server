"""startToChat：说话人每一轮都携带（回归"只在首次出现时带一次"的老 bug）。"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from core.handle import receiveAudioHandle
from core.utils.multi_speaker import extract_speaker_and_content


class FakeLogger:
    def bind(self, **_kwargs):
        return self

    def info(self, *_args, **_kwargs):
        pass

    def debug(self, *_args, **_kwargs):
        pass

    def warning(self, *_args, **_kwargs):
        pass

    def error(self, *_args, **_kwargs):
        pass


class FakeExecutor:
    """同步执行提交的任务，便于直接断言 chat 收到了什么。"""

    def __init__(self):
        self.calls = []

    def submit(self, fn, *args, **kwargs):
        self.calls.append((fn, args, kwargs))
        return fn(*args, **kwargs)


class FakeChat:
    def __init__(self):
        self.calls = []

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))


def _make_conn(options=None, intent_result=False, sent=None):
    chat = FakeChat()
    conn = SimpleNamespace(
        need_bind=False,
        max_output_size=0,
        client_is_speaking=False,
        client_listen_mode="auto",
        client_abort=True,
        current_speaker="旧的脏值",
        logger=FakeLogger(),
        executor=FakeExecutor(),
        chat=chat,
        speaker_options=options if options is not None else {"turn_format": "json", "include_unknown": True},
    )
    conn.sent = sent if sent is not None else []
    return conn


@pytest.mark.asyncio
async def test_same_speaker_keeps_identity_every_turn(monkeypatch):
    """同一人连说 3 轮，3 轮都必须带 speaker（旧实现只有第 1 轮带）。"""
    calls = []

    async def _handle_intent(conn, text, speaker=None):
        calls.append(("intent", text, speaker))
        return False

    async def _send_stt(conn, text):
        calls.append(("stt", text))

    monkeypatch.setattr(receiveAudioHandle, "handle_user_intent", _handle_intent)
    monkeypatch.setattr(receiveAudioHandle, "send_stt_message", _send_stt)
    monkeypatch.setattr(receiveAudioHandle, "handleAbortMessage", lambda *_: None)
    monkeypatch.setattr(
        receiveAudioHandle, "check_device_output_limit", lambda *_: False
    )

    conn = _make_conn()
    for _ in range(3):
        await receiveAudioHandle.startToChat(conn, "今天吃什么", speaker="张三")

    assert len(conn.chat.calls) == 3
    for args, _kwargs in conn.chat.calls:
        assert args[0] == "今天吃什么"
        assert args[2] == "张三", "每一轮都应显式传出说话人"


@pytest.mark.asyncio
async def test_old_json_input_is_still_parsed(monkeypatch):
    """兼容旧调用：text 里带着 {"speaker","content"} 也要正确拆包。"""
    async def _handle_intent(conn, text, speaker=None):
        return False

    async def _send_stt(conn, text):
        pass

    monkeypatch.setattr(receiveAudioHandle, "handle_user_intent", _handle_intent)
    monkeypatch.setattr(receiveAudioHandle, "send_stt_message", _send_stt)
    monkeypatch.setattr(receiveAudioHandle, "handleAbortMessage", lambda *_: None)
    monkeypatch.setattr(
        receiveAudioHandle, "check_device_output_limit", lambda *_: False
    )

    conn = _make_conn()
    await receiveAudioHandle.startToChat(
        conn, '{"speaker":"李四","content":"我是他同事"}'
    )
    args, _kwargs = conn.chat.calls[0]
    assert args[0] == "我是他同事", "正文不能把整段 JSON 塞进历史"
    assert args[2] == "李四"


@pytest.mark.asyncio
async def test_no_speaker_degrades_to_plain_text(monkeypatch):
    async def _handle_intent(conn, text, speaker=None):
        return False

    async def _send_stt(conn, text):
        pass

    monkeypatch.setattr(receiveAudioHandle, "handle_user_intent", _handle_intent)
    monkeypatch.setattr(receiveAudioHandle, "send_stt_message", _send_stt)
    monkeypatch.setattr(receiveAudioHandle, "handleAbortMessage", lambda *_: None)
    monkeypatch.setattr(
        receiveAudioHandle, "check_device_output_limit", lambda *_: False
    )

    conn = _make_conn()
    await receiveAudioHandle.startToChat(conn, "今天吃什么")
    args, _kwargs = conn.chat.calls[0]
    assert args[0] == "今天吃什么"
    assert args[2] is None
    assert conn.current_speaker is None


@pytest.mark.asyncio
async def test_multi_speaker_turn_renders_lines_and_drops_single_identity(monkeypatch):
    """一段音频里两人交替时，正文逐句带名字，且不再外层再包一层 speaker。"""
    async def _handle_intent(conn, text, speaker=None):
        return False

    async def _send_stt(conn, text):
        pass

    monkeypatch.setattr(receiveAudioHandle, "handle_user_intent", _handle_intent)
    monkeypatch.setattr(receiveAudioHandle, "send_stt_message", _send_stt)
    monkeypatch.setattr(receiveAudioHandle, "handleAbortMessage", lambda *_: None)
    monkeypatch.setattr(
        receiveAudioHandle, "check_device_output_limit", lambda *_: False
    )

    conn = _make_conn()
    sentences = [
        {"text": "我下周出差。", "voiceprint_id": "张三"},
        {"text": "他出差我能放假吗？", "voiceprint_id": "李四"},
    ]
    await receiveAudioHandle.startToChat(
        conn, "我下周出差。他出差我能放假吗？", speaker="张三", sentences=sentences
    )
    args, _kwargs = conn.chat.calls[0]
    lines = args[0].split("\n")
    assert len(lines) == 2
    assert json.loads(lines[0])["speaker"] == "张三"
    assert json.loads(lines[1])["speaker"] == "李四"
    assert args[2] is None, "逐句已带身份，外层不应重复"


@pytest.mark.asyncio
async def test_intent_handled_does_not_chat(monkeypatch):
    async def _handle_intent(conn, text, speaker=None):
        return True

    monkeypatch.setattr(receiveAudioHandle, "handle_user_intent", _handle_intent)
    monkeypatch.setattr(receiveAudioHandle, "handleAbortMessage", lambda *_: None)
    monkeypatch.setattr(
        receiveAudioHandle, "check_device_output_limit", lambda *_: False
    )
    conn = _make_conn()
    await receiveAudioHandle.startToChat(conn, "播放音乐", speaker="张三")
    assert conn.chat.calls == []
