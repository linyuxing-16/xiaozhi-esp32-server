from __future__ import annotations

import asyncio
import json
import queue
import threading
from types import SimpleNamespace

from core.connection import ConnectionHandler
from core.providers.tts.dto.dto import ContentType, SentenceType
from core.utils.dialogue import Dialogue, Message


def _connection_for_proactive_test():
    connection = ConnectionHandler.__new__(ConnectionHandler)
    connection.dialogue = Dialogue()
    connection.dialogue.put(Message(role="system", content="系统提示"))
    connection.dialogue.put(Message(role="user", content="之前的问题"))
    connection.dialogue.put(Message(role="assistant", content="之前的回答"))
    connection._turn_lock = threading.Lock()
    connection._active_user_chats_lock = threading.Lock()
    connection._conversation_revision = 7
    connection.config = {"voiceprint": {}}
    connection.iot_states = {"灯": {"开关": True}}
    connection._current_turn_speaker = "张三"
    return connection


def test_judgement_uses_full_history_and_latest_device_state_without_mutating_history():
    connection = _connection_for_proactive_test()
    original_history_size = len(connection.dialogue.dialogue)

    messages, revision = connection._build_proactive_messages()

    assert [message["role"] for message in messages] == [
        "system",
        "user",
        "assistant",
        "user",
    ]
    assert messages[1]["content"] == "之前的问题"
    assert messages[2]["content"] == "之前的回答"
    assert "最新已上报设备状态" in messages[-1]["content"]
    assert json.dumps(connection.iot_states, ensure_ascii=False) in messages[-1]["content"]
    assert revision == 7
    assert len(connection.dialogue.dialogue) == original_history_size


def test_proactive_response_uses_existing_tts_queue_and_history():
    connection = _connection_for_proactive_test()
    sent = []

    async def send(payload):
        sent.append(json.loads(payload))

    class FakeTTS:
        def __init__(self):
            self.tts_text_queue = queue.Queue()
            self.tts_audio_queue = queue.Queue()
            self.stored = []

        def store_tts_text(self, sentence_id, text):
            self.stored.append((sentence_id, text))

    connection.tts = FakeTTS()
    connection.websocket = SimpleNamespace(send=send)
    connection.session_id = "proactive-test"
    connection.video_session = None
    connection.client_is_speaking = False

    asyncio.run(connection._queue_proactive_speech("你好呀"))

    queued = []
    while not connection.tts.tts_text_queue.empty():
        queued.append(connection.tts.tts_text_queue.get_nowait())
    assert [message.sentence_type for message in queued] == [
        SentenceType.FIRST,
        SentenceType.MIDDLE,
        SentenceType.LAST,
    ]
    assert queued[1].content_type == ContentType.TEXT
    assert queued[1].content_detail == "你好呀"
    assert connection.client_is_speaking is True
    assert connection.tts.stored == [(connection.sentence_id, "你好呀")]
    assert connection.dialogue.dialogue[-1].content == "你好呀"
    assert sent == [
        {"type": "tts", "state": "start", "session_id": "proactive-test"}
    ]
