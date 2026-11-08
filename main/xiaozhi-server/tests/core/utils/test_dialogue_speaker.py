
"""对话组装：说话人渲染 + 每轮 speakers_info 回归测试。"""
import json

import pytest

from core.utils.dialogue import Dialogue, Message

SPEAKERS = ["test1,张三,张三是一个程序员", "test2,李四,李四是一个产品经理"]


def _user_messages(messages):
    return [m for m in messages if m.get("role") == "user"]


def test_user_message_with_speaker_renders_json():
    d = Dialogue()
    d.put(Message(role="user", content="今天吃什么", speaker="张三"))
    msgs = d.get_llm_dialogue()
    assert json.loads(msgs[0]["content"]) == {"speaker": "张三", "content": "今天吃什么"}


def test_user_message_without_speaker_stays_plain():
    d = Dialogue()
    d.put(Message(role="user", content="今天吃什么"))
    assert d.get_llm_dialogue() == [{"role": "user", "content": "今天吃什么"}]


def test_assistant_message_never_gets_speaker():
    d = Dialogue()
    d.put(Message(role="assistant", content="吃面吧", speaker="张三"))
    assert d.get_llm_dialogue() == [{"role": "assistant", "content": "吃面吧"}]


def test_turn_format_text_mode_applies():
    d = Dialogue()
    d.turn_format = "text"
    d.put(Message(role="user", content="今天吃什么", speaker="张三"))
    assert d.get_llm_dialogue() == [{"role": "user", "content": "张三：今天吃什么"}]


def test_speakers_info_is_injected_every_turn():
    """回归：旧实现只在每个说话人首次出现时注入，第二轮起彻底消失。"""
    d = Dialogue()
    d.update_system_message("<memory></memory>")
    cfg = {"speakers": SPEAKERS, "inject_system_identity": True}

    d.put(Message(role="user", content="第一轮", speaker="张三"))
    first = d.get_llm_dialogue_with_memory(None, cfg, "张三")[0]["content"]
    d.put(Message(role="user", content="第二轮", speaker="张三"))
    second = d.get_llm_dialogue_with_memory(None, cfg, "张三")[0]["content"]

    assert "当前说话人：张三" in first
    assert "当前说话人：张三" in second, "同一人第二轮也必须注入说话人"


def test_speakers_info_switches_with_speaker():
    d = Dialogue()
    d.update_system_message("<memory></memory>")
    cfg = {"speakers": SPEAKERS}

    d.put(Message(role="user", content="我是张三", speaker="张三"))
    d.put(Message(role="user", content="我是李四", speaker="李四"))
    system = d.get_llm_dialogue_with_memory(None, cfg, "李四")[0]["content"]
    assert "当前说话人：李四" in system
    assert "当前说话人：张三" not in system


def test_speakers_info_disabled_by_config():
    d = Dialogue()
    d.update_system_message("<memory></memory>")
    cfg = {"speakers": SPEAKERS, "inject_system_identity": False}
    d.put(Message(role="user", content="你好", speaker="张三"))
    system = d.get_llm_dialogue_with_memory(None, cfg, "张三")[0]["content"]
    assert "<speakers_info>" not in system


def test_no_speakers_info_without_speaker():
    d = Dialogue()
    d.update_system_message("<memory></memory>")
    d.put(Message(role="user", content="你好"))
    system = d.get_llm_dialogue_with_memory(None, {"speakers": SPEAKERS}, None)[0][
        "content"
    ]
    assert "<speakers_info>" not in system


def test_attachments_message_keeps_speaker_in_first_text_block(tmp_path):
    from core.utils.video.round import put_round_messages
    from core.utils.video.session import RoundArtifacts

    video = tmp_path / "u.mp4"
    video.write_bytes(b"fake")
    dialogue = Dialogue()
    artifacts = RoundArtifacts(round_index=1, user_video=str(video))
    put_round_messages(dialogue, "我说的", artifacts, speaker="张三")
    blocks = dialogue.get_llm_dialogue()[0]["content"]
    text_blocks = [b for b in blocks if b.get("type") == "text"]
    assert json.loads(text_blocks[0]["text"]) == {"speaker": "张三", "content": "我说的"}
