from __future__ import annotations

from types import SimpleNamespace

import pytest

from core.providers.tools.device_iot.iot_handler import handleIotStatus
from core.utils.video.proactive import (
    ProactivePresenceGate,
    parse_proactive_decision,
)


def test_decision_cooldown_is_clamped_to_configured_safe_bounds():
    too_short = parse_proactive_decision(
        '{"should_speak":false,"response":"","cooldown_seconds":0}', 2, 600
    )
    too_long = parse_proactive_decision(
        '{"should_speak":true,"response":"你好","cooldown_seconds":900}', 2, 600
    )

    assert too_short.cooldown_seconds == 2
    assert too_short.should_speak is False
    assert too_long.cooldown_seconds == 600
    assert too_long.response == "你好"


@pytest.mark.parametrize(
    "content",
    [
        "not json",
        '{"should_speak":"yes","response":"你好","cooldown_seconds":5}',
        '{"should_speak":true,"response":"","cooldown_seconds":5}',
        '{"should_speak":false,"response":"","cooldown_seconds":true}',
    ],
)
def test_invalid_decision_is_rejected(content):
    with pytest.raises(ValueError):
        parse_proactive_decision(content, 2, 600)


def test_gate_waits_for_presence_idle_state_and_model_cooldown():
    gate = ProactivePresenceGate(error_retry_seconds=60)

    assert gate.try_begin(None, busy=False, now=0) is False
    assert gate.try_begin(False, busy=False, now=0) is False
    assert gate.try_begin(True, busy=True, now=0) is False
    assert gate.try_begin(True, busy=False, now=0) is True
    assert gate.try_begin(True, busy=False, now=1) is False

    gate.complete(30, now=2)
    assert gate.try_begin(True, busy=False, now=31) is False
    assert gate.try_begin(True, busy=False, now=32) is True
    gate.complete(2, now=32)

    assert gate.try_begin(True, busy=False, now=33) is False
    assert gate.try_begin(None, busy=False, now=34) is False
    assert gate.try_begin(True, busy=False, now=35) is True


def test_gate_applies_retry_backoff_after_model_error():
    gate = ProactivePresenceGate(error_retry_seconds=60)
    assert gate.try_begin(True, busy=False, now=10) is True

    gate.fail(now=10)

    assert gate.try_begin(True, busy=False, now=69) is False
    assert gate.try_begin(True, busy=False, now=70) is True


@pytest.mark.asyncio
async def test_latest_reported_device_state_is_retained_for_context():
    descriptor = SimpleNamespace(properties=[{"name": "power", "value": False}])
    connection = SimpleNamespace(
        iot_descriptors={"lamp": descriptor},
        iot_states={},
    )

    await handleIotStatus(
        connection, [{"name": "lamp", "state": {"power": True}}]
    )

    assert connection.iot_states == {"lamp": {"power": True}}
