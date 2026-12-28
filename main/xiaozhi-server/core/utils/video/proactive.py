"""Structured decisions and cooldown gating for proactive presence replies."""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class ProactiveDecision:
    should_speak: bool
    response: str
    cooldown_seconds: int


def parse_proactive_decision(
    content: str, min_cooldown_seconds: int, max_cooldown_seconds: int
) -> ProactiveDecision:
    """Validate the model's JSON decision and clamp its requested cooldown."""
    try:
        payload = json.loads(content)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError("主动回应判断必须返回 JSON") from exc

    if not isinstance(payload, dict):
        raise ValueError("主动回应判断结果必须是 JSON 对象")
    should_speak = payload.get("should_speak")
    response = payload.get("response")
    cooldown = payload.get("cooldown_seconds")
    if not isinstance(should_speak, bool):
        raise ValueError("主动回应判断缺少布尔字段 should_speak")
    if not isinstance(response, str):
        raise ValueError("主动回应判断缺少字符串字段 response")
    if isinstance(cooldown, bool) or not isinstance(cooldown, (int, float)):
        raise ValueError("主动回应判断缺少数值字段 cooldown_seconds")
    if not math.isfinite(float(cooldown)):
        raise ValueError("主动回应冷却时间必须是有限数值")
    if min_cooldown_seconds < 2 or max_cooldown_seconds > 600:
        raise ValueError("主动回应冷却范围必须限制在 2 到 600 秒内")
    if min_cooldown_seconds > max_cooldown_seconds:
        raise ValueError("主动回应冷却最小值不能大于最大值")

    if should_speak and not response.strip():
        raise ValueError("模型要求主动回答但 response 为空")

    clamped_cooldown = max(
        min_cooldown_seconds,
        min(max_cooldown_seconds, int(round(float(cooldown)))),
    )
    return ProactiveDecision(
        should_speak=should_speak,
        response=response.strip(),
        cooldown_seconds=clamped_cooldown,
    )


class ProactivePresenceGate:
    """Serializes proactive decisions and enforces model/error cooldowns."""

    def __init__(self, error_retry_seconds: int = 60):
        if error_retry_seconds < 2:
            raise ValueError("error_retry_seconds must be at least 2")
        self.error_retry_seconds = int(error_retry_seconds)
        self._next_decision_at = 0.0
        self._in_flight = False

    def try_begin(
        self,
        person_present: Optional[bool],
        busy: bool,
        now: Optional[float] = None,
    ) -> bool:
        current_time = time.monotonic() if now is None else float(now)
        if self._in_flight:
            return False
        if person_present is not True:
            self._next_decision_at = 0.0
            return False
        if busy or current_time < self._next_decision_at:
            return False
        self._in_flight = True
        return True

    def complete(self, cooldown_seconds: int, now: Optional[float] = None) -> None:
        if not self._in_flight:
            raise RuntimeError("no proactive decision is in flight")
        current_time = time.monotonic() if now is None else float(now)
        self._next_decision_at = current_time + max(2, min(600, int(cooldown_seconds)))
        self._in_flight = False

    def fail(self, now: Optional[float] = None) -> None:
        if not self._in_flight:
            raise RuntimeError("no proactive decision is in flight")
        current_time = time.monotonic() if now is None else float(now)
        self._next_decision_at = current_time + self.error_retry_seconds
        self._in_flight = False
