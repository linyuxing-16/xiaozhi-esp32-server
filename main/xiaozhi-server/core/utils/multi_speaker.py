"""多说话人身份格式化（纯函数，无副作用，便于单测）。

本模块只做"字符串怎么拼"，不碰任何连接状态、不读配置外的网络、不做 IO。
所有拼接规则的唯一来源，避免各处各写一套格式导致前后不一致。

三个概念：
- turn_format：一条 user 消息如何标注说话人（json / text / none）；
- roster_mode：system 里 <speakers_info> 花名册列出谁（current / full / none）；
- per_sentence：一段音频里多人交替时，是否逐句标注（由 ASR + 声纹分段决定）。
"""
from __future__ import annotations

import json
from typing import Any, Dict, Iterable, List, Optional, Sequence

UNKNOWN_SPEAKER = "未知说话人"

TURN_FORMAT_JSON = "json"
TURN_FORMAT_TEXT = "text"
TURN_FORMAT_NONE = "none"
TURN_FORMATS = (TURN_FORMAT_JSON, TURN_FORMAT_TEXT, TURN_FORMAT_NONE)

ROSTER_MODE_CURRENT = "current"
ROSTER_MODE_FULL = "full"
ROSTER_MODE_NONE = "none"
ROSTER_MODES = (ROSTER_MODE_CURRENT, ROSTER_MODE_FULL, ROSTER_MODE_NONE)

# 声纹配置缺省值：data/.config.yaml 不写这些字段也能正常工作
DEFAULT_SPEAKER_OPTIONS: Dict[str, Any] = {
    "turn_format": TURN_FORMAT_JSON,
    "include_unknown": True,
    "inject_system_identity": True,
    "roster_mode": ROSTER_MODE_CURRENT,
    "roster_max_speakers": 20,
    "per_sentence": False,
    "max_sentences": 6,
}


def _as_bool(value: Any, default: bool) -> bool:
    """把配置里的 true/false、"0"/"1"、"yes"/"no" 统一成布尔值。"""
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in ("true", "1", "yes", "y", "on"):
        return True
    if text in ("false", "0", "no", "n", "off", ""):
        return False
    return default


def _as_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def get_speaker_options(voiceprint_config: Optional[dict]) -> Dict[str, Any]:
    """从 voiceprint 配置里取说话人选项，缺项一律用默认值。"""
    config = voiceprint_config if isinstance(voiceprint_config, dict) else {}
    options = dict(DEFAULT_SPEAKER_OPTIONS)

    turn_format = str(config.get("turn_format") or "").strip().lower()
    if turn_format in TURN_FORMATS:
        options["turn_format"] = turn_format

    roster_mode = str(config.get("roster_mode") or "").strip().lower()
    if roster_mode in ROSTER_MODES:
        options["roster_mode"] = roster_mode

    options["include_unknown"] = _as_bool(
        config.get("include_unknown"), DEFAULT_SPEAKER_OPTIONS["include_unknown"]
    )
    options["inject_system_identity"] = _as_bool(
        config.get("inject_system_identity"),
        DEFAULT_SPEAKER_OPTIONS["inject_system_identity"],
    )
    options["per_sentence"] = _as_bool(
        config.get("per_sentence"), DEFAULT_SPEAKER_OPTIONS["per_sentence"]
    )
    options["roster_max_speakers"] = max(
        0, _as_int(config.get("roster_max_speakers"), 20)
    )
    options["max_sentences"] = max(1, _as_int(config.get("max_sentences"), 6))
    return options


def normalize_speaker(value: Any, include_unknown: bool = True) -> Optional[str]:
    """把声纹结果归一成可用的说话人名；不可用时返回 None。

    - None / 空串 -> None（声纹未启用、超时、异常）
    - "未知说话人" -> include_unknown 为真时保留，否则 None
    """
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if text == UNKNOWN_SPEAKER and not include_unknown:
        return None
    return text


def parse_speakers_config(speakers: Optional[Iterable[Any]]) -> List[Dict[str, str]]:
    """解析 speakers 配置：每项形如 "speaker_id,名称,描述"。"""
    parsed: List[Dict[str, str]] = []
    for item in speakers or []:
        try:
            parts = str(item).split(",", 2)
        except Exception:  # noqa: BLE001 - 配置脏数据不影响主链路
            continue
        if len(parts) < 2:
            continue
        speaker_id = parts[0].strip()
        name = parts[1].strip()
        description = parts[2].strip() if len(parts) >= 3 else ""
        if not name:
            continue
        parsed.append(
            {"id": speaker_id, "name": name, "description": description}
        )
    return parsed


def format_turn_content(
    speaker: Optional[str], text: Optional[str], turn_format: str = TURN_FORMAT_JSON
) -> str:
    """把一条 user 消息渲染成"带说话人"的字符串。

    - json  -> '{"speaker":"张三","content":"..."}'
    - text  -> '张三：...'
    - none  -> 原样返回正文
    没有说话人时三种模式都退化为原样正文（保证声纹关闭时行为不变）。
    """
    body = text or ""
    if not speaker:
        return body
    mode = str(turn_format or "").strip().lower()
    if mode == TURN_FORMAT_NONE:
        return body
    if mode == TURN_FORMAT_TEXT:
        return f"{speaker}：{body}"
    # 默认（含非法值）走 json
    return json.dumps({"speaker": speaker, "content": body}, ensure_ascii=False)


def _sentence_parts(sentence: Any) -> tuple:
    """兼容 dict 与对象两种句子结构，取出 (正文, 说话人)。"""
    if isinstance(sentence, dict):
        text = sentence.get("text") or sentence.get("content") or ""
        speaker = sentence.get("voiceprint_id") or sentence.get("speaker")
    else:
        text = getattr(sentence, "text", "") or ""
        speaker = getattr(sentence, "voiceprint_id", None)
    return str(text), (str(speaker).strip() if speaker else None)


def format_turn_sentences(
    sentences: Optional[Sequence[Any]],
    default_speaker: Optional[str] = None,
    turn_format: str = TURN_FORMAT_JSON,
) -> str:
    """把一段音频里的多句识别结果渲染成一条 user 消息。

    连续同一个人的句子会合并成一行，多人交替时每换一个人换一行：
        {"speaker":"张三","content":"我下周出差。"}
        {"speaker":"李四","content":"他出差我能放假吗？"}

    只有一个人说话、或没有句级信息时，退化为 format_turn_content（单行）。
    """
    items = list(sentences or [])
    if not items:
        return format_turn_content(default_speaker, "", turn_format)

    # 合并成"连续同一人"的片段
    runs: List[tuple] = []  # [(speaker, [text, ...]), ...]
    for sentence in items:
        text, speaker = _sentence_parts(sentence)
        speaker = normalize_speaker(speaker, include_unknown=True) or default_speaker
        if not text:
            continue
        if runs and runs[-1][0] == speaker:
            runs[-1][1].append(text)
        else:
            runs.append((speaker, [text]))

    if not runs:
        return format_turn_content(default_speaker, "", turn_format)

    if len(runs) == 1:
        speaker, texts = runs[0]
        return format_turn_content(speaker, "".join(texts), turn_format)

    if str(turn_format or "").strip().lower() != TURN_FORMAT_JSON:
        # 非 json 模式下退化为"整段归给默认说话人"，避免拼出奇怪的半结构化文本
        joined = "".join("".join(texts) for _, texts in runs)
        return format_turn_content(default_speaker or runs[0][0], joined, turn_format)

    return "\n".join(
        format_turn_content(speaker, "".join(texts), TURN_FORMAT_JSON)
        for speaker, texts in runs
    )


def build_speakers_info(
    current_speaker: Optional[str],
    speakers_config: Optional[Iterable[Any]] = None,
    roster_mode: str = ROSTER_MODE_CURRENT,
    roster_max_speakers: int = 20,
    auto_id_prefix: str = "",
) -> str:
    """生成追加到 system 尾部的 <speakers_info>；无说话人时返回空串。

    roster_mode:
      current -> 只列当前说话人一行（默认，最省 token）
      full    -> 列全量花名册（旧行为，受 roster_max_speakers 截断）
      none    -> 只写"当前说话人：X"，不带任何描述

    auto_id_prefix:
      未注册说话人自动编号的前缀（voiceprint.unknown_id_prefix，默认 "unk_"）。
      当前说话人命中该前缀时，额外标注"这是未登记的陌生人"，避免大模型把
      "unk_a1b2c3d4" 当成某个人的名字，也避免它去花名册里找不到而胡编。
      传空串（默认）时行为与历史完全一致。
    """
    speaker = normalize_speaker(current_speaker, include_unknown=True)
    if not speaker:
        return ""

    mode = str(roster_mode or "").strip().lower()
    if mode not in ROSTER_MODES:
        mode = ROSTER_MODE_CURRENT

    roster = parse_speakers_config(speakers_config)
    lines = ["<speakers_info>", f"当前说话人：{speaker}"]

    prefix = str(auto_id_prefix or "").strip()
    is_auto_id = bool(prefix) and speaker.startswith(prefix)
    if is_auto_id:
        lines.append(
            f"- 该说话人尚未登记姓名，{prefix}**** 只是系统分配的临时编号；"
            f"不要把它当作真实姓名，也不要臆测其身份"
        )

    if mode == ROSTER_MODE_FULL:
        limit = max(0, _as_int(roster_max_speakers, 20))
        for entry in roster[:limit] if limit else []:
            lines.append(f"- {entry['name']}：{entry['description']}")
    elif mode == ROSTER_MODE_CURRENT:
        for entry in roster:
            if entry["name"] == speaker:
                lines.append(f"- {entry['name']}：{entry['description']}")
                break

    lines.append("</speakers_info>")
    return "\n".join(lines)


def format_memory_content(
    role: Optional[str], speaker: Optional[str], content: Optional[str]
) -> str:
    """记忆落库用的内容：user 带上说话人，其它角色原样。

    mem0 / powermem 这类"结构化 messages"接口用的是 content 字段，
    不能把 "User(张三):" 塞进 content（否则 role 与正文重复），
    所以单独给一个只改 content 的版本。
    """
    body = content or ""
    if str(role or "").strip() == "user" and speaker:
        return f"[{speaker}] {body}"
    return body


def format_memory_line(
    role: Optional[str], speaker: Optional[str], content: Optional[str]
) -> str:
    """记忆总结用的一行文本；只有 user 角色带说话人。"""
    body = content or ""
    role_text = str(role or "").strip()
    if role_text == "user":
        name = normalize_speaker(speaker, include_unknown=True)
        return f"User({name}): {body}" if name else f"User: {body}"
    if role_text == "assistant":
        return f"Assistant: {body}"
    if role_text == "tool":
        return f"Tool: {body}"
    return f"{role_text}: {body}"


def extract_speaker_and_content(text: Any) -> tuple:
    """从 ASR 文本里拆出 (说话人, 正文)。

    兼容三种输入：
    1. '{"speaker":"张三","content":"..."}' -> ("张三", "...")
    2. '{"content":"...","language":"zh"}' -> (None, "...")
    3. 纯文本                              -> (None, 原文)
    """
    raw = text if isinstance(text, str) else ("" if text is None else str(text))
    stripped = raw.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        try:
            data = json.loads(stripped)
        except (json.JSONDecodeError, TypeError, ValueError):
            return None, raw
        if isinstance(data, dict) and "content" in data:
            speaker = data.get("speaker")
            return (
                str(speaker).strip() if speaker else None,
                str(data.get("content") or ""),
            )
    return None, raw
