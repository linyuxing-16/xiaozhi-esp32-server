"""说话语言切换（只切 TTS 音色）

用户说「换普通话」「用闽南语说」时由大模型调用本工具，把**当前连接**的
TTS 音色在「普通话」与「闽南语」两个音色之间切换。

设计边界：
- 只改 TTS 供应商实例上的音色（self.voice），**不动**系统提示词里的
  {{language}} 占位符，也不动供应商的 language 参数；
- 只支持两种语言：普通话 / 闽南语（对应 ../ 项目里本机在用的闽南语音色）；
- 映射表由配置 plugins.change_voice_language.voices 提供，未配置的语言
  一律不切换、只回提示，绝不猜；
- 任何异常都收敛成 Action.NONE，绝不上抛到对话主链路。
"""

from typing import TYPE_CHECKING

from plugins_func.register import register_function, ToolType, ActionResponse, Action
from config.logger import setup_logging

if TYPE_CHECKING:
    from core.connection import ConnectionHandler

TAG = __name__
logger = setup_logging()

# 工具名（同时是 plugins 配置里的键名）
FUNCTION_NAME = "change_voice_language"

# 规范化后的语言名（也是回给用户的说法）
LANGUAGE_MANDARIN = "普通话"
LANGUAGE_MINNAN = "闽南语"
SUPPORTED_LANGUAGES = (LANGUAGE_MANDARIN, LANGUAGE_MINNAN)

# 语言别名表：用户的各种说法 / ISO 代码 -> 规范名
LANGUAGE_ALIASES = {
    # 普通话
    "普通话": LANGUAGE_MANDARIN,
    "国语": LANGUAGE_MANDARIN,
    "中文": LANGUAGE_MANDARIN,
    "汉语": LANGUAGE_MANDARIN,
    "mandarin": LANGUAGE_MANDARIN,
    "chinese": LANGUAGE_MANDARIN,
    "zh": LANGUAGE_MANDARIN,
    "zh-cn": LANGUAGE_MANDARIN,
    "zh_cn": LANGUAGE_MANDARIN,
    "cmn": LANGUAGE_MANDARIN,
    # 闽南语
    "闽南语": LANGUAGE_MINNAN,
    "闽南话": LANGUAGE_MINNAN,
    "台语": LANGUAGE_MINNAN,
    "台湾话": LANGUAGE_MINNAN,
    "minnan": LANGUAGE_MINNAN,
    "hokkien": LANGUAGE_MINNAN,
    "nan": LANGUAGE_MINNAN,
    "nan-hbl": LANGUAGE_MINNAN,
}

change_voice_language_function_desc = {
    "type": "function",
    "function": {
        "name": FUNCTION_NAME,
        "description": (
            "当用户要求换声音、换说话语言或换方言时调用。"
            "只支持两种语言：普通话、闽南语。"
            "用户说「换普通话」「说中文」时用 普通话；"
            "用户说「换闽南语」「闽南话」「台语」时用 闽南语。"
            "其它语种（英语、日语等）不要调用本工具。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "language": {
                    "type": "string",
                    "enum": list(SUPPORTED_LANGUAGES),
                    "description": "目标说话语言：普通话 或 闽南语",
                },
                "restore": {
                    "type": "boolean",
                    "description": "为 true 时恢复成刚连接时的原始音色，此时可以不传 language",
                },
            },
            # 不强制 required：换语言用 language，恢复默认用 restore，二者取一
            "required": [],
        },
    },
}


def normalize_language(value) -> str | None:
    """把用户/模型给的语言名归一成「普通话」或「闽南语」；不认识返回 None。"""
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if text in SUPPORTED_LANGUAGES:
        return text
    return LANGUAGE_ALIASES.get(text.lower())


def _normalize_key(key) -> str:
    """配置里的键也做同样的归一，这样写了「台语: xxx」也能命中「闽南语」。"""
    return normalize_language(key) or str(key).strip()


def parse_voice_map(raw) -> dict:
    """解析「语言 -> 音色」配置。

    支持三种写法，统一归一成 {规范语言名: {"voice": 音色ID, "model": 可选模型}}：
      1. dict：{"普通话": "longxiaochun_v3", "闽南语": {"voice": "longanmin_v3"}}
      2. 字符串： "普通话=longxiaochun_v3;闽南语=longanmin_v3"
      3. 空/其它：返回空 dict（不抛异常）

    脏数据（键为空、值为空、缺少分隔符）逐条跳过，不影响其它条目。
    """
    result: dict = {}

    def _put(key, value):
        lang = _normalize_key(key)
        if not lang:
            return
        if isinstance(value, dict):
            voice = value.get("voice")
            model = value.get("model")
        else:
            voice = value
            model = None
        voice = "" if voice is None else str(voice).strip()
        if not voice:
            # 值留空视为"该语言还没配置音色"，不写入映射，调用时会给出提示
            return
        entry = {"voice": voice}
        if model:
            entry["model"] = str(model).strip()
        result[lang] = entry

    if isinstance(raw, dict):
        for key, value in raw.items():
            _put(key, value)
        return result

    if isinstance(raw, str):
        from core.utils.util import parse_string_to_list

        for item in parse_string_to_list(raw):
            for sep in ("=", ":"):
                if sep in item:
                    key, _, value = item.partition(sep)
                    _put(key, value)
                    break
        return result

    return result


def resolve_voice(voice_map: dict, language) -> tuple:
    """按语言找音色配置，返回 (entry, 失败原因)。

    entry 命中时形如 {"voice": "...", "model": "..."}；
    未命中时 entry 为 None，原因用于回给用户的提示。
    """
    lang = normalize_language(language)
    if lang is None:
        return None, "unsupported"
    entry = (voice_map or {}).get(lang)
    if not entry:
        return None, "unconfigured"
    return entry, None


def list_configured_languages(voice_map: dict) -> list:
    """配置里真正可用的语言，用于提示语。"""
    return [lang for lang in SUPPORTED_LANGUAGES if (voice_map or {}).get(lang)]


def _respond(text: str) -> ActionResponse:
    return ActionResponse(action=Action.RESPONSE, result=text, response=text)


def _switch_voice(tts, entry: dict) -> bool:
    """把音色（必要时连模型）写到 TTS 实例上，返回是否成功。"""
    # 音色与模型强绑定：v2 音色配在 v3 模型上会被供应商拒绝，所以允许配置一并覆盖 model
    model = entry.get("model")
    if model and getattr(tts, "model", None) != model:
        old_model = getattr(tts, "model", None)
        tts.model = model
        logger.bind(tag=TAG).info(f"TTS 模型随音色切换：{old_model} -> {model}")
    return bool(tts.set_voice(entry.get("voice")))


def _already_same_voice(tts, entry: dict) -> bool:
    """目标音色（与模型）已经和当前一致，无需切换、更不必重开会话。"""
    model = entry.get("model")
    if model and getattr(tts, "model", None) != model:
        return False
    current = None
    getter = getattr(tts, "get_voice", None)
    if callable(getter):
        try:
            current = getter()
        except Exception:  # noqa: BLE001 - 读不到就当作不同，走正常切换
            current = None
    else:
        current = getattr(tts, "voice", None)
    return current is not None and str(current).strip() == str(entry.get("voice")).strip()


def _notify_tts_to_restart(tts) -> None:
    """双流式供应商需要重开会话才能换音色；单流式供应商走基类空实现。"""
    restart = getattr(tts, "restart_stream_for_voice_switch", None)
    if callable(restart):
        try:
            restart()
        except Exception as e:  # noqa: BLE001 - 重开失败只降级为下一轮生效
            logger.bind(tag=TAG).warning(f"通知 TTS 重开会话失败（不影响音色属性）: {e}")


@register_function(FUNCTION_NAME, change_voice_language_function_desc, ToolType.SYSTEM_CTL)
def change_voice_language(
    conn: "ConnectionHandler", language: str = None, restore: bool = False
):
    """切换说话语言（只切 TTS 音色，支持 普通话 / 闽南语）。"""
    try:
        tts = getattr(conn, "tts", None)
        if tts is None or not hasattr(tts, "set_voice"):
            logger.bind(tag=TAG).warning("TTS 未初始化完成，无法切换音色")
            return _respond("现在还不能换声音，稍后再试。")

        config = (getattr(conn, "config", None) or {}).get("plugins", {}) or {}
        plugin_config = config.get(FUNCTION_NAME) or {}
        voice_map = parse_voice_map(plugin_config.get("voices"))

        # 1) 恢复初始音色
        if restore:
            target = str(plugin_config.get("default_voice") or "").strip()
            if not target:
                target = getattr(conn, "_initial_tts_voice", None)
            if not target:
                logger.bind(tag=TAG).warning("没有可恢复的初始音色")
                return _respond("我不记得原来的声音了，先保持现在这样吧。")
            if _already_same_voice(tts, {"voice": target}):
                conn.tts_voice_language = None
                logger.bind(tag=TAG).info(f"当前就是初始音色 {target}，无需切换")
                return _respond("现在就是原来的声音哦。")
            if not _switch_voice(tts, {"voice": target}):
                return _respond("当前音色不支持在线切换。")
            _notify_tts_to_restart(tts)
            conn.tts_voice_language = None
            logger.bind(tag=TAG).info(f"音色已恢复为初始音色: {target}")
            return _respond("已经换回原来的声音啦。")

        # 2) 换到指定语言
        entry, reason = resolve_voice(voice_map, language)
        if entry is None:
            if reason == "unconfigured":
                lang = normalize_language(language) or str(language or "").strip()
                logger.bind(tag=TAG).warning(
                    f"语言 {lang} 的音色未配置，"
                    f"请填写 plugins.{FUNCTION_NAME}.voices.{lang}"
                )
                return _respond(f"{lang}的音色还没配置，先保持我原来的声音吧。")
            available = "、".join(SUPPORTED_LANGUAGES)
            logger.bind(tag=TAG).info(f"不支持的语言: {language!r}，仅支持{available}")
            return _respond(f"我只会用{available}说话哦。")

        lang = normalize_language(language)
        if _already_same_voice(tts, entry):
            # 已经是目标音色：只更新标记，不重开会话（重开会白白打断当前播放）
            conn.tts_voice_language = lang
            logger.bind(tag=TAG).info(f"当前已是 {lang} 音色 {entry.get('voice')}，无需切换")
            return _respond(f"我现在就是{lang}说话呀。")

        if not _switch_voice(tts, entry):
            logger.bind(tag=TAG).warning(
                f"当前 TTS 不支持在线切换音色: {type(tts).__name__}"
            )
            return _respond("当前音色不支持在线切换。")

        conn.tts_voice_language = lang
        _notify_tts_to_restart(tts)
        logger.bind(tag=TAG).info(
            f"说话语言已切换为 {lang}（音色 {entry.get('voice')}，"
            f"会话 {getattr(conn, 'sentence_id', None)}）"
        )
        return _respond(f"好的，我用{lang}跟你说话啦。")

    except Exception as e:  # noqa: BLE001 - 工具异常不污染对话主链路
        logger.bind(tag=TAG).error(f"切换说话语言失败: {e}")
        return ActionResponse(action=Action.NONE, result="切换声音失败", response="")
