import uuid
import re
from typing import List, Dict
from datetime import datetime


class Message:
    def __init__(
            self,
            role: str,
            content: str = None,
            uniq_id: str = None,
            tool_calls=None,
            tool_call_id=None,
            is_temporary=False,
            attachments: list = None,
            speaker: str = None,
    ):
        self.uniq_id = uniq_id if uniq_id is not None else str(uuid.uuid4())
        self.role = role
        self.content = content
        self.tool_calls = tool_calls
        self.tool_call_id = tool_call_id
        self.is_temporary = is_temporary  # 标记临时消息（如工具调用提醒）
        # 多模态附件（用户说话段 + 小智输出段）：形如
        # {"type": "video", "kind": "user"|"tts", "path": "...", "analysis": {...}}
        self.attachments = attachments or []
        # 本句说话人（声纹识别结果）。只在发送给大模型时渲染成
        # {"speaker": ..., "content": ...}，历史里仍保留纯文本正文。
        self.speaker = speaker


class Dialogue:
    def __init__(self):
        self.dialogue: List[Message] = []
        # 获取当前时间
        self.current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        # user 消息里标注说话人的格式：json / text / none（见 multi_speaker 模块）
        self.turn_format = "json"
        # 多模态投喂形态：video_url（旧行为）/ storyboard（宫格图 + 时间码清单）/ off。
        # 由 ConnectionHandler 在拿到 LLM 实例后按 video.multimodal.mode 解析并写回这里。
        self.multimodal_mode = "video_url"

    def put(self, message: Message):
        self.dialogue.append(message)

    def getMessages(self, m, dialogue):
        if m.tool_calls is not None:
            dialogue.append({"role": m.role, "tool_calls": m.tool_calls})
        elif m.role == "tool":
            dialogue.append(
                {
                    "role": m.role,
                    "tool_call_id": (
                        str(uuid.uuid4()) if m.tool_call_id is None else m.tool_call_id
                    ),
                    "content": m.content,
                }
            )
        elif getattr(m, "attachments", None):
            # 有视频附件时输出 OpenAI 兼容的 content 数组。
            # mode 由连接层按"供应商是否有视频能力"解析后挂在 Dialogue 上；
            # 没挂时退回 video_url（与改动前逐字节相同）。
            from core.utils.video.multimodal import build_content_blocks

            dialogue.append(
                {
                    "role": m.role,
                    "content": build_content_blocks(
                        self._render_content(m), m.attachments, getattr(self, "multimodal_mode", "video_url")
                    ),
                }
            )
        else:
            dialogue.append({"role": m.role, "content": self._render_content(m)})

    def _render_content(self, m):
        """user 消息带说话人时渲染成 {"speaker": ..., "content": ...}。

        渲染发生在"发给大模型"这一刻，不在落库时：历史里始终是纯文本，
        改动 turn_format / 模板都不会污染已积累的对话。
        """
        content = m.content
        speaker = getattr(m, "speaker", None)
        if not speaker or m.role != "user":
            return content
        from core.utils.multi_speaker import format_turn_content

        return format_turn_content(speaker, content or "", self.turn_format)

    def get_llm_dialogue(self) -> List[Dict[str, str]]:
        # 直接调用get_llm_dialogue_with_memory，传入None作为memory_str
        # 这样确保说话人功能在所有调用路径下都生效
        return self.get_llm_dialogue_with_memory(None, None)

    def update_system_message(self, new_content: str):
        """更新或添加系统消息"""
        # 查找第一个系统消息
        system_msg = next((msg for msg in self.dialogue if msg.role == "system"), None)
        if system_msg:
            system_msg.content = new_content
        else:
            self.put(Message(role="system", content=new_content))

    def _ensure_tool_calls_complete(self, messages: List[Message]) -> List[Message]:
        """
        确保所有 tool_calls 都有对应的 tool 响应
        修复被打断导致的悬空 tool_calls，防止大模型 API 报 400 错误
        """
        pending_tool_calls = set()
        result = []

        for msg in messages:
            result.append(msg)

            if msg.role == "assistant" and msg.tool_calls:
                for tc in msg.tool_calls:
                    tc_id = tc.get("id") if isinstance(tc, dict) else getattr(tc, "id", None)
                    if tc_id:
                        pending_tool_calls.add(tc_id)

            elif msg.role == "tool" and msg.tool_call_id:
                pending_tool_calls.discard(msg.tool_call_id)

        for missing_id in pending_tool_calls:
            dummy_tool_msg = Message(
                role="tool",
                content='{"status": "interrupted", "message": "动作已取消/被打断"}',
                tool_call_id=missing_id
            )
            result.append(dummy_tool_msg)

        return result

    def get_llm_dialogue_with_memory(
            self, memory_str: str = None, voiceprint_config: dict = None,
            current_speaker: str = None,
    ) -> List[Dict[str, str]]:
        # 构建对话
        dialogue = []

        # 添加系统提示和记忆
        system_message = next(
            (msg for msg in self.dialogue if msg.role == "system"), None
        )

        if system_message:
            full_prompt = system_message.content

            # 替换时间占位符
            full_prompt = full_prompt.replace(
                "{{current_time}}", datetime.now().strftime("%H:%M")
            )

            # 填充记忆
            if memory_str is not None:
                full_prompt = re.sub(
                    r"<memory>.*?</memory>",
                    f"<memory>\n{memory_str}\n</memory>",
                    full_prompt,
                    flags=re.DOTALL,
                )

            # 追加说话人信息：每轮都注入（而不是只在首轮），否则下一轮请求里
            # 既没有 speakers_info、user 消息又没名字，模型完全不知道谁在说话。
            # 仍然只追加在 system 尾部，system 前缀不变，不影响前缀缓存。
            try:
                from core.utils.multi_speaker import build_speakers_info

                voiceprint_cfg = (
                    voiceprint_config if isinstance(voiceprint_config, dict) else {}
                )
                options = {
                    "roster_mode": voiceprint_cfg.get("roster_mode") or "current",
                    "roster_max_speakers": voiceprint_cfg.get(
                        "roster_max_speakers", 20
                    ),
                }
                inject = voiceprint_cfg.get("inject_system_identity", True)
                if inject in (True, "true", "True", 1, "1"):
                    # 未注册说话人自动编号（unknown_mode=cluster）时，当前说话人
                    # 会是个 "unk_xxxxxxxx" 的临时编号；带上前缀让提示词能标明
                    # "这是没登记姓名的人"，避免模型把它当成人名。
                    auto_prefix = ""
                    if (
                        str(voiceprint_cfg.get("unknown_mode") or "").strip().lower()
                        == "cluster"
                    ):
                        auto_prefix = (
                            voiceprint_cfg.get("unknown_id_prefix") or "unk_"
                        )
                    speakers_info = build_speakers_info(
                        current_speaker,
                        voiceprint_cfg.get("speakers", []),
                        roster_mode=options["roster_mode"],
                        roster_max_speakers=options["roster_max_speakers"],
                        auto_id_prefix=auto_prefix,
                    )
                    if speakers_info:
                        full_prompt += "\n" + speakers_info
            except Exception:
                pass

            dialogue.append({"role": "system", "content": full_prompt})

        # 第二段：few-shot 示例（会话内不变）
        non_system_messages = [m for m in self.dialogue if m.role != "system"]
        fewshot_messages = [m for m in non_system_messages if m.is_temporary]
        complete_fewshot = self._ensure_tool_calls_complete(fewshot_messages)
        for m in complete_fewshot:
            self.getMessages(m, dialogue)

        # 第三段：实际对话历史（不含 few-shot）
        actual_messages = [m for m in non_system_messages if not m.is_temporary]
        complete_actual = self._ensure_tool_calls_complete(actual_messages)
        for m in complete_actual:
            self.getMessages(m, dialogue)

        return dialogue
