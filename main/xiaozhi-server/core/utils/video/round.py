"""把"一轮视频"组装进对话历史（保证两段视频的消息顺序）。

抽成独立纯函数，便于在不依赖 `ConnectionHandler`（其导入链依赖 mcp/opuslib）
的环境下测试"小智输出段索引 < 用户说话段索引"这条硬要求。
"""
from __future__ import annotations

from typing import Optional

from config.logger import setup_logging
from core.utils.dialogue import Dialogue, Message
from core.utils.video.session import RoundArtifacts, VideoSession

TAG = __name__
logger = setup_logging()

TTS_MESSAGE_TEXT = "[小智（设备）输出音频时段的摄像头录像，无声]"


def put_round_messages(
    dialogue: Dialogue,
    query: str,
    artifacts: Optional[RoundArtifacts],
    speaker: Optional[str] = None,
) -> None:
    """写入本轮消息。

    小智输出段（设备输出音频时段）的消息在消息列表中的索引必须小于用户说话段。
    因此先 put 小智输出段，再 put 用户说话段。两条都是 user 角色，代表模型要看的画面上下文。
    没有视频（也没有短视频兜底图片）时退化为单条普通 user 消息。

    speaker 只挂在用户说话段上（小智输出段画面里没有人说话，不代表任何身份）。
    """
    if artifacts is None or not artifacts.has_video:
        dialogue.put(Message(role="user", content=query, speaker=speaker))
        return

    # 三种媒体形态（分镜图 / 短视频抽帧图片 / 原样视频）在这里一视同仁：
    # 都由 media_attachments() 转成附件，再由 build_content_blocks 按 mode 决定发哪个。
    # 只判断"有没有"时**必须把分镜也算进去**，否则 storyboard 模式下会退化成纯文本消息
    # （has_video 为 True 却一条附件都没传，图就白生成了）。
    # 小智输出段必须先写入，其索引才能严格小于用户说话段。
    has_tts_media = bool(
        artifacts.tts_video or artifacts.tts_images or artifacts.tts_storyboard
    )
    has_user_media = bool(
        artifacts.user_video or artifacts.user_images or artifacts.user_storyboard
    )
    if has_tts_media:
        dialogue.put(
            Message(
                role="user",
                content=TTS_MESSAGE_TEXT,
                attachments=artifacts.media_attachments(
                    "tts",
                    artifacts.tts_video,
                    artifacts.tts_images,
                    artifacts.tts_analysis,
                    artifacts.tts_storyboard,
                ),
            )
        )
    if has_user_media:
        dialogue.put(
            Message(
                role="user",
                content=query,
                speaker=speaker,
                attachments=artifacts.media_attachments(
                    "user",
                    artifacts.user_video,
                    artifacts.user_images,
                    artifacts.user_analysis,
                    artifacts.user_storyboard,
                ),
            )
        )
    else:
        dialogue.put(Message(role="user", content=query, speaker=speaker))


def build_video_round(video_session: Optional[VideoSession], asr_result) -> Optional[RoundArtifacts]:
    """渲染 + 分析本轮视频；任何异常都只降级，不影响对话主链路。"""
    if video_session is None:
        return None
    try:
        return video_session.build_round(asr_result)
    except Exception as exc:  # noqa: BLE001
        logger.bind(tag=TAG).error(f"[video] 生成本轮视频失败（不影响对话）: {exc}")
        return None
