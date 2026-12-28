import time
import asyncio
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from core.connection import ConnectionHandler
from core.utils.util import audio_to_data
from core.handle.abortHandle import handleAbortMessage
from core.handle.intentHandler import handle_user_intent
from core.utils.output_counter import check_device_output_limit
from core.handle.sendAudioHandle import send_stt_message, SentenceType

TAG = __name__


async def handleAudioMessage(conn: "ConnectionHandler", pcm_frame):
    # 当前片段是否有人说话
    have_voice = conn.vad.is_vad(conn, pcm_frame)
    # 视频会话：记录 PCM 与用户说话区间（VAD 起止）
    _track_video_audio(conn, pcm_frame, have_voice)
    # 如果设备刚刚被唤醒，短暂忽略VAD检测
    if hasattr(conn, "just_woken_up") and conn.just_woken_up:
        have_voice = False
        # 设置一个短暂延迟后恢复VAD检测
        if not hasattr(conn, "vad_resume_task") or conn.vad_resume_task.done():
            conn.vad_resume_task = asyncio.create_task(resume_vad_detection(conn))
        return
    # 服务端AEC功能需要实时触发打断
    if conn.client_aec and have_voice:
        if conn.client_is_speaking and conn.client_listen_mode != "manual":
            await handleAbortMessage(conn)
    # 设备长时间空闲检测，用于say goodbye
    await no_voice_close_connect(conn, have_voice)
    # 接收音频
    await conn.asr.receive_audio(conn, pcm_frame, have_voice)


def _track_video_audio(conn: "ConnectionHandler", pcm_frame, have_voice):
    """把音频与 VAD 上升沿喂给视频会话（未开启视频时零开销）。"""
    video_session = getattr(conn, "video_session", None)
    if video_session is None:
        return
    try:
        video_session.push_pcm(pcm_frame)
        if have_voice and not getattr(conn, "_video_voice_active", False):
            conn._video_voice_active = True
            video_session.on_user_speech_start()
    except Exception as e:
        conn.logger.bind(tag=TAG).debug(f"视频会话记录音频失败: {e}")


async def resume_vad_detection(conn: "ConnectionHandler"):
    # 等待2秒后恢复VAD检测
    await asyncio.sleep(2)
    conn.just_woken_up = False


async def startToChat(conn: "ConnectionHandler", text, speaker=None, sentences=None):
    """进入一轮对话。

    speaker: 本轮说话人（声纹识别结果）。传 None 表示未识别/未启用。
    sentences: 可选，一段音频里的逐句识别结果；出现多人时渲染成多行 JSON。

    说话人**每一轮**都会随 user 消息带给大模型，不再"只在首次出现时带一次"
    ——那样从第二轮起历史里就是无归属纯文本，模型只能靠猜。
    """
    from core.utils.multi_speaker import (
        extract_speaker_and_content,
        format_turn_sentences,
        normalize_speaker,
    )

    conn_options = getattr(conn, "speaker_options", None) or {}
    turn_format = conn_options.get("turn_format", "json")
    include_unknown = conn_options.get("include_unknown", True)

    # 兼容旧调用：text 里可能带着 {"speaker": ..., "content": ...}
    parsed_speaker, actual_text = extract_speaker_and_content(text)
    if parsed_speaker and not speaker:
        speaker = parsed_speaker
    speaker_name = normalize_speaker(speaker, include_unknown=include_unknown)
    if speaker_name:
        conn.logger.bind(tag=TAG).info(f"本轮说话人: {speaker_name}")

    # 仅供日志/上报/兼容使用，不再作为大模型的身份来源
    conn.current_speaker = speaker_name

    if conn.need_bind:
        await check_bind_device(conn)
        return

    # 如果当日的输出字数大于限定的字数
    if conn.max_output_size > 0:
        if check_device_output_limit(
            conn.headers.get("device-id"), conn.max_output_size
        ):
            await max_out_size(conn)
            return

    # manual 模式下不打断正在播放的内容
    if conn.client_is_speaking and conn.client_listen_mode != "manual":
        await handleAbortMessage(conn)

    # 逐句识别出"多人"时，正文本身就要逐句带名字，此时不再额外包一层
    # （否则会变成 {"speaker":"张三","content":"{\"speaker\":...}"}）。
    # 只有单人时，才把身份交给 Dialogue 在发送时统一渲染。
    chat_text = actual_text
    speaker_for_turn = speaker_name
    if sentences:
        rendered = format_turn_sentences(sentences, speaker_name, turn_format)
        speakers_in_turn = {
            normalize_speaker(
                (s.get("voiceprint_id") if isinstance(s, dict) else getattr(s, "voiceprint_id", None))
                or speaker_name,
                include_unknown=True,
            )
            for s in sentences
        }
        if rendered and len(speakers_in_turn) > 1:
            chat_text = rendered
            speaker_for_turn = None

    # 首先进行意图分析，使用实际文本内容
    intent_handled = await handle_user_intent(conn, actual_text, speaker=speaker_name)

    if intent_handled:
        # 如果意图已被处理，不再进行聊天
        return

    # 意图未被处理，继续常规聊天流程，使用实际文本内容
    await send_stt_message(conn, actual_text)

    # 准备开始新会话
    conn.client_abort = False

    submit_user_chat = getattr(conn, "submit_user_chat", None)
    if callable(submit_user_chat):
        submit_user_chat(chat_text, speaker_for_turn)
    else:
        conn.executor.submit(conn.chat, chat_text, 0, speaker_for_turn)


async def no_voice_close_connect(conn: "ConnectionHandler", have_voice):
    if have_voice:
        conn.last_activity_time = time.time() * 1000
        return
    # 只有在已经初始化过时间戳的情况下才进行超时检查
    if conn.last_activity_time > 0.0:
        no_voice_time = time.time() * 1000 - conn.last_activity_time
        close_connection_no_voice_time = int(
            conn.config.get("close_connection_no_voice_time", 120)
        )
        if (
            not conn.close_after_chat
            and no_voice_time > 1000 * close_connection_no_voice_time
        ):
            conn.close_after_chat = True
            conn.client_abort = False
            end_prompt = conn.config.get("end_prompt", {})
            if end_prompt and end_prompt.get("enable", True) is False:
                conn.logger.bind(tag=TAG).info("结束对话，无需发送结束提示语")
                await conn.close()
                return
            prompt = end_prompt.get("prompt")
            if not prompt:
                prompt = "请你以```时间过得真快```未来头，用富有感情、依依不舍的话来结束这场对话吧。！"
            await startToChat(conn, prompt)


async def max_out_size(conn: "ConnectionHandler"):
    # 播放超出最大输出字数的提示
    conn.client_abort = False
    text = "不好意思，我现在有点事情要忙，明天这个时候我们再聊，约好了哦！明天不见不散，拜拜！"
    await send_stt_message(conn, text)
    file_path = "config/assets/max_output_size.wav"
    opus_packets = await audio_to_data(file_path)
    conn.tts.tts_audio_queue.put((SentenceType.LAST, opus_packets, text))
    conn.close_after_chat = True


async def check_bind_device(conn: "ConnectionHandler"):
    if conn.bind_code:
        # 确保bind_code是6位数字
        if len(conn.bind_code) != 6:
            conn.logger.bind(tag=TAG).error(f"无效的绑定码格式: {conn.bind_code}")
            text = "绑定码格式错误，请检查配置。"
            await send_stt_message(conn, text)
            return

        text = f"请登录控制面板，输入{conn.bind_code}，绑定设备。"
        await send_stt_message(conn, text)

        # 播放提示音
        music_path = "config/assets/bind_code.wav"
        opus_packets = await audio_to_data(music_path)
        conn.tts.tts_audio_queue.put((SentenceType.FIRST, opus_packets, text))

        # 逐个播放数字
        for i in range(6):  # 确保只播放6位数字
            try:
                digit = conn.bind_code[i]
                num_path = f"config/assets/bind_code/{digit}.wav"
                num_packets = await audio_to_data(num_path)
                conn.tts.tts_audio_queue.put((SentenceType.MIDDLE, num_packets, None))
            except Exception as e:
                conn.logger.bind(tag=TAG).error(f"播放数字音频失败: {e}")
                continue
        conn.tts.tts_audio_queue.put((SentenceType.LAST, [], None))
    else:
        # 播放未绑定提示
        conn.client_abort = False
        text = f"没有找到该设备的版本信息，请正确配置 OTA地址，然后重新编译固件。"
        await send_stt_message(conn, text)
        music_path = "config/assets/bind_not_found.wav"
        opus_packets = await audio_to_data(music_path)
        conn.tts.tts_audio_queue.put((SentenceType.LAST, opus_packets, text))
