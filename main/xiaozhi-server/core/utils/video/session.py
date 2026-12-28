"""单连接视频会话编排（接线层）。

把"设备推来的 JPEG 帧 + 服务端解出的 PCM"切成两段：
- 用户说话段：VAD 上升沿 -> 下降沿；
- 小智输出音频段：TTS 起 -> TTS 止（这一时段不录音，产物为静音视频）；
两段都过视觉分析，并在下一轮对话前组装成消息附件。

设计要点：
- 全流程同步执行，由 `ConnectionHandler.chat` 的线程池线程调用，不阻塞事件循环；
- 帧缓冲有界，满了丢最旧（背压策略，永不积压）；
- 任何一步失败都只降级（记日志），不影响音频对话主链路。
"""
from __future__ import annotations

import json
import math
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from config.logger import setup_logging
from core.utils.asr_result import AsrResult, Sentence
from core.utils.video.capabilities import detect_capabilities
from core.utils.video.frames import (
    FrameBuffer,
    VideoFrame,
    build_video_frame,
    is_video_frame,
    now_ms,
    parse_video_frame,
)
from core.utils.video.pipeline import (
    PipelineConfig,
    VideoPipeline,
    get_video_pipeline,
)
from core.utils.video.realtime import RealtimeVideoWorker
from core.utils.video.recorder import PcmFrame, RecordingRequest, VideoRecorder
from core.utils.video.speaker import SpeechSegment
from core.utils.video.store import VideoStore, get_video_store

TAG = __name__
logger = setup_logging()

DEFAULT_OUTPUT_DIR = "data/video"


@dataclass
class RoundArtifacts:
    """一轮对话产出的视频与结构化结果。"""

    round_index: int
    user_video: Optional[str] = None
    user_analysis: Optional[dict] = None
    tts_video: Optional[str] = None
    tts_analysis: Optional[dict] = None
    # 短视频兜底：片段时长 < video.image_fallback_max_ms 时不发 mp4（上游网关会
    # 以 code 11133 拒绝），改为每 0.1s 抽一帧，以图片内容块发送。
    user_images: List[str] = field(default_factory=list)
    tts_images: List[str] = field(default_factory=list)
    # 分镜路径（video.multimodal.mode != "video_url"）：每段压成 1-2 张宫格图 + 一份时间码清单，
    # 交给普通视觉模型（只能读 image_url 内容块的那种）。见 core/utils/video/storyboard/。
    user_storyboard: Optional[dict] = None
    tts_storyboard: Optional[dict] = None
    asr: Optional[dict] = None
    notes: List[str] = field(default_factory=list)

    @property
    def has_video(self) -> bool:
        """是否带有多模态内容（视频 / 图片 / 分镜图）。"""
        return bool(
            self.user_video
            or self.tts_video
            or self.user_images
            or self.tts_images
            or self.user_storyboard
            or self.tts_storyboard
        )

    @staticmethod
    def media_attachments(
        kind: str,
        video: Optional[str],
        images: Sequence[str],
        analysis: Optional[dict],
        storyboard: Optional[dict] = None,
    ) -> List[dict]:
        """一段（用户说话段或小智输出段）的附件。

        优先级：分镜（普通视觉模型）> 图片（短视频兜底）> 视频（原样 video_url）。
        **分镜与视频两者都有时同时返回**：由 build_content_blocks 按 mode 决定发哪个，
        这样同一份 RoundArtifacts 在两种模式下都能用（不需要在渲染阶段就知道模式）。
        """
        result: List[dict] = []
        if storyboard and storyboard.get("images"):
            result.append(
                {
                    "type": "storyboard",
                    "kind": kind,
                    "images": list(storyboard["images"]),
                    "manifest": storyboard.get("manifest") or "",
                    "analysis": analysis,
                }
            )
        if images:
            result.extend(
                {"type": "image", "kind": kind, "path": path, "analysis": analysis}
                for path in images
            )
        if video:
            result.append(
                {"type": "video", "kind": kind, "path": video, "analysis": analysis}
            )
        return result

    def attachments(self) -> List[dict]:
        """组装成 Message.attachments（小智输出段在前、用户说话段在后，与消息列表顺序一致）。"""
        result: List[dict] = []
        result.extend(
            self.media_attachments(
                "tts", self.tts_video, self.tts_images, self.tts_analysis, self.tts_storyboard
            )
        )
        result.extend(
            self.media_attachments(
                "user", self.user_video, self.user_images, self.user_analysis, self.user_storyboard
            )
        )
        return result


class VideoSession:
    """一个 WebSocket 连接对应的视频会话。"""

    def __init__(
        self,
        config: Optional[dict] = None,
        session_id: str = "",
        output_dir: Optional[str] = None,
        store: Optional[VideoStore] = None,
        pipeline: Optional[VideoPipeline] = None,
        recorder: Optional[VideoRecorder] = None,
    ):
        video_config = dict((config or {}).get("video") or {})
        self.config = video_config
        self.enabled = bool(video_config.get("enable", False))
        self.session_id = session_id
        self.output_dir = output_dir or video_config.get("output_dir", DEFAULT_OUTPUT_DIR)
        self.fps = int(video_config.get("fps", 10))
        self.max_frames = int(video_config.get("max_buffer_frames", 600))
        self.analyze = bool(video_config.get("analyze", True))
        proactive_config = dict(video_config.get("proactive") or {})
        self.proactive_enabled = bool(proactive_config.get("enable", False))
        self.proactive_check_interval_seconds = float(
            proactive_config.get("check_interval_seconds", 2)
        )
        self.proactive_min_cooldown_seconds = int(
            proactive_config.get("min_cooldown_seconds", 2)
        )
        self.proactive_max_cooldown_seconds = int(
            proactive_config.get("max_cooldown_seconds", 600)
        )
        self.proactive_error_retry_seconds = int(
            proactive_config.get("error_retry_seconds", 60)
        )
        if (
            not math.isfinite(self.proactive_check_interval_seconds)
            or self.proactive_check_interval_seconds <= 0
        ):
            raise ValueError("video.proactive.check_interval_seconds must be positive")
        if (
            self.proactive_min_cooldown_seconds < 2
            or self.proactive_max_cooldown_seconds > 600
            or self.proactive_min_cooldown_seconds
            > self.proactive_max_cooldown_seconds
        ):
            raise ValueError(
                "video.proactive cooldown bounds must be within 2 to 600 seconds"
            )
        if self.proactive_error_retry_seconds < 2:
            raise ValueError("video.proactive.error_retry_seconds must be at least 2")
        # 单段最长时长（毫秒）：超过后自动切段（事前约束，不做发送时体积拦截）
        self.max_segment_ms = max(1000, int(video_config.get("max_segment_ms", 60000)))
        # 短视频兜底：实测上游网关（minimax-m3）对 <0.6s 的 mp4 会回 400
        # （code 11133，参数被拒），10fps 下 5 帧/0.5s 必失败、6 帧/0.6s 通过。
        # 因此时长低于阈值时不再发 mp4，改为每 interval 毫秒抽一帧发图片。
        self.image_fallback_max_ms = max(
            0, int(video_config.get("image_fallback_max_ms", 500))
        )
        self.image_fallback_interval_ms = max(
            1, int(video_config.get("image_fallback_interval_ms", 100))
        )
        # 分镜（普通视觉模型路径）：mode 由连接层按供应商能力解析后注入；
        # 这里只保存分镜自己的参数。None 表示"本轮还没判定"，此时按 video_url 处理。
        self.multimodal_config = dict(video_config.get("multimodal") or {})
        self.storyboard_mode: Optional[str] = None

        self._frames = FrameBuffer(self.max_frames)
        self._pcm: List[PcmFrame] = []
        self._lock = threading.Lock()

        self._user_span: Optional[Tuple[int, int]] = None
        self._tts_span: Optional[Tuple[int, int]] = None
        self._last_tts_span: Optional[Tuple[int, int]] = None
        self.round_index = 0

        self.store = store or get_video_store(
            int(video_config.get("retention_rounds", 0)),
            int(video_config.get("orphan_ttl_seconds", 3600)),
        )
        self._pipeline = pipeline
        self._recorder = recorder
        self._pipeline_lock = threading.Lock()

        # 实时识别线程（仅 analyze=true 时启用；懒启动，见 _ensure_worker）
        self._worker: Optional[RealtimeVideoWorker] = None
        self._worker_lock = threading.Lock()
        self._worker_failed = False
        self._span_kind: Optional[str] = None

        if self.enabled:
            caps = detect_capabilities()
            logger.bind(tag=TAG).info(
                f"[video] 视频会话已启用 session={session_id} "
                f"能力={json.dumps(caps.as_dict(), ensure_ascii=False)}"
            )
            if not caps.ffmpeg:
                logger.bind(tag=TAG).warning(
                    "[video] 缺少 ffmpeg：视频只能保留结构化分析，无法封装 mp4"
                )
            if self.proactive_enabled:
                if not self.analyze:
                    self.proactive_enabled = False
                    logger.bind(tag=TAG).warning(
                        "[video] 主动回应需要 video.analyze=true，当前功能已停用"
                    )
                elif not caps.can_detect_person or not caps.cv2:
                    self.proactive_enabled = False
                    logger.bind(tag=TAG).warning(
                        "[video] 人物检测能力不可用，主动回应功能已停用"
                    )

    # ------------------------------------------------------------ 采集入口
    def push_frame_bytes(self, message: bytes, timestamp_ms: Optional[int] = None) -> bool:
        """处理一个二进制视频帧消息。返回是否识别为视频帧。

        timestamp_ms 允许调用方注入服务端时间（测试可驱动虚拟时钟）。
        """
        if not self.enabled or not is_video_frame(message):
            return False
        parsed = parse_video_frame(message)
        if parsed is None:
            return True
        device_ts, jpeg = parsed
        frame = VideoFrame(
            data=jpeg,
            timestamp_ms=int(timestamp_ms if timestamp_ms is not None else now_ms()),
            device_ts_ms=int(device_ts),
        )
        self._frames.put(frame)
        # 实时识别：只入队（纯内存操作），实际"取最新帧检测"由后台线程做
        worker = self._ensure_worker()
        if worker is not None:
            try:
                worker.push(frame, self._span_kind)
            except Exception as exc:  # noqa: BLE001 - 实时失败只降级
                logger.bind(tag=TAG).debug(f"[video] 实时识别入队失败: {exc}")
        return True

    def push_pcm(self, pcm: bytes, timestamp_ms: Optional[int] = None) -> None:
        if not self.enabled or not pcm:
            return
        with self._lock:
            self._pcm.append(
                PcmFrame(
                    timestamp_ms=int(timestamp_ms if timestamp_ms is not None else now_ms()),
                    data=bytes(pcm),
                )
            )
            # 只保留最近 5 分钟，避免长会话内存膨胀。
            # 注意：以"最新一帧的时间"为基准而不是墙上时钟，避免时钟注入/漂移时误删。
            newest = self._pcm[-1].timestamp_ms
            cutoff = newest - 5 * 60 * 1000
            if self._pcm and self._pcm[0].timestamp_ms < cutoff:
                self._pcm = [f for f in self._pcm if f.timestamp_ms >= cutoff]

    def person_present(self) -> Optional[bool]:
        """Return the latest fresh person-detection result for proactive checks."""
        if not self.proactive_enabled:
            return None
        worker = self._worker
        if worker is None or worker.degraded or not worker.is_alive():
            return None
        return worker.presence_snapshot(
            max_age_seconds=self.proactive_check_interval_seconds * 2.5
        )

    # ------------------------------------------------------------ 区间打点
    def on_user_speech_start(self, timestamp_ms: Optional[int] = None) -> None:
        if not self.enabled:
            return
        ts = int(timestamp_ms if timestamp_ms is not None else now_ms())
        with self._lock:
            if self._user_span is None:
                self._user_span = (ts, ts)
                # 实时线程用 span 标签判断帧归属，避免事后按时间戳猜区间
                self._span_kind = "user"

    def on_user_speech_stop(self, timestamp_ms: Optional[int] = None) -> None:
        if not self.enabled:
            return
        ts = int(timestamp_ms if timestamp_ms is not None else now_ms())
        with self._lock:
            if self._user_span is not None:
                start, _ = self._user_span
                self._user_span = (start, ts)
            if self._span_kind == "user":
                self._span_kind = None

    def on_tts_start(self, timestamp_ms: Optional[int] = None) -> None:
        if not self.enabled:
            return
        ts = int(timestamp_ms if timestamp_ms is not None else now_ms())
        with self._lock:
            if self._tts_span is None:
                self._tts_span = (ts, ts)
                self._span_kind = "tts"

    def on_tts_stop(self, timestamp_ms: Optional[int] = None) -> None:
        if not self.enabled:
            return
        ts = int(timestamp_ms if timestamp_ms is not None else now_ms())
        with self._lock:
            if self._tts_span is not None:
                start, _ = self._tts_span
                self._tts_span = (start, ts)
                self._last_tts_span = self._tts_span
                self._tts_span = None
            if self._span_kind == "tts":
                self._span_kind = None

    # ------------------------------------------------------------ 一轮结束
    def build_round(self, asr_result: Optional[AsrResult] = None) -> RoundArtifacts:
        """把刚结束的一轮渲染成视频 + 结构化结果。"""
        self.round_index += 1
        artifacts = RoundArtifacts(round_index=self.round_index)
        if not self.enabled:
            return artifacts

        if asr_result is not None:
            artifacts.asr = asr_result.to_dict()

        # 先让实时线程把本轮的帧消费完，再取快照，避免"渲染时仍在写入"的竞态
        worker = self._worker
        if worker is not None:
            try:
                worker.flush(timeout=2.0)
            except Exception as exc:  # noqa: BLE001
                logger.bind(tag=TAG).debug(f"[video] 等待实时线程失败: {exc}")

        with self._lock:
            user_span = self._user_span
            tts_span = self._last_tts_span
            frames = self._frames.snapshot()
            pcm_frames = list(self._pcm)
            self._user_span = None
            self._last_tts_span = None

        # 事前约束（不是发送时拦截）：单段最长 max_segment_ms，超长时只保留开头部分并记录说明
        for name, span in (("用户说话段", user_span), ("小智输出段", tts_span)):
            if span is None:
                continue
            if span[1] - span[0] > self.max_segment_ms:
                artifacts.notes.append(
                    f"{name} 时长 {span[1] - span[0]}ms 超过 max_segment_ms="
                    f"{self.max_segment_ms}，只保留开头 {self.max_segment_ms}ms"
                )
        if user_span is not None:
            user_span = (user_span[0], min(user_span[1], user_span[0] + self.max_segment_ms))
        if tts_span is not None:
            tts_span = (tts_span[0], min(tts_span[1], tts_span[0] + self.max_segment_ms))

        # 时间轴对齐：ASR 的句级时间相对音频起点，需要平移到视频帧的同一时间原点（用户说话段起点）
        segments: List[SpeechSegment] = []
        if asr_result is not None and user_span is not None:
            offset = int(user_span[0])
            for sentence in asr_result.sentences:
                segments.append(
                    SpeechSegment(
                        start_ms=offset + int(sentence.time[0]),
                        end_ms=offset + int(sentence.time[1]),
                        voiceprint_id=sentence.voiceprint_id,
                    )
                )

        if user_span is not None and frames:
            (
                artifacts.user_video,
                artifacts.user_images,
                artifacts.user_analysis,
                artifacts.user_storyboard,
            ) = self._render_and_analyze(
                "user", user_span, frames, pcm_frames, segments, artifacts
            )
            self._register_media(
                "user",
                artifacts.user_video,
                artifacts.user_images,
                artifacts.user_storyboard,
            )
        elif user_span is not None:
            artifacts.notes.append("用户说话段没有视频帧，仅保留音频与 ASR 结果")

        if tts_span is not None and frames:
            # 小智输出段是设备输出音频的时段：画面里没有人"在说话"，因此不传句级区间（全部标否）
            (
                artifacts.tts_video,
                artifacts.tts_images,
                artifacts.tts_analysis,
                artifacts.tts_storyboard,
            ) = self._render_and_analyze(
                "tts", tts_span, frames, pcm_frames, [], artifacts
            )
            self._register_media(
                "tts",
                artifacts.tts_video,
                artifacts.tts_images,
                artifacts.tts_storyboard,
            )

        self.store.prune_rounds(self.session_id, self.round_index)

        # 一轮结束：把实时线程的轮次状态清零，避免人物/face_id/计数污染下一轮
        worker = self._worker
        if worker is not None:
            try:
                worker.reset_round()
            except Exception as exc:  # noqa: BLE001 - 重置失败只降级
                logger.bind(tag=TAG).debug(f"[video] 重置实时线程轮次失败: {exc}")
        return artifacts

    def _render_and_analyze(
        self,
        kind: str,
        span: Tuple[int, int],
        frames: Sequence[VideoFrame],
        pcm_frames: Sequence[PcmFrame],
        segments: Sequence[SpeechSegment],
        artifacts: RoundArtifacts,
    ) -> Tuple[Optional[str], List[str], Optional[dict], Optional[dict]]:
        start_ms, end_ms = span
        # off 模式：画面一律不发（只发 ASR 文本），因此**不做任何渲染/分析**。
        # 否则 ffmpeg 封装 + YOLO 推理全部白跑一遍，产物最后被 build_content_blocks 丢掉。
        if self.storyboard_mode == "off":
            return None, [], None, None
        window = [f for f in frames if start_ms <= f.timestamp_ms <= end_ms]
        if not window:
            # 时间窗内没有帧：退化为"区间前最近的一批帧"
            window = [f for f in frames if f.timestamp_ms <= end_ms][-int(self.fps * 5) :]
        if not window:
            return None, [], None, None

        # 短视频兜底判定：时长低于阈值时不发 mp4（上游网关会以 code 11133 拒绝），
        # 改为每 image_fallback_interval_ms 抽一帧发图片。
        span_ms = max(0, int(end_ms) - int(start_ms))
        image_mode = span_ms < self.image_fallback_max_ms

        # 分镜路径：供应商只认图片内容块时，把整段压成宫格图 + 时间码清单。
        # 短视频兜底优先级更高（它已有实测依据：<0.5s 的 mp4 会被网关 400 拒绝），
        # 所以 image_mode 时不分镜。
        storyboard_payload: Optional[dict] = None
        if not image_mode and self._storyboard_enabled():
            if self._storyboard_span_allowed(span):
                storyboard_payload = self._build_storyboard(
                    kind, window, span, artifacts
                )
            else:
                artifacts.notes.append(
                    f"{kind} 段时长 {span_ms}ms 超过 multimodal.max_span_ms，"
                    f"跳过生成分镜（避免一张图覆盖过长内容）"
                )

        analysis: Optional[dict] = None
        annotated_path: Optional[str] = None
        annotated_frames: List[VideoFrame] = []

        # 先跑视觉分析拿到"处理过的视频"（画了 person_id / face_id /
        # 是否说话的标注视频），发给 LLM 的应当是这一版，而不是未处理的原始帧。
        if self.analyze:
            try:
                pipeline = self._get_pipeline()
                with self._pipeline_lock:
                    result = self._analyze_window(kind, window, segments, image_mode, pipeline)
                if result.ok:
                    analysis = {
                        "video": result.video_path,
                        "frames": result.frames,
                        "stats": result.stats,
                    }
                    annotated_path = result.video_path
                    annotated_frames = list(result.annotated_frames or [])
                    if annotated_path:
                        self.store.register(
                            annotated_path,
                            self.session_id,
                            self.round_index,
                            "annotated",
                        )
                    # 逐帧结构化 JSON 落盘，便于验收逐帧核对
                    frames_path = self._save_frames_json(analysis, kind)
                    if frames_path:
                        analysis["frames_json"] = frames_path
                else:
                    artifacts.notes.append(f"{kind} 视觉分析失败: {result.error}")
            except Exception as exc:  # noqa: BLE001
                logger.bind(tag=TAG).error(f"[video] {kind} 视觉分析异常: {exc}")
                artifacts.notes.append(f"{kind} 视觉分析异常: {exc}")

        if image_mode:
            # 短视频：不生成 mp4，直接按 0.1s 间隔抽帧存成 JPEG 发图片。
            image_paths = self._export_image_frames(kind, span_ms, window, annotated_frames)
            if image_paths:
                return None, image_paths, analysis, storyboard_payload
            artifacts.notes.append(
                f"{kind} 片段时长 {span_ms}ms 低于 {self.image_fallback_max_ms}ms，"
                f"抽帧发图片失败，退化为纯文本"
            )
            return None, [], analysis, storyboard_payload

        if storyboard_payload:
            # 分镜模式下**不把视频块也一起发**：build_content_blocks 会按 mode 只取分镜。
            # 但视频文件仍要落盘（验收/排查要看），所以照样走下面的封装逻辑。
            stats = storyboard_payload.get("stats") or {}
            artifacts.notes.append(
                f"{kind} 分镜：{stats.get('cells')} 格 / "
                f"{len(storyboard_payload.get('images') or [])} 张图 / "
                f"约 {stats.get('tokens_est')} token"
            )

        video_path: Optional[str] = None
        if annotated_path:
            # 两段统一使用无音轨的标注视频：音频信息已由 ASR 文本承载，
            # 视频本身不需要音轨（小智输出段本来就要求不录音）。
            video_path = annotated_path

        # 兜底：分析关闭 / 分析失败 / 封装失败时，退回原始帧录制
        if video_path is None:
            try:
                recorder = self._get_recorder()
                result = recorder.render(
                    RecordingRequest(
                        session_id=self.session_id,
                        kind=kind,
                        start_ms=start_ms,
                        end_ms=end_ms,
                        frames=window,
                        pcm_frames=() if kind == "tts" else pcm_frames,
                        fps=self.fps,
                    )
                )
                if result.ok:
                    video_path = result.path
                else:
                    artifacts.notes.append(f"{kind} 录制失败: {result.error}")
            except Exception as exc:  # noqa: BLE001
                logger.bind(tag=TAG).error(f"[video] {kind} 录制异常: {exc}")
                artifacts.notes.append(f"{kind} 录制异常: {exc}")
        return video_path, [], analysis, storyboard_payload

    def _analyze_window(
        self,
        kind: str,
        window: Sequence[VideoFrame],
        segments: Sequence[SpeechSegment],
        image_mode: bool,
        pipeline: VideoPipeline,
    ):
        """优先用实时线程已算好的结果导出；不可用时回退离线重放。"""
        worker = self._worker
        if worker is not None and not worker.degraded:
            # 等本段帧被消费干净（有超时，绝不无限等待）
            if worker.flush(timeout=0.2):
                records = worker.records_for(kind)
                if records:
                    stats = worker.stats()
                    return pipeline.render_round(
                        window,
                        records,
                        segments=segments,
                        session_id=self.session_id,
                        name=f"{kind}_round{self.round_index}",
                        mux=not image_mode,
                        policy_stats=stats,
                        skipped_frames=stats.get("skipped_frames", 0),
                        max_gap_frames=stats.get("max_gap_frames", 0),
                        gap_warnings=stats.get("gap_warnings", 0),
                        face_detects=stats.get("face_detects", 0),
                    )
            logger.bind(tag=TAG).debug(
                f"[video] {kind} 实时结果不可用，回退离线重放"
            )
        return pipeline.analyze(
            window,
            segments=segments,
            session_id=self.session_id,
            name=f"{kind}_round{self.round_index}",
            mux=not image_mode,
        )

    def _pick_image_indices(
        self, stamps: Sequence[int], interval_ms: int
    ) -> List[int]:
        """按固定间隔挑帧：首帧必取，之后每个间隔槽位只取最先落入的那一帧。

        stamps 必须是升序（同一槽位多帧时只保留第一帧，避免重复发同一时刻）。
        """
        if not stamps:
            return []
        interval_ms = max(1, int(interval_ms))
        picked: List[int] = [0]
        next_slot = interval_ms
        for index in range(1, len(stamps)):
            if stamps[index] >= next_slot:
                picked.append(index)
                # 跳过所有仍落在同一槽位内的帧（含重复时间戳）
                while next_slot <= stamps[index]:
                    next_slot += interval_ms
        return picked

    def _export_image_frames(
        self,
        kind: str,
        span_ms: int,
        window: Sequence[VideoFrame],
        annotated_frames: Sequence[VideoFrame],
    ) -> List[str]:
        """短视频兜底：按 image_fallback_interval_ms 抽帧落盘为 JPEG。

        优先用标注帧（与"发给模型的是视觉分析处理过的那一版"口径一致），
        分析关闭/分析失败时回退到原始帧。任何一张写盘失败都只跳过该张。
        """
        source = list(annotated_frames) if annotated_frames else list(window)
        if not source:
            return []

        stamps = [int(f.timestamp_ms) for f in source]
        order = sorted(range(len(source)), key=lambda i: stamps[i])
        sorted_stamps = [stamps[i] for i in order]
        picked = self._pick_image_indices(sorted_stamps, self.image_fallback_interval_ms)

        try:
            os.makedirs(self.output_dir, exist_ok=True)
        except OSError as exc:
            logger.bind(tag=TAG).warning(f"[video] 创建图片输出目录失败: {exc}")
            return []

        base_ms = int(source[order[0]].timestamp_ms) if order else 0
        paths: List[str] = []
        for slot, index in enumerate(picked):
            frame = source[order[index]]
            if not frame.data:
                continue
            # 文件名带真实时间戳，便于按时间轴核对：偏移 + 序号
            offset_ms = max(0, int(frame.timestamp_ms) - base_ms)
            name = (
                f"{kind}_round{self.round_index}_{self.session_id}"
                f"_{base_ms}_{offset_ms:04d}.jpg"
            )
            path = os.path.join(self.output_dir, name)
            try:
                with open(path, "wb") as handle:
                    handle.write(frame.data)
            except OSError as exc:
                logger.bind(tag=TAG).warning(f"[video] 保存抽帧图片失败 {path}: {exc}")
                continue
            paths.append(path)

        logger.bind(tag=TAG).info(
            f"[video] {kind} 片段 {span_ms}ms < {self.image_fallback_max_ms}ms，"
            f"改发图片 {len(paths)} 张（间隔 {self.image_fallback_interval_ms}ms，"
            f"来源={'标注帧' if annotated_frames else '原始帧'}）"
        )
        return paths

    def _register_media(
        self,
        kind: str,
        video_path: Optional[str],
        image_paths: Sequence[str],
        storyboard: Optional[dict] = None,
    ) -> None:
        """把本轮产物登记进 VideoStore，会话结束时统一删除。"""
        if video_path:
            self.store.register(video_path, self.session_id, self.round_index, kind)
        for path in image_paths or ():
            self.store.register(path, self.session_id, self.round_index, "image")
        for path in (storyboard or {}).get("images") or ():
            self.store.register(path, self.session_id, self.round_index, "storyboard")

    def _save_frames_json(self, analysis: dict, kind: str) -> Optional[str]:
        """把 frames[] 结构化结果落盘（内部统一 JSON）。"""
        try:
            os.makedirs(self.output_dir, exist_ok=True)
            path = os.path.join(
                self.output_dir,
                f"{kind}_round{self.round_index}_{self.session_id}_frames.json",
            )
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(
                    {
                        "session_id": self.session_id,
                        "round": self.round_index,
                        "kind": kind,
                        "video": analysis.get("video"),
                        "stats": analysis.get("stats"),
                        "frames": analysis.get("frames") or [],
                    },
                    handle,
                    ensure_ascii=False,
                )
            return path
        except OSError as exc:
            logger.bind(tag=TAG).warning(f"[video] 逐帧 JSON 落盘失败: {exc}")
            return None

    # ------------------------------------------------------------ 分镜
    def _storyboard_enabled(self) -> bool:
        """本轮是否走分镜路径（供应商没有视频能力，或配置显式要求）。"""
        return self.storyboard_mode == "storyboard"

    def _storyboard_span_allowed(self, span: Tuple[int, int]) -> bool:
        """段时长超过 max_span_ms 就不出分镜（事前约束，避免一张图里塞进几分钟内容）。

        配置缺省时退回 max_segment_ms（同一口径）——两者都是"单段最长多久"。
        """
        try:
            limit_ms = int(
                self.multimodal_config.get("max_span_ms") or self.max_segment_ms
            )
        except (TypeError, ValueError):
            limit_ms = self.max_segment_ms
        if limit_ms <= 0:
            return True
        return (int(span[1]) - int(span[0])) <= limit_ms

    def _build_storyboard(
        self,
        kind: str,
        window: Sequence[VideoFrame],
        span: Tuple[int, int],
        artifacts: RoundArtifacts,
    ) -> Optional[dict]:
        """把时间窗内的帧压成宫格图 + 时间码清单。失败只降级，不影响对话。"""
        try:
            from core.utils.video.storyboard import build_storyboard

            result = build_storyboard(
                window,
                span=span,
                fps=self.fps,
                config=self.multimodal_config,
                output_dir=self.output_dir,
                name=f"{kind}_round{self.round_index}_{self.session_id}",
                kind=kind,
            )
        except Exception as exc:  # noqa: BLE001 - 分镜失败只降级
            logger.bind(tag=TAG).error(f"[video] {kind} 分镜异常: {exc}")
            artifacts.notes.append(f"{kind} 分镜异常: {exc}")
            return None
        if not result.ok or not result.images:
            if result.error:
                artifacts.notes.append(f"{kind} 分镜失败: {result.error}")
            return None
        logger.bind(tag=TAG).info(
            f"[video] {kind} 分镜已生成：{result.stats.get('cells')} 格 / "
            f"{len(result.images)} 张图 / 约 {result.stats.get('tokens_est')} token / "
            f"耗时 {result.stats.get('elapsed_ms')}ms"
        )
        return {
            "images": list(result.images),
            "manifest": result.manifest,
            "stats": dict(result.stats),
            "cells": int(result.stats.get("cells") or 0),
        }

    def _get_recorder(self) -> VideoRecorder:
        if self._recorder is None:
            self._recorder = VideoRecorder(self.output_dir, fps=self.fps)
        return self._recorder

    def _ensure_worker(self) -> Optional[RealtimeVideoWorker]:
        """懒启动实时识别线程；不可用时返回 None，调用方回退到离线重放。"""
        if not self.analyze or self._worker_failed:
            return None
        if self._worker is not None:
            return self._worker
        with self._worker_lock:
            if self._worker is not None:
                return self._worker
            if self._worker_failed:
                return None
            try:
                pipeline = self._get_pipeline()
                worker = RealtimeVideoWorker(
                    config=pipeline.config,
                    pipeline=pipeline,
                    session_id=self.session_id,
                )
                if not worker.start():
                    self._worker_failed = True
                    return None
                self._worker = worker
                logger.bind(tag=TAG).info(
                    f"[video] 实时识别线程已启动 session={self.session_id}"
                    f"（min_gap_frames={worker.round.policy.config.min_gap_frames}, "
                    f"max_skip_frames={worker.round.policy.config.max_skip_frames}）"
                )
                return worker
            except Exception as exc:  # noqa: BLE001 - 启动失败一律降级
                self._worker_failed = True
                logger.bind(tag=TAG).error(
                    f"[video] 实时识别线程不可用，回退离线重放: {exc}"
                )
                return None

    def _stop_worker(self) -> None:
        with self._worker_lock:
            worker = self._worker
            self._worker = None
        if worker is not None:
            try:
                worker.stop()
            except Exception as exc:  # noqa: BLE001 - 退出路径不抛
                logger.bind(tag=TAG).debug(f"[video] 停止实时识别线程失败: {exc}")

    def _get_pipeline(self) -> VideoPipeline:
        """取视觉管线。

        - 构造时注入的管线优先（测试用）；
        - 否则复用进程级单例：模型（YOLO + InsightFace，约 12s / 620MB）只在
          进程内加载一次，所有会话共享，避免每个连接重付冷启动成本。
        """
        if self._pipeline is not None:
            return self._pipeline
        return get_video_pipeline(self.config, self.output_dir)

    # ------------------------------------------------------------ 清理
    def close(self) -> List[str]:
        """会话结束：删除本会话全部视频。

        说明：逐帧结构化 JSON（`*_frames.json`）是分析产物、不是视频，
        会话结束后不删除（验收需要留档核对）；如需清理请用 video.output_dir 整体删除。
        """
        # 先停实时识别线程，避免它继续消费已清理的帧
        self._stop_worker()
        self._frames.clear()
        with self._lock:
            self._pcm.clear()
        # 注意：这里不关闭 _pipeline。管线已是进程级单例、被所有会话共享，
        # 关闭会连带弄坏其他活跃会话，并让下一次连接重新付 12s 模型加载成本；
        # 统一由 reset_video_pipeline() 在进程退出时关闭。
        self._pipeline = None
        return self.store.close_session(self.session_id)


def simulate_frames(jpegs: Sequence[bytes], start_ms: int = 0, interval_ms: int = 100) -> List[VideoFrame]:
    """测试辅助：把一串 JPEG 变成带时间戳的帧。"""
    return [
        VideoFrame(data=data, timestamp_ms=start_ms + index * interval_ms)
        for index, data in enumerate(jpegs)
    ]


def encode_frames(messages: Sequence[bytes]) -> List[bytes]:
    """测试辅助：内联构造二进制视频帧。"""
    return [build_video_frame(jpeg, index * 100) for index, jpeg in enumerate(messages)]
