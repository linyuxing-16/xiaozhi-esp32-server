"""视觉分析管线（逐帧人物/人脸/说话信息 + 实时调度）。

输入：一段视频的 JPEG 帧序列（带时间戳）+ ASR/VAD 的句级区间（含声纹 id）。
输出：
- 标注视频（画框 + person_id + face_id + 是否说话）；
- `frames[]` 结构化 JSON：每帧每个人物都有 bbox / person_id / speaking / detected，
  face_id 只在"露出可识别人脸"时出现（缺失即不写该 key）。

实时性做法：检测降频 + 跟踪补帧 + 人脸低频 + 说话判定与画框逐帧，
超预算自适应加大检测间隔，永不积压（处理是顺序的，队列只按帧推进）。
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from config.logger import setup_logging
from core.utils.video import annotator
from core.utils.video.capabilities import detect_capabilities
from core.utils.video.detector import ByteTrackTracker, DetectorBackend, create_detector
from core.utils.video.face import FaceRecognizer, associate_faces_to_persons
from core.utils.video.frames import VideoFrame
from core.utils.video.scheduler import LatestFramePolicy, SchedulerConfig
from core.utils.video.speaker import (
    MouthMotionTracker,
    SpeechSegment,
    SpeakerCandidate,
    SpeakerDetector,
    build_speaker_detector,
)

TAG = __name__
logger = setup_logging()


@dataclass
class PipelineConfig:
    """视觉管线配置（对应 config.yaml 的 video.*）。"""

    fps: int = 10
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    detector: dict = field(default_factory=dict)
    face: dict = field(default_factory=dict)
    speaker: dict = field(default_factory=dict)
    annotate: bool = True
    jpeg_quality: int = 80

    @classmethod
    def from_config(cls, config: Optional[dict]) -> "PipelineConfig":
        config = config or {}
        return cls(
            fps=int(config.get("fps", 10)),
            scheduler=SchedulerConfig.from_config(config.get("scheduler") or {}),
            detector=config.get("detector") or {},
            face=config.get("face") or {},
            speaker=config.get("speaker") or {},
            annotate=bool(config.get("annotate", True)),
            jpeg_quality=int(config.get("jpeg_quality", 80)),
        )


@dataclass
class AnalysisResult:
    """一次视觉分析的结果。"""

    ok: bool
    video_path: Optional[str] = None
    frames: List[dict] = field(default_factory=list)
    stats: dict = field(default_factory=dict)
    error: Optional[str] = None
    # 标注后的逐帧 JPEG（与 frames[] 一一对应）。短视频兜底走"抽帧发图片"时
    # 直接复用这批标注帧，保证发给模型的是视觉分析处理过的那一版；annotate=false 时为空。
    annotated_frames: List["VideoFrame"] = field(default_factory=list)

    def to_json(self, indent: Optional[int] = 2) -> str:
        return json.dumps(
            {"video": self.video_path, "frames": self.frames, "stats": self.stats},
            ensure_ascii=False,
            indent=indent,
        )


class VideoPipeline:
    """把一帧帧 JPEG 变成"标注视频 + 逐帧结构化 JSON"。"""

    def __init__(
        self,
        config: Optional[PipelineConfig] = None,
        output_dir: str = "data/video",
        detector: Optional[DetectorBackend] = None,
        recognizer: Optional[FaceRecognizer] = None,
        speaker_detector: Optional[SpeakerDetector] = None,
    ):
        self.config = config or PipelineConfig()
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        self.detector = detector or create_detector(self.config.detector)
        self.recognizer = recognizer if recognizer is not None else FaceRecognizer(
            self.config.face
        )
        self.speaker_detector = speaker_detector or build_speaker_detector(
            self.config.speaker
        )
        # 注意：MouthMotionTracker 是"按 person_id 记账"的有状态对象，而 person_id
        # 每轮视频都从 1 重新开始编号。因此它绝不能挂在 pipeline 上（pipeline 现已
        # 是进程级单例，所有会话共享），必须在 analyze() 里按轮次新建，见 state["mouth_tracker"]。

    # ------------------------------------------------------------------ 单帧
    def _analyze_frame(
        self,
        image: np.ndarray,
        frame: VideoFrame,
        plan,
        segments: Sequence[SpeechSegment],
        voiceprint_history: Dict[str, str],
        state: dict,
        clues: Optional[Dict[int, dict]] = None,
        defer_speaking: bool = False,
    ) -> List[dict]:
        """处理一帧，返回该帧的人物结构化列表。"""
        height, width = image.shape[:2]
        started = time.monotonic()

        detections = self.detector.detect(image) if plan.run_detect else []
        # 只有"真跑了检测"的帧才允许让轨迹过期（跳过帧没有任何新证据）
        tracks = state["tracker"].step(
            detections, detected=plan.run_detect, allow_expire=plan.run_detect
        )

        if plan.run_face and plan.run_detect:
            faces = self.recognizer.detect(image)
            boxes = [track.detection.as_bbox() for track in tracks]
            face_assignments = associate_faces_to_persons(boxes, faces)
            # 缓存按 track_id 存：只保留本帧仍存在、且确实检到人脸的轨迹，
            # 避免旧人脸结果挂在已经离开画面的人物上（口径：不猜）。
            previous_faces: Dict[int, object] = state.get("faces") or {}
            previous_ids: Dict[int, str] = state.get("face_ids") or {}
            current_ids = {track.track_id for track in tracks}
            new_faces: Dict[int, object] = {}
            new_ids: Dict[int, str] = {}
            for index, observation in face_assignments.items():
                track_id = tracks[index].track_id
                new_faces[track_id] = observation
                face_id = self.recognizer.identify(observation)
                if face_id:
                    new_ids[track_id] = face_id
                elif track_id in previous_ids:
                    # 同一张脸这次识别不出（例如侧脸）：沿用已知 face_id
                    new_ids[track_id] = previous_ids[track_id]
            state["faces"] = new_faces
            state["face_ids"] = new_ids
            # 仍在画面但本帧没检到脸的人物：沿用上一轮的人脸缓存
            for track_id in current_ids:
                if track_id not in new_faces and track_id in previous_faces:
                    new_faces[track_id] = previous_faces[track_id]
                    if track_id in previous_ids:
                        new_ids[track_id] = previous_ids[track_id]

        cached_faces: Dict[int, object] = state.get("faces") or {}
        cached_ids: Dict[int, str] = state.get("face_ids") or {}

        objects: List[dict] = []
        gray = None
        try:
            import cv2

            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        except Exception:  # noqa: BLE001
            gray = None

        candidates: List[SpeakerCandidate] = []
        for track in tracks:
            observation = cached_faces.get(track.track_id)
            face_box = observation.bbox if observation is not None else None
            face_id = cached_ids.get(track.track_id)
            mouth_motion = 0.0
            if gray is not None:
                mouth_motion = state["mouth_tracker"].update(
                    track.track_id, gray, face_box
                )
            candidates.append(
                SpeakerCandidate(
                    person_id=track.track_id,
                    face_box=face_box,
                    frame_width=width,
                    frame_height=height,
                    frontal_score=observation.frontal_score if observation is not None else 0.0,
                    mouth_motion=mouth_motion,
                    face_id=face_id,
                )
            )

        segment = self._segment_for(frame.timestamp_ms, segments)
        speaking_ids = set()
        if defer_speaking:
            # 实时模式：ASR 的句级区间要到本轮结束才有，无法当场判定"谁在说话"。
            # 因此这里只把打分所需线索（嘴部动作/正脸度/人脸框/声纹关联）存下来，
            # 由 render_round() 在轮末统一判定，保证与离线重放同一套打分逻辑。
            clue_bag = state.setdefault("clues", {})
            clue_bag[int(frame.timestamp_ms)] = {
                int(candidate.person_id): {
                    "face_box": list(candidate.face_box) if candidate.face_box else None,
                    "frame_width": int(candidate.frame_width),
                    "frame_height": int(candidate.frame_height),
                    "frontal_score": float(candidate.frontal_score),
                    "mouth_motion": float(candidate.mouth_motion),
                    "face_id": candidate.face_id,
                }
                for candidate in candidates
            }
            segment = None
        if segment is not None and candidates:
            scores = self.speaker_detector.score(
                candidates, segment, voiceprint_history=voiceprint_history
            )
            chosen = self.speaker_detector.decide(scores, self.speaker_detector.threshold)
            if chosen is not None:
                speaking_ids.add(chosen)
                # 建立 face_id -> 声纹 id 的关联，供后续轮次一致性加分
                for candidate in candidates:
                    if candidate.person_id == chosen and candidate.face_id and segment.voiceprint_id:
                        voiceprint_history.setdefault(
                            candidate.face_id, segment.voiceprint_id
                        )

        for track, candidate in zip(tracks, candidates):
            entry = {
                "timestamp_ms": int(frame.timestamp_ms),
                "person_id": int(track.track_id),
                "bbox": track.detection.as_bbox(),
                "speaking": track.track_id in speaking_ids,
                "detected": bool(track.detected and plan.run_detect),
            }
            # 关键口径：人脸不可识别时 face_id 字段缺失（不写空串、不猜）
            observation = cached_faces.get(track.track_id)
            if observation is not None and observation.recognizable():
                face_id = cached_ids.get(track.track_id)
                if face_id:
                    entry["face_id"] = face_id
                    entry["face_bbox"] = [int(v) for v in observation.bbox]
            objects.append(entry)

        elapsed_ms = (time.monotonic() - started) * 1000.0
        # 注意：这里只记录耗时用于统计，**不再**用它反向调节识别频率。
        # 识别频率由 LatestFramePolicy 按"真实跳过的帧数"决定（处理慢 -> 跳过得多 -> 频率自然低）。
        state["elapsed"].append(elapsed_ms)

        if self.config.annotate:
            annotator.draw_annotations(image, objects)
        return objects

    @staticmethod
    def _segment_for(timestamp_ms: int, segments: Sequence[SpeechSegment]) -> Optional[SpeechSegment]:
        for segment in segments:
            if segment.contains(timestamp_ms):
                return segment
        return None

    # ------------------------------------------------------------------ 整段
    def analyze(
        self,
        frames: Sequence[VideoFrame],
        segments: Optional[Sequence[SpeechSegment]] = None,
        session_id: str = "session",
        name: str = "annotated",
        mux: bool = True,
    ) -> AnalysisResult:
        caps = detect_capabilities()
        if not frames:
            return AnalysisResult(ok=False, error="没有视频帧")

        segments = list(segments or [])
        policy = LatestFramePolicy(self.config.scheduler)
        state = self._new_state(policy)
        voiceprint_history: Dict[str, str] = {}

        out_frames: List[dict] = []
        annotated: List[VideoFrame] = []
        decode_failures = 0
        # 离线重放：按 min_gap_frames 做确定性节流，语义与实时线程一致
        skipped_since_detect = 0

        for frame in frames:
            image = annotator.decode_jpeg(frame.data)
            if image is None:
                decode_failures += 1
                continue
            plan = policy.step(skipped_since_detect)
            skipped_since_detect = 0 if plan.run_detect else skipped_since_detect + 1
            objects = self._analyze_frame(
                image, frame, plan, segments, voiceprint_history, state
            )
            out_frames.append(
                {"timestamp_ms": int(frame.timestamp_ms), "persons": objects}
            )
            if self.config.annotate:
                encoded = annotator.encode_jpeg(image, self.config.jpeg_quality)
                if encoded:
                    annotated.append(
                        VideoFrame(
                            data=encoded,
                            timestamp_ms=frame.timestamp_ms,
                            width=image.shape[1],
                            height=image.shape[0],
                        )
                    )

        return self._finish(
            mode="replay",
            out_frames=out_frames,
            annotated=annotated,
            source_frames=frames,
            state=state,
            policy=policy,
            decode_failures=decode_failures,
            session_id=session_id,
            name=name,
            mux=mux,
        )

    # ------------------------------------------------------- 实时结果导出
    def _resolve_speaking(
        self,
        timestamp_ms: int,
        clues: Dict[int, dict],
        segments: Sequence[SpeechSegment],
    ) -> set:
        """轮末用 ASR 句级区间补判"这一帧谁在说话"。"""
        segment = self._segment_for(timestamp_ms, segments)
        if segment is None or not clues:
            return set()
        candidates = [
            SpeakerCandidate(
                person_id=int(pid),
                face_box=info.get("face_box"),
                frame_width=int(info.get("frame_width") or 0),
                frame_height=int(info.get("frame_height") or 0),
                frontal_score=float(info.get("frontal_score") or 0.0),
                mouth_motion=float(info.get("mouth_motion") or 0.0),
                face_id=info.get("face_id"),
            )
            for pid, info in clues.items()
        ]
        scores = self.speaker_detector.score(candidates, segment)
        chosen = self.speaker_detector.decide(scores, self.speaker_detector.threshold)
        return {chosen} if chosen is not None else set()

    def render_round(
        self,
        frames: Sequence[VideoFrame],
        records: Sequence[dict],
        segments: Optional[Sequence[SpeechSegment]] = None,
        session_id: str = "session",
        name: str = "annotated",
        mux: bool = True,
        policy_stats: Optional[dict] = None,
        skipped_frames: int = 0,
        max_gap_frames: int = 0,
        gap_warnings: int = 0,
        face_detects: int = 0,
    ) -> AnalysisResult:
        """把"实时线程已经识别过的结果"渲染成标注视频 + 结构化 JSON。

        与 analyze() 的区别：这里**不再做任何检测**，只按 records 里已经算好的
        persons 逐帧画框、编码、封装。records 与 frames 按 timestamp_ms 对齐，
        没有记录的帧（理论上不会出现）按"无人"处理并记一条 note。
        """
        caps = detect_capabilities()
        if not frames:
            return AnalysisResult(ok=False, error="没有视频帧")

        segments = list(segments or [])
        by_ts: Dict[int, List[dict]] = {}
        for entry in records or ():
            if not isinstance(entry, dict):
                continue
            try:
                ts = int(entry.get("timestamp_ms", 0))
            except (TypeError, ValueError):
                continue
            persons = [dict(p) for p in (entry.get("persons") or [])]
            clues = entry.get("clues") or {}
            # 轮末补判"谁在说话"：实时线程当时拿不到 ASR 句级区间，这里统一回填
            if segments and clues:
                speaking_ids = self._resolve_speaking(ts, clues, segments)
                for person in persons:
                    person["speaking"] = int(person.get("person_id")) in speaking_ids
            by_ts[ts] = persons

        out_frames: List[dict] = []
        annotated: List[VideoFrame] = []
        decode_failures = 0
        missing = 0

        for frame in frames:
            image = annotator.decode_jpeg(frame.data)
            if image is None:
                decode_failures += 1
                continue
            ts = int(frame.timestamp_ms)
            if ts in by_ts:
                objects = by_ts[ts]
            elif by_ts:
                # 边界帧（用户段结束与小智段开始可能同一个时间戳）会被实时线程
                # 打到其中一个 span 上。这里沿用它最近的已知结果，避免凭空丢框。
                nearest = min(by_ts, key=lambda k: abs(k - ts))
                objects = by_ts[nearest]
                missing += 1
            else:
                objects = []
                missing += 1
            if self.config.annotate and objects:
                annotator.draw_annotations(image, objects)
            out_frames.append({"timestamp_ms": ts, "persons": objects})
            if self.config.annotate:
                encoded = annotator.encode_jpeg(image, self.config.jpeg_quality)
                if encoded:
                    annotated.append(
                        VideoFrame(
                            data=encoded,
                            timestamp_ms=frame.timestamp_ms,
                            width=image.shape[1],
                            height=image.shape[0],
                        )
                    )
        if missing:
            logger.bind(tag=TAG).debug(f"[video] 实时结果缺失 {missing} 帧，按无人处理")

        source = annotated if annotated else list(frames)
        video_path = None
        if mux and caps.ffmpeg and source:
            video_path = self._mux_video(source, session_id, name, None)
            if video_path is None:
                logger.bind(tag=TAG).warning("[video] 标注视频封装失败，仅返回结构化 JSON")

        detected_frames = sum(
            1 for entry in out_frames if any(p.get("detected") for p in entry["persons"])
        )
        total_persons = sum(len(entry["persons"]) for entry in out_frames)
        scheduler_stats = dict(policy_stats or {})
        scheduler_stats.update(
            {
                "mode": "realtime",
                "skipped_frames": int(skipped_frames),
                "max_gap_frames": int(max_gap_frames),
                "gap_warnings": int(gap_warnings),
                "face_detects": int(face_detects),
            }
        )
        stats = {
            "mode": "realtime",
            "frames": len(out_frames),
            "decode_failures": decode_failures,
            "detected_frames": detected_frames,
            "tracked_only_frames": len(out_frames) - detected_frames,
            "persons_total": total_persons,
            "scheduler": scheduler_stats,
            "detector_backend": getattr(self.detector, "name", "unknown"),
            "face_enabled": bool(getattr(self.recognizer, "enabled", False)),
        }
        if out_frames:
            stats["tracked_only_ratio"] = round(
                (len(out_frames) - detected_frames) / float(len(out_frames)), 4
            )
        return AnalysisResult(
            ok=True,
            video_path=video_path,
            frames=out_frames,
            stats=stats,
            annotated_frames=annotated,
        )

    # ------------------------------------------------------------ 内部工具
    def _new_state(self, policy: LatestFramePolicy) -> dict:
        """一轮分析所需的全部有状态对象（每轮必须新建）。"""
        # 轨迹丢失容忍必须覆盖"最长一次识别间隔"，否则被跳过的帧会因轨迹过期而丢框
        max_misses = max(15, int(policy.config.max_skip_frames) + 5)
        return {
            "tracker": ByteTrackTracker(max_misses=max_misses),
            "scheduler": policy,
            "elapsed": [],
            "faces": {},
            "face_ids": {},
            # 每轮新建：person_id 每轮从 1 重编号，跨轮/跨会话共享会互相污染嘴部历史
            "mouth_tracker": MouthMotionTracker(),
        }

    def _finish(
        self,
        mode: str,
        out_frames: List[dict],
        annotated: List[VideoFrame],
        source_frames: Sequence[VideoFrame],
        state: dict,
        policy: LatestFramePolicy,
        decode_failures: int,
        session_id: str,
        name: str,
        mux: bool,
    ) -> AnalysisResult:
        """封装视频 + 汇总统计（analyze 与实时导出共用口径）。"""
        caps = detect_capabilities()
        source = annotated if annotated else list(source_frames)
        video_path = None
        # mux=False：短视频兜底走"抽帧发图片"时不需要 mp4，省掉一次 ffmpeg 编码，
        # 直接降低本轮的首字延迟（标注帧仍通过 annotated_frames 返回）。
        if mux and caps.ffmpeg and source:
            video_path = self._mux_video(source, session_id, name, None)
            if video_path is None:
                logger.bind(tag=TAG).warning("[video] 标注视频封装失败，仅返回结构化 JSON")

        elapsed = state.get("elapsed") or [0.0]
        detected_frames = sum(
            1 for entry in out_frames if any(p.get("detected") for p in entry["persons"])
        )
        total_persons = sum(len(entry["persons"]) for entry in out_frames)
        stats = {
            "mode": mode,
            "frames": len(out_frames),
            "decode_failures": decode_failures,
            # 以下耗时指标只用于诊断，**不再**参与识别频率的判定
            "avg_ms": round(float(np.mean(elapsed)), 2),
            "max_ms": round(float(np.max(elapsed)), 2),
            "p95_ms": round(float(np.percentile(elapsed, 95)), 2),
            "detected_frames": detected_frames,
            "tracked_only_frames": len(out_frames) - detected_frames,
            "persons_total": total_persons,
            "scheduler": policy.stats(),
            "detector_backend": getattr(self.detector, "name", "unknown"),
            "face_enabled": bool(getattr(self.recognizer, "enabled", False)),
        }
        if out_frames:
            stats["tracked_only_ratio"] = round(
                (len(out_frames) - detected_frames) / float(len(out_frames)), 4
            )
        return AnalysisResult(
            ok=True,
            video_path=video_path,
            frames=out_frames,
            stats=stats,
            annotated_frames=annotated,
        )

    def _mux_video(
        self,
        frames: Sequence[VideoFrame],
        session_id: str,
        name: str,
        scheduler: Optional[object] = None,
    ) -> Optional[str]:
        workdir = tempfile.mkdtemp(prefix="xzannot_")
        try:
            for index, frame in enumerate(frames):
                with open(os.path.join(workdir, f"f_{index:06d}.jpg"), "wb") as handle:
                    handle.write(frame.data)
            output_path = os.path.join(
                self.output_dir, f"{name}_{session_id}_{int(time.time())}.mp4"
            )
            args = [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-framerate",
                str(max(1, self.config.fps)),
                "-i",
                os.path.join(workdir, "f_%06d.jpg"),
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-pix_fmt",
                "yuv420p",
                "-r",
                str(max(1, self.config.fps)),
                output_path,
            ]
            result = subprocess.run(
                args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=300
            )
            if result.returncode != 0:
                logger.bind(tag=TAG).error(
                    f"[video] ffmpeg 标注视频封装失败: "
                    f"{(result.stderr or b'').decode('utf-8', 'replace')[-800:]}"
                )
                return None
            return output_path
        except Exception as exc:  # noqa: BLE001
            logger.bind(tag=TAG).error(f"[video] 标注视频封装异常: {exc}")
            return None
        finally:
            shutil.rmtree(workdir, ignore_errors=True)

    def close(self) -> None:
        if self.recognizer is not None:
            self.recognizer.close()


# ---------------------------------------------------------------- 进程级单例
# 模型加载实测约 12s / 常驻 620MB（YOLOv8n + InsightFace buffalo_l）。
# 若每个 WebSocket 连接都新建管线，冷启动成本会被摊到该连接的第一次对话上，
# 直接表现为"本轮视频准备耗时 35~46 秒、首字延迟爆炸"。
# 因此管线提升为进程级单例：启动预加载一次，所有会话共享。
#
# 线程安全说明：
# - 创建过程用双重检查锁保护，避免并发连接各自加载一份模型；
# - 共享后 detector / recognizer 内部的推理调用各自加锁（见 detector.py / face.py），
#   保证不串结果；
# - 有状态对象（LatestFramePolicy / ByteTrackTracker / MouthMotionTracker / 人脸缓存）
#   一律在 analyze() 内按轮次新建，不进单例。
_pipeline: Optional["VideoPipeline"] = None
_pipeline_lock = threading.Lock()


def get_video_pipeline(
    video_config: Optional[dict] = None,
    output_dir: str = "data/video",
) -> "VideoPipeline":
    """取进程级共享的视觉管线（首次调用时加载模型，之后直接复用）。

    双重检查锁：快路径无锁返回，慢路径串行化创建，确保并发下只加载一次。
    """
    global _pipeline
    if _pipeline is not None:  # 快路径
        return _pipeline
    with _pipeline_lock:
        if _pipeline is not None:  # 慢路径再判一次
            return _pipeline
        config = PipelineConfig.from_config(video_config)
        pipeline = VideoPipeline(config, output_dir=output_dir)
        # 首次推理还要额外付一次冷启动（算子选择/内存池），实测首次 analyze
        # 比后续多 10s 左右。这里用一张小图各跑一次，把这份成本留在启动阶段。
        _warmup(pipeline)
        _pipeline = pipeline
        logger.bind(tag=TAG).info(
            f"[video] 视觉管线已创建（进程级单例，后续连接共享）output_dir={output_dir}"
        )
        return _pipeline


def _warmup(pipeline: "VideoPipeline") -> None:
    """预热一次检测/人脸推理，避免首个真实轮次承担冷启动。

    失败只记 debug：预热属于性能优化，任何异常都不应影响功能。
    """
    try:
        import numpy as _np

        # 320x240 全零图：形状与实际设备帧一致，且不依赖任何模型权重内容。
        blank = _np.zeros((240, 320, 3), dtype=_np.uint8)
        started = time.monotonic()
        try:
            pipeline.detector.detect(blank)
        except Exception as exc:  # noqa: BLE001
            logger.bind(tag=TAG).debug(f"[video] 检测预热失败（不影响功能）: {exc}")
        try:
            pipeline.recognizer.detect(blank)
        except Exception as exc:  # noqa: BLE001
            logger.bind(tag=TAG).debug(f"[video] 人脸预热失败（不影响功能）: {exc}")
        logger.bind(tag=TAG).info(
            f"[video] 模型预热完成，耗时 {(time.monotonic() - started) * 1000:.0f}ms"
        )
    except Exception as exc:  # noqa: BLE001
        logger.bind(tag=TAG).debug(f"[video] 预热跳过: {exc}")


def reset_video_pipeline() -> None:
    """关闭并清空单例（仅供测试与进程退出时调用）。"""
    global _pipeline
    with _pipeline_lock:
        if _pipeline is not None:
            try:
                _pipeline.close()
            except Exception as exc:  # noqa: BLE001 - 退出路径不抛
                logger.bind(tag=TAG).warning(f"[video] 关闭视觉管线异常: {exc}")
            _pipeline = None
