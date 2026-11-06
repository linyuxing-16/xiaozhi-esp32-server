"""帧调度策略：配置里只留上下限，实际识别频率由"处理速度"自然决定。

设计要点（v2，替换 v1 的"按单帧耗时调节间隔"）：

| 概念 | 含义 |
| --- | --- |
| `min_gap_frames` | **频率上限**（最快档）：每 `min_gap_frames` 帧最多识别 1 帧 |
| `max_skip_frames` | **健康阈值**（最慢档）：相邻两次识别的间隔超过它就告警，**不改任何数据** |
| `face_every_n_detects` | 每 N 次"检测帧"跑一次人脸，随检测节奏自动缩放 |

关键区别：v1 用 `target_budget_ms` 判断"这帧超预算了就把间隔 +1"，
本质是**按阈值反推频率**；v2 不再做任何反推——调用方永远只把"最新到达的那一帧"
交进来，中间被跳过的帧数以真实到达数为准，处理越慢、跳过的帧自然越多，
识别频率因此**由实测处理速度决定**，而不是由某个毫秒阈值算出来。

`max_skip_frames` 只用于回答一个问题："这台机器是不是已经跟不上设备的推流帧率了"，
超出时记一条 warning（同轮内限流），视频与逐帧 JSON 的内容一个字都不改。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from config.logger import setup_logging

TAG = __name__
logger = setup_logging()


@dataclass
class SchedulerConfig:
    """调度配置（对应 `video.scheduler`）。"""

    # 最快档：每 min_gap_frames 帧最多识别 1 次（1 = 每帧都可识别）
    min_gap_frames: int = 2
    # 最慢档：相邻两次识别的间隔帧数超过它就告警（不改数据）
    max_skip_frames: int = 12
    # 每 N 次检测跑一次人脸识别（人脸变化慢，无需每次检测都跑）
    face_every_n_detects: int = 5
    # 降分辨率档位（检测输入尺寸）
    detector_input_size: int = 320

    @classmethod
    def from_config(cls, config: Optional[dict]) -> "SchedulerConfig":
        """从配置字典构造；同时兼容 v1 的旧键。"""
        config = config or {}

        min_gap = config.get("min_gap_frames")
        max_skip = config.get("max_skip_frames")
        face_detects = config.get("face_every_n_detects")

        # ---------- 兼容 v1 旧键（detect_every_n_frames / max_detect_interval）----------
        legacy_gap = config.get("detect_every_n_frames")
        legacy_max = config.get("max_detect_interval")
        legacy_face = config.get("face_every_n_frames")
        if min_gap is None and legacy_gap is not None:
            min_gap = legacy_gap
            logger.bind(tag=TAG).warning(
                "[video] 配置项 detect_every_n_frames 已废弃，请改用 min_gap_frames（含义相同）"
            )
        if max_skip is None and legacy_max is not None:
            max_skip = legacy_max
            logger.bind(tag=TAG).warning(
                "[video] 配置项 max_detect_interval 已废弃，请改用 max_skip_frames"
            )
        if face_detects is None and legacy_face is not None:
            # 旧键是"每多少帧一次"，换算成"每多少次检测一次"
            import math

            base = max(1, int(min_gap if min_gap is not None else 3))
            face_detects = max(1, int(math.ceil(float(legacy_face) / base)))
            logger.bind(tag=TAG).warning(
                "[video] 配置项 face_every_n_frames 已废弃，请改用 face_every_n_detects"
            )
        # v1 的预算体系已退场：存在只提示，不再参与任何计算
        if "target_budget_ms" in config or "adaptive" in config:
            logger.bind(tag=TAG).warning(
                "[video] 配置项 target_budget_ms / adaptive 已废弃：识别频率现在由处理速度决定，不再按预算反推"
            )

        min_gap = max(1, int(min_gap if min_gap is not None else 2))
        max_skip = max(1, int(max_skip if max_skip is not None else 12))
        if max_skip < min_gap:
            logger.bind(tag=TAG).warning(
                f"[video] max_skip_frames={max_skip} 小于 min_gap_frames={min_gap}，已抬升到 {min_gap}"
            )
            max_skip = min_gap

        return cls(
            min_gap_frames=min_gap,
            max_skip_frames=max_skip,
            face_every_n_detects=max(1, int(face_detects if face_detects is not None else 5)),
            detector_input_size=int(config.get("detector_input_size", 320)),
        )

    # ---------- v1 只读别名（避免外部脚本/旧测试读取时报错）----------
    @property
    def detect_every_n_frames(self) -> int:
        """旧名别名：等价于 min_gap_frames。"""
        return self.min_gap_frames

    @property
    def max_detect_interval(self) -> int:
        """旧名别名：等价于 max_skip_frames。"""
        return self.max_skip_frames


@dataclass
class FramePlan:
    """单帧要做什么。"""

    frame_index: int
    run_detect: bool
    run_face: bool
    # gap_frames：本帧距上一次"真正识别"之间被跳过的帧数
    gap_frames: int = 0
    # 本帧间隔是否已超过 max_skip_frames（仅用于告警）
    gap_warning: bool = False

    # 兼容旧字段名
    @property
    def detect_interval(self) -> int:
        return self.gap_frames + 1

    @property
    def face_interval(self) -> int:
        return 0


class LatestFramePolicy:
    """"永远只处理最新帧"的计数策略（无线程、纯同步，便于确定性单测）。

    调用方每次把"当前队列里最新的一帧"交进来，并告知它距上次识别之间
    **已经有几帧被跳过**；本策略只判断这帧要不要真跑检测/人脸。
    因为间隔帧数由真实到达数决定，处理越慢 -> 间隔越大 -> 频率自然下降。
    """

    def __init__(self, config: Optional[SchedulerConfig] = None):
        self.config = config or SchedulerConfig()
        self.frame_index = 0
        self.detects = 0
        self.skipped_frames = 0
        self.max_gap_seen = 0
        self.gap_warnings = 0
        self.face_detects = 0
        self.last_gap_frames = 0

    def step(self, gap_frames: int = 0) -> FramePlan:
        """判断本帧是否要跑检测。

        gap_frames: 本帧之前已被跳过（未识别）的帧数。
        """
        index = self.frame_index
        self.frame_index += 1
        gap = max(0, int(gap_frames))
        # 每 min_gap_frames 帧最多识别 1 次：间隔达到 min_gap_frames-1 才轮到本帧；
        # 第一帧永远检测（冷启动必须先建立跟踪轨迹，否则开头几帧没有 bbox）。
        run_detect = self.detects == 0 or gap >= self.config.min_gap_frames - 1
        gap_warning = False
        if run_detect:
            self.detects += 1
            self.last_gap_frames = gap
            self.max_gap_seen = max(self.max_gap_seen, gap)
            if gap > self.config.max_skip_frames:
                gap_warning = True
                self.gap_warnings += 1
        else:
            self.skipped_frames += 1
        # 人脸在"第 1 次检测"就跑（人脸变化慢，之后每 face_every_n_detects 次检测跑一次）
        run_face = run_detect and (
            (self.detects - 1) % self.config.face_every_n_detects == 0
        )
        if run_face:
            self.face_detects += 1
        return FramePlan(
            frame_index=index,
            run_detect=run_detect,
            run_face=run_face,
            gap_frames=gap,
            gap_warning=gap_warning,
        )

    def skip(self) -> FramePlan:
        """显式跳过一次检测（只推进计数，不做任何决策）。"""
        index = self.frame_index
        self.frame_index += 1
        self.skipped_frames += 1
        return FramePlan(
            frame_index=index,
            run_detect=False,
            run_face=False,
            gap_frames=0,
            gap_warning=False,
        )

    def stats(self) -> dict:
        return {
            "mode": "latest-frame",
            "frames_planned": self.frame_index,
            "detects": self.detects,
            "skipped_frames": self.skipped_frames,
            "max_gap_frames": self.max_gap_seen,
            "gap_warnings": self.gap_warnings,
            "face_detects": self.face_detects,
            "min_gap_frames": self.config.min_gap_frames,
            "max_skip_frames": self.config.max_skip_frames,
            "face_every_n_detects": self.config.face_every_n_detects,
        }

    def reset(self) -> None:
        self.frame_index = 0
        self.detects = 0
        self.skipped_frames = 0
        self.max_gap_seen = 0
        self.gap_warnings = 0
        self.face_detects = 0
        self.last_gap_frames = 0


# 旧类名别名：外部（含历史测试、tmp 调参脚本）仍可用 FrameScheduler
FrameScheduler = LatestFramePolicy
