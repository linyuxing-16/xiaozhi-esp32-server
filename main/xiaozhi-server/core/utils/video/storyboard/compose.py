"""分镜编排：一段已解码的帧 → 若干张宫格图 + 一份时间码清单。

移植自 dsh-video-storyboard/src/storyboard/pipeline.js 的**主链路**（`` + "`pipeline.js:366-465`" + String.raw`），
去掉了缓存 / 下载 / ASR / 续读窗口 / auto 选档决策器。

## 三阶段（一条直线，和原版完全一致）

1. **帧 = 镜头**。真切点切段，积分假切点在真切点之间补，一段一帧。
2. **档位 = 切点密度**。密度高的地方格子小（1/8），长镜头格子大（1/1）。
3. **排布 = 打包**。档位序列喂给 `` + "`pack.solve()`" + String.raw`，按行精确最优，一张装满再开下一张。

没有"每张几格"的参数 —— 张数是排布的结果，不是输入。

## 张数上限（max_images）

原版有两段式收缩（`` + "`pipeline.js:483-516`" + String.raw`），这里照抄：

1. **先压档位**：全部帧逐档加粗（保留时间覆盖）。因为"一张装不下"多数时候不是"帧太多"，
   而是"格子太大" —— 1 档的帧独占整块画布，一张图就只能放它一个。
2. **再减帧**：全压到 1/8 还装不下，才二分找"能装进 cap 的最多帧数"。

先压后减的顺序很重要 —— 反过来会把 5 分钟的片子砍到只剩 1 帧。

## 失败即降级

任何一步失败都只返回 `` + "`ok=False`" + String.raw`，**绝不影响对话主链路**（与 `` + "`session.py`" + String.raw` 的既有口径一致）。
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from config.logger import setup_logging
from core.utils.video.frames import VideoFrame
from core.utils.video.storyboard import manifest as manifest_mod
from core.utils.video.storyboard import pack as pack_mod
from core.utils.video.storyboard import scan as scan_mod
from core.utils.video.storyboard import sheet as sheet_mod
from core.utils.video.storyboard import tiers as tiers_mod

TAG = __name__
logger = setup_logging()

#: 帧数少于这个值就不做切点扫描：同质画面（静止摄像头）上切点会误判。
MIN_FRAMES_FOR_SCAN = 3


@dataclass
class StoryboardResult:
    """一次分镜的产物。"""

    ok: bool
    images: List[str] = field(default_factory=list)
    manifest: str = ""
    stats: Dict[str, object] = field(default_factory=dict)
    error: Optional[str] = None

    @property
    def has_images(self) -> bool:
        return bool(self.images)


def _decode_frames(frames: Sequence[VideoFrame]) -> Tuple[List[object], int]:
    """解码成 BGR ndarray 列表；解码失败的帧计数后跳过。"""
    from core.utils.video import annotator

    images: List[object] = []
    failures = 0
    for frame in frames:
        image = annotator.decode_jpeg(frame.data)
        if image is None:
            failures += 1
            continue
        images.append(image)
    return images, failures


def _segments_with_counts(
    segs: Sequence[dict], cuts: Sequence[dict], start_sec: float
) -> List[dict]:
    """给每一段标上"这段里有几个真切点"，清单要据此写 `cuts N`。"""
    cut_times = sorted(float(c["t"]) for c in cuts)
    out: List[dict] = []
    for seg in segs:
        t_from = float(seg["from"]) - start_sec
        t_to = float(seg["to"]) - start_sec
        inside = sum(1 for t in cut_times if float(seg["from"]) <= t < float(seg["to"]))
        out.append(
            {
                "from": max(0.0, t_from),
                "to": max(0.0, t_to),
                "tier": 0,
                "via": seg.get("via") or "cut",
                "cuts": inside,
                "pick_at": float(seg.get("t") or 0.0) - start_sec,
            }
        )
    return out


def _squeeze_tiers(
    build,
    cap: int,
    pack_opts: Dict[str, object],
) -> Optional[dict]:
    """先把全部帧逐档加粗，看能不能装进 cap 张。装不下返回 None（交给减帧）。"""
    base = build(None)
    if base["plan"]["bins"] <= cap:
        return base
    for bump in range(1, 8):
        bumped = [0 if int(t) == 0 else min(8, int(t) + bump) for t in base["tiers"]]
        plan = pack_mod.solve(bumped, **pack_opts)
        if plan["bins"] <= cap:
            return {"segs": base["segs"], "raw": base["raw"], "tiers": bumped, "plan": plan}
    return None


def build_storyboard(
    frames: Sequence[VideoFrame],
    span: Tuple[int, int],
    fps: int,
    config: Optional[dict] = None,
    output_dir: str = "data/video",
    name: str = "storyboard",
    kind: str = "user",
) -> StoryboardResult:
    """把一段帧渲染成宫格图 + 清单。

    参数::

        frames     段内帧（VideoFrame，timestamp_ms 升序）
        span       该段起止毫秒（清单时间码的相对原点 = span[0]）
        fps        期望帧率（只用于把秒换算成帧号；实际以帧时间戳为准）
        config     video.multimodal 配置节
        output_dir 图片输出目录
        name       文件名前缀（如 user_round1）
        kind       "user" / "tts"，写进清单
    """
    started = time.monotonic()
    config = dict(config or {})
    started_ok = False
    result = StoryboardResult(ok=False)
    try:
        if not frames:
            result.error = "没有视频帧"
            return result

        images_bgr, decode_failures = _decode_frames(frames)
        if not images_bgr:
            result.error = "所有帧都解码失败"
            return result

        # 帧时间戳都相对段起点换算成秒（分镜算法全程按秒）
        start_ms = int(span[0]) if span else int(frames[0].timestamp_ms)
        end_ms = int(span[1]) if span and int(span[1]) > start_ms else int(frames[-1].timestamp_ms)
        kept_frames = [f for f in frames if f.data][: len(images_bgr)]
        times_sec = [max(0.0, (int(f.timestamp_ms) - start_ms) / 1000.0) for f in kept_frames]
        duration = max(0.001, (end_ms - start_ms) / 1000.0)
        rate = float(fps) if (fps and fps > 0) else 10.0
        if len(times_sec) > 1 and times_sec[-1] > times_sec[0]:
            # 用实际帧间隔反推帧率：设备推流帧率往往与配置不符，切点阈值按真实帧率算才准
            rate = max(1.0, (len(times_sec) - 1) / (times_sec[-1] - times_sec[0]))

        strategy = str(config.get("strategy") or "compact")
        strategy_key = tiers_mod.resolve_strategy(strategy)
        bin_cost = tiers_mod.BIN_COST.get(strategy_key, 1.02)
        budget = int(config.get("budget") or tiers_mod.DEFAULT_BUDGET)
        max_side = int(config.get("max_canvas_side") or 800)
        max_images = max(0, int(config.get("max_images") or 0))
        cut_floor = config.get("cut_floor")
        want_integral = not tiers_mod.STRATEGIES.get(strategy_key, {}).get("no_integral", False)
        # 固定机位片段常常一个切点都没有，只出 1 格等于"整段只看一个瞬间"；
        # 这里补足到 min_frames 帧（与 JS 原版 board.js 的默认值 4 一致）。
        min_frames = int(config.get("min_frames", tiers_mod.DEFAULT_MIN_FRAMES) or 0)
        integral_seconds = float(config.get("integral_seconds") or 6.0)

        # 画布比例：取第一帧的画面比例（同一段内设备推流分辨率不变）
        first = images_bgr[0]
        aspect = (first.shape[1] / first.shape[0]) if first.shape[0] else 16 / 9
        canvas = tiers_mod.fit_canvas(aspect, max_side=max_side, budget=budget)

        cuts: List[dict] = []
        marks: List[float] = []
        level_curve = None
        with_count = len(images_bgr)
        if with_count < MIN_FRAMES_FOR_SCAN:
            # 帧太少：直接单帧一张图，不做切点扫描（同质画面上切点会误判）
            segs = [{"from": 0.0, "to": duration, "t": duration / 2, "cut": False, "via": "start"}]
            raw_tiers = [1]
        else:
            scan_result = scan_mod.scan_frames(
                images_bgr,
                fps=rate,
                start_sec=0.0,
                score_mode=str(config.get("score_mode") or "mc"),
                threshold=config.get("threshold") or "auto",
                min_gap=float(config.get("min_gap") or 0.35),
                min_cut_score=(float(cut_floor) if cut_floor not in (None, "", 0) else None),
                duration=duration,
            )
            cuts = list(scan_result["cuts"])
            abs_cuts = [float(c["t"]) for c in cuts]
            level_curve = tiers_mod.level_curve(
                duration=duration,
                fps=rate,
                cuts=abs_cuts,
                time_normalize=bool(config.get("time_normalize", True)),
            )
            if want_integral and scan_result.get("stats"):
                marks = tiers_mod.integral_marks(
                    duration=duration,
                    series=scan_result["stats"],
                    cuts=abs_cuts,
                    start=0.0,
                    equiv_seconds=integral_seconds,
                    fps=rate,
                    time_normalize=bool(config.get("time_normalize", True)),
                )
            segs = tiers_mod.frames_from_bounds(
                duration=duration, cuts=abs_cuts, marks=marks, max_frames=0, start=0.0
            )
            if min_frames > 1:
                segs = tiers_mod.ensure_min_frames(segs, min(24, min_frames))
            base_tiers = [tiers_mod.level_at(level_curve, float(s["t"])) for s in segs]
            raw_tiers = tiers_mod.apply_mark_boost(base_tiers, segs)

        def build(max_frames: Optional[int]):
            if max_frames is not None:
                # 减帧：按 maxFrames 合并最短段后，**档位必须按新段的时刻重新取**，
                # 不能按数组下标去套旧序列 —— 段一合并，下标就与时刻对不上了。
                local_segs = tiers_mod.frames_from_bounds(
                    duration=duration,
                    cuts=[float(c["t"]) for c in cuts],
                    marks=[float(m) for m in marks],
                    max_frames=max_frames,
                    start=0.0,
                )
                level_curve_obj = level_curve
                if level_curve_obj is not None:
                    base = [tiers_mod.level_at(level_curve_obj, float(s["t"])) for s in local_segs]
                else:
                    base = [1 for _ in local_segs]
                local_raw = tiers_mod.apply_mark_boost(base, local_segs)
            else:
                local_segs = segs
                local_raw = raw_tiers
            tier_list = tiers_mod.apply_strategy(local_raw, strategy_key)
            plan = pack_mod.solve(
                tier_list,
                bin_cost=bin_cost,
                fill_rows=True,
                grow=pack_mod.DEFAULT_GROW,
                stretch=pack_mod.DEFAULT_STRETCH,
            )
            return {"segs": local_segs, "raw": local_raw, "tiers": tier_list, "plan": plan}

        pack_opts = {
            "bin_cost": bin_cost,
            "fill_rows": True,
            "grow": pack_mod.DEFAULT_GROW,
            "stretch": pack_mod.DEFAULT_STRETCH,
        }
        capped = False
        built = _squeeze_tiers(build, max_images, pack_opts) if max_images else build(None)
        if built is None and max_images:
            # 全压到 1/8 还装不下：二分找"能装进 cap 的最多帧数"
            lo, hi = 1, len(segs)
            best = None
            while lo <= hi:
                mid = (lo + hi) // 2
                candidate = build(mid)
                squeezed = _squeeze_tiers(lambda _cap, c=candidate: c, max_images, pack_opts)
                if squeezed is not None:
                    if best is None or len(squeezed["segs"]) > len(best["segs"]):
                        best = squeezed
                    lo = mid + 1
                else:
                    hi = mid - 1
            built = best or build(None)
            capped = True
        if built is None:
            built = build(None)
        if max_images and built["plan"]["bins"] > max_images:
            capped = True

        segs_final = built["segs"]
        plan = built["plan"]

        # ---- 逐格取帧 + 拼图
        os.makedirs(output_dir, exist_ok=True)
        image_infos: List[Dict[str, object]] = []
        cell_infos: List[dict] = []
        bins = int(plan["bins"])
        for bin_index in range(bins):
            rects = pack_mod.to_rects(plan["cells"], canvas["width"], canvas["height"], bin_index=bin_index)
            if not rects:
                continue
            payload: List[Optional[object]] = []
            for rect in rects:
                seq = int(rect.get("seq") or 0)
                seg = segs_final[seq] if seq < len(segs_final) else None
                pick_sec = float(seg["t"]) if seg else 0.0
                idx = _nearest_frame_index(times_sec, pick_sec)
                src = images_bgr[idx] if idx is not None else None
                if src is None:
                    payload.append(None)
                else:
                    payload.append(sheet_mod.cover_resize(src, int(rect["pw"]), int(rect["ph"])))
            composed = sheet_mod.compose_packed(
                payload, rects, int(canvas["width"]), int(canvas["height"]), burn="index"
            )
            encoded = sheet_mod.encode_png(composed, compression=int(config.get("png_compression", 3)))
            if encoded is None:
                logger.bind(tag=TAG).warning("[storyboard] PNG 编码失败，跳过该张")
                continue
            path = os.path.join(output_dir, "%s_sheet%d.png" % (name, bin_index + 1))
            with open(path, "wb") as handle:
                handle.write(encoded)
            image_infos.append(
                {
                    "path": path,
                    "width": int(canvas["width"]),
                    "height": int(canvas["height"]),
                    "cells": len(rects),
                    "tokens": tiers_mod.image_tokens(int(canvas["width"]), int(canvas["height"])),
                }
            )

        # 清单：每格一条
        annotated = _segments_with_counts(segs_final, cuts, 0.0)
        for i, seg in enumerate(annotated):
            tier = int(built["tiers"][i]) if i < len(built["tiers"]) else 1
            cell_infos.append(
                {
                    "index": i + 1,
                    "from": seg["from"],
                    "to": seg["to"],
                    "tier": tier,
                    "via": seg["via"],
                    "cuts": seg["cuts"],
                }
            )

        tier_hist: Dict[int, int] = {}
        for t in built["tiers"]:
            tier_hist[int(t)] = tier_hist.get(int(t), 0) + 1
        strategy_meta = tiers_mod.STRATEGIES.get(strategy_key, {})
        plan_info = {
            "strategy": strategy_key,
            "note": strategy_meta.get("note", ""),
            "tiers": tier_hist,
            "canvas": {"width": int(canvas["width"]), "height": int(canvas["height"])},
            "fill": float(plan["fill"]),
            "capped": bool(capped),
        }
        text = manifest_mod.format_manifest(
            kind=kind,
            span=(start_ms, end_ms),
            frames=cell_infos,
            images=image_infos,
            plan=plan_info,
            cuts=cuts,
            duration=duration,
            max_cells=int(config.get("max_cells") or 0),
        )

        result.ok = True
        result.images = [img["path"] for img in image_infos]
        result.manifest = text
        result.stats = {
            "frames": len(images_bgr),
            "decode_failures": decode_failures,
            "cuts": len(cuts),
            "sheets": len(image_infos),
            "cells": len(cell_infos),
            "tiers": tier_hist,
            "fill": round(float(plan["fill"]), 4),
            "tokens_est": sum(int(i["tokens"]) for i in image_infos),
            "fps": round(rate, 3),
            "duration_sec": round(duration, 3),
            "strategy": strategy_key,
            "capped": bool(capped),
            "elapsed_ms": int((time.monotonic() - started) * 1000),
        }
        started_ok = True
        return result
    except Exception as exc:  # noqa: BLE001 - 分镜失败绝不影响对话
        logger.bind(tag=TAG).error(f"[storyboard] 生成分镜失败: {exc}")
        result.ok = False
        result.error = str(exc)
        return result
    finally:
        if not started_ok:
            logger.bind(tag=TAG).debug(f"[storyboard] 未产出图片（kind={kind} name={name}）")


def _nearest_frame_index(times: Sequence[float], target: float) -> Optional[int]:
    """在升序时间表里找离 target 最近的帧下标（二分）。"""
    if not times:
        return None
    lo, hi = 0, len(times) - 1
    if target <= times[0]:
        return 0
    if target >= times[hi]:
        return hi
    while lo < hi:
        mid = (lo + hi) // 2
        if times[mid] < target:
            lo = mid + 1
        else:
            hi = mid
    if lo > 0 and abs(times[lo - 1] - target) <= abs(times[lo] - target):
        return lo - 1
    return lo
