"""清单：把分镜结果渲染成"给模型看的、带时间码的文本"。

移植自 dsh-video-storyboard/src/storyboard/format.js 的 formatManifest **骨架**。

## 为什么清单比图还重要

模型看图能说出"画面上有个人"，但说不出"这是第 3 秒"。清单给出 `cell 7 = 00:12.00-00:12.27`，
于是"第 12 秒发生了什么"变成可回答的问题 —— 这是整套方法区别于"逐帧抽图"的地方。

## 输出形态（与原版一致，便于模型沿用同一套读法）::

    <storyboard kind="user" span="18.40" frames="21" images="1" image="798x443"
                strategy="compact" cuts="29 (avg 0.6s)" tokens_est="233">
    plan: strategy=compact (每帧尺寸降一档) · tiers 1/2x5 1/4x1 · canvas=798x443 · fill=97.4%
    cell 1 = 00:00.00-00:02.00  k=2
    cell 7 = 00:12.00-00:12.27  k=6  cuts 1
    cell 21 = 00:17.60-00:18.40  k=8

## 刻意不做（原版有、这里没有）

- **每格台词**：ASR 文本已经作为独立文本块发给模型了，清单里再抄一遍是白钱；
- **音频条带**（addAudioStrip）：设备推流段本来就无声，而且它会显著抬高图高、增加 token；
- **token 计价的运行时决策**：这里只**报数**（tokens_est），不参与选档；
- **窗口续读 / 证据段 / badges 提示**：那是交互式 CLI 工具才需要的。
"""
from __future__ import annotations

from typing import Dict, List, Sequence


def clock(seconds: float) -> str:
    """秒 → `MM:SS.ss`（与原版 sheet.js 的 clock 同格式）。"""
    s = max(0.0, float(seconds or 0.0))
    minutes = int(s // 60)
    rest = s - minutes * 60
    # 用截断而不是四舍五入：59.999 显示成 60.00 会让时间码倒退
    whole = int(rest)
    hundredths = int(round((rest - whole) * 100))
    if hundredths >= 100:
        hundredths = 99
    return "%02d:%02d.%02d" % (minutes, whole, hundredths)


def format_plan_line(plan: Dict[str, object]) -> str:
    """一行排布摘要：策略、档位直方图、画布、占用率。"""
    parts: List[str] = []
    strategy = plan.get("strategy")
    note = plan.get("note") or ""
    if strategy:
        parts.append("strategy=%s (%s)" % (strategy, note) if note else "strategy=%s" % strategy)
    tiers = plan.get("tiers") or {}
    if tiers:
        items = sorted(((int(k), int(v)) for k, v in tiers.items()), key=lambda kv: kv[0])
        parts.append("tiers " + " ".join("1/%dx%d" % (k, v) for k, v in items))
    canvas = plan.get("canvas") or {}
    if canvas:
        parts.append("canvas=%sx%s" % (canvas.get("width"), canvas.get("height")))
    fill = plan.get("fill")
    if fill is not None:
        parts.append("fill=%.1f%%" % (float(fill) * 100))
    if plan.get("capped"):
        parts.append("capped=max_images")
    return "plan: " + " · ".join(parts) if parts else ""


def format_manifest(
    kind: str,
    span: Sequence[int],
    frames: Sequence[dict],
    images: Sequence[Dict[str, object]],
    plan: Dict[str, object],
    cuts: Sequence[dict] = (),
    duration: float = 0.0,
    max_cells: int = 0,
) -> str:
    """渲染清单。

    kind：`user`（用户说话段）/ `tts`（小智输出段）。
    span：该段在**视频时间轴**上的起止毫秒，用于把格子的相对秒数换算成段内时间码。
    frames：每格一项，形如 `{"index": 1, "from": 0.0, "to": 2.0, "tier": 2, "via": "cut", "cuts": 0}`（秒，相对段起点）。
    images：每张图一项，形如 `{"path": ..., "width": 798, "height": 443, "cells": 21, "tokens": 233}`。
    plan：`{"strategy", "note", "tiers", "canvas", "fill", "capped"}`。
    """
    start_ms = int(span[0]) if span else 0
    end_ms = int(span[1]) if span else 0
    if end_ms > start_ms:
        span_sec = max(0.0, (end_ms - start_ms) / 1000.0)
    else:
        span_sec = float(duration or 0.0)

    sizes = sorted({"%sx%s" % (img.get("width"), img.get("height")) for img in images})
    size_text = " / ".join(sizes) if sizes else "none"
    tokens = sum(int(img.get("tokens") or 0) for img in images)
    cut_count = len(cuts or ())
    avg_shot = (span_sec / cut_count) if cut_count else 0.0

    head = '<storyboard kind="%s" span="%.2f" frames="%d" images="%d" image="%s" strategy="%s"' % (
        kind, span_sec, len(frames), len(images), size_text, plan.get("strategy"),
    )
    if cut_count:
        head += ' cuts="%d (avg %.1fs)"' % (cut_count, avg_shot)
    head += ' tokens_est="%d">' % tokens
    lines: List[str] = [head]

    plan_line = format_plan_line(plan)
    if plan_line:
        lines.append(plan_line)

    emitted = 0
    for cell in frames:
        if max_cells and emitted >= max_cells:
            lines.append(
                "... %d more cells omitted (max_cells=%d); raise video.multimodal.max_cells to list them all"
                % (len(frames) - emitted, max_cells)
            )
            break
        emitted += 1
        t_from = float(cell.get("from") or 0.0)
        t_to = float(cell.get("to") or 0.0)
        tier = int(cell.get("tier") or 1)
        via = cell.get("via") or "cut"
        suffix = ""
        if via == "mark":
            suffix = "  (integral sample: no badge number on the image)"
        elif int(cell.get("cuts") or 0) > 0:
            suffix = "  cuts %d" % int(cell.get("cuts"))
        lines.append("cell %s = %s-%s  k=%d%s" % (cell.get("index"), clock(t_from), clock(t_to), tier, suffix))
    return "\n".join(lines)
