"""分镜（storyboard）：把一段视频降维成「宫格图 + 时间码清单」，让**普通视觉模型**也能"看"视频。

算法移植自 `dsh-video-storyboard` 插件（Apache-2.0），只取了与"读一段视频"有关的纯计算部分。

## 为什么需要它

服务端原本把视频**原样**以 `video_url`（base64 内联）发给供应商。那条路只有"支持视频的网关"能吃；
普通视觉模型（GPT-4o / Qwen-VL / GLM-4V / 本地 vLLM）接 `video_url` 会报错或直接忽略，
而逐帧抽图在 10fps、几十秒的片段上会把 token 直接打爆。

这套方法给出的折中：**一帧 = 一个镜头**，格子大小 = 那个位置的切点密度（1/1 … 1/8），
按行打包进尽量少的画布，再配一份 `cell N = 00:12.00-00:12.27` 的时间码清单。
一条 30 秒 / 10fps 的片段通常压成 **1-2 张图**，而不是 300 张。

## 模块分工（依赖是单向的，别打环）::

    scan.py      逐帧画面差异 → 切点 + 逐帧分数（吃已解码的帧）
    tiers.py     切点密度 → 档位 1..8；画布尺寸；图片 token；积分采样点
    pack.py      档位序列 → 归一化矩形（按行精确最优 DP）
    sheet.py     矩形 + 帧 → RGB 画布（点阵编号）+ cover 缩放 + PNG 编码
    manifest.py  结果 → 给模型看的带时间码文本
    compose.py   把以上串起来，产 PNG 文件与清单

## 用法

    from core.utils.video.storyboard import build_storyboard
    result = build_storyboard(frames, span=(t0, t1), fps=10, config=cfg, output_dir="data/video")
    if result.ok:
        ... result.images, result.manifest, result.stats

`build_storyboard` 永不抛异常：失败只返回 `ok=False`，由调用方降级（不影响对话主链路）。
"""
from __future__ import annotations

from core.utils.video.storyboard.compose import StoryboardResult, build_storyboard
from core.utils.video.storyboard.manifest import clock, format_manifest

__all__ = [
    "StoryboardResult",
    "build_storyboard",
    "clock",
    "format_manifest",
]
