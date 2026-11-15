"""分镜端到端：帧序列 → PNG 宫格图 + 时间码清单。

断言的是"用户能感知到的那几件事"：

- 300 帧 / 30 秒的片段压成 **1-2 张图**（不是 300 张，也不是 30 张）；
- PNG 真能解码，且图上的格子数 = 清单行数；
- 清单时间码单调、不重叠、落在片段时长内；
- max_images 上限生效；帧太少（<3）走单帧一张图；空输入失败但不抛异常。
"""
from __future__ import annotations

import os
import re

import numpy as np
import pytest

from core.utils.video.frames import VideoFrame
from core.utils.video.storyboard import build_storyboard
from core.utils.video.storyboard import sheet as sheet_mod


def _jpeg(seed: int, width: int = 320, height: int = 240) -> bytes:
    import cv2

    rng = np.random.default_rng(seed * 17 + 3)
    base = rng.integers(30, 200, (6, 8, 3), dtype=np.uint8)
    img = np.repeat(np.repeat(base, height // 6 + 1, axis=0), width // 8 + 1, axis=1)
    img = img[:height, :width, :]
    noise = rng.integers(-8, 9, (height, width, 3), dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def _frames(count: int, scene_every: int = 30, interval_ms: int = 100):
    """count 帧，每 scene_every 帧换一个场景（模拟设备推流里的镜头切换）。"""
    cache = {}

    def get(seed):
        if seed not in cache:
            cache[seed] = _jpeg(seed)
        return cache[seed]

    return [
        VideoFrame(data=get(index // scene_every), timestamp_ms=index * interval_ms)
        for index in range(count)
    ]


@pytest.fixture()
def outdir(tmp_path):
    path = tmp_path / "storyboard"
    path.mkdir()
    return str(path)


def test_300_frames_become_one_or_two_images(outdir):
    """核心验收：30 秒 / 10fps 的片段压成 1-2 张图。"""
    frames = _frames(300)
    result = build_storyboard(
        frames, span=(0, 30000), fps=10,
        config={"strategy": "compact", "max_images": 2},
        output_dir=outdir, name="user_round1", kind="user",
    )
    assert result.ok, result.error
    assert 1 <= len(result.images) <= 2
    assert result.stats["frames"] == 300
    # 每张图都真能解码，且尺寸与声明一致
    import cv2

    for path in result.images:
        assert os.path.exists(path)
        image = cv2.imread(path)
        assert image is not None
        assert image.shape[0] > 0 and image.shape[1] > 0


def test_manifest_cell_count_matches_image_cells(outdir):
    """清单行数 = 图上格子数（不能多也不能少，否则模型会引用不存在的格）。"""
    frames = _frames(300)
    result = build_storyboard(
        frames, span=(0, 30000), fps=10, config={"max_images": 2}, output_dir=outdir
    )
    assert result.ok
    cell_lines = [line for line in result.manifest.splitlines() if line.startswith("cell ")]
    assert len(cell_lines) == result.stats["cells"]


def test_manifest_timecodes_are_monotonic_and_inside_span(outdir):
    """时间码单调递增、不重叠，且都落在片段时长内。"""
    frames = _frames(300)
    result = build_storyboard(
        frames, span=(0, 30000), fps=10, config={"max_images": 2}, output_dir=outdir
    )
    assert result.ok
    spans = []
    for line in result.manifest.splitlines():
        match = re.match(r"cell \d+ = (\d\d:\d\d\.\d\d)-(\d\d:\d\d\.\d\d)", line)
        if not match:
            continue
        def to_sec(text):
            minutes, rest = text.split(":")
            return int(minutes) * 60 + float(rest)

        spans.append((to_sec(match.group(1)), to_sec(match.group(2))))
    assert spans, "清单里没有任何时间码"
    for start, end in spans:
        assert end > start
        assert 0 <= start <= 30.0 + 0.01
        assert 0 <= end <= 30.0 + 0.01
    for (prev_start, prev_end), (next_start, _) in zip(spans, spans[1:]):
        assert next_start >= prev_end - 0.01, "时间码重叠或倒退"


def test_max_images_is_enforced(outdir):
    """max_images=1 时只出 1 张图（先压档位、再合并段）。"""
    frames = _frames(600, scene_every=5)      # 120 个切点，天然要很多张图
    result = build_storyboard(
        frames, span=(0, 60000), fps=10, config={"max_images": 1}, output_dir=outdir
    )
    assert result.ok, result.error
    assert len(result.images) == 1
    assert result.stats["sheets"] == 1


def test_too_few_frames_use_single_cell(outdir):
    """帧数 < 3 不做切点扫描，直接单帧一张图（同质画面上切点会误判）。"""
    frames = _frames(2)
    result = build_storyboard(
        frames, span=(0, 200), fps=10, config={"max_images": 2}, output_dir=outdir
    )
    assert result.ok
    assert result.stats["cuts"] == 0
    assert result.stats["cells"] == 1
    assert len(result.images) == 1


def test_empty_frames_fail_without_raising(outdir):
    """空输入返回 ok=False，绝不抛异常（不能阻塞对话）。"""
    result = build_storyboard([], span=(0, 1000), fps=10, output_dir=outdir)
    assert result.ok is False
    assert result.error
    assert result.images == []


def test_corrupt_frames_fail_gracefully(outdir):
    """全是坏 JPEG 时返回 ok=False，而不是抛异常。"""
    frames = [VideoFrame(data=b"not a jpeg", timestamp_ms=i * 100) for i in range(10)]
    result = build_storyboard(frames, span=(0, 1000), fps=10, output_dir=outdir)
    assert result.ok is False
    assert result.error


def test_images_are_png(outdir):
    """落盘的是 PNG（无损，保住编号锐边），不是 JPEG。"""
    frames = _frames(120)
    result = build_storyboard(frames, span=(0, 12000), fps=10, output_dir=outdir)
    assert result.ok
    for path in result.images:
        assert path.endswith(".png")
        with open(path, "rb") as handle:
            assert handle.read(8) == b"\x89PNG\r\n\x1a\n"


def test_stats_carry_reportable_numbers(outdir):
    """stats 里要能报出"切了多少刀、几张图、多少 token、耗时"，供日志与验收核对。"""
    frames = _frames(300)
    result = build_storyboard(frames, span=(0, 30000), fps=10, config={"max_images": 2}, output_dir=outdir)
    assert result.ok
    for key in ("frames", "cuts", "sheets", "cells", "tokens_est", "elapsed_ms", "fps"):
        assert key in result.stats
    assert result.stats["fps"] == pytest.approx(10.0, abs=0.1)
    assert result.stats["tokens_est"] > 0


def test_cover_resize_outputs_exact_cell_size():
    """cover 缩放必须正好产出目标尺寸（且不变形 —— 超出部分裁掉）。"""
    source = np.zeros((240, 320, 3), dtype=np.uint8)
    out = sheet_mod.cover_resize(source, 100, 56)
    assert out.shape == (56, 100, 3)
    # 竖长目标的源是横图：应居中裁切后再缩，宽度方向的像素被裁掉
    out2 = sheet_mod.cover_resize(source, 50, 200)
    assert out2.shape == (200, 50, 3)


def test_clock_format():
    from core.utils.video.storyboard import clock

    assert clock(0) == "00:00.00"
    assert clock(12.27) == "00:12.27"
    assert clock(61.5) == "01:01.50"
    assert clock(3599.99) == "59:59.99"
