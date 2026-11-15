"""分镜与 JS 原版的**跨实现对拍**（真实视频，需要 ffmpeg 与 cv2）。

这一层防的是"悄悄漂移"：`pack`/`tiers` 的纯函数已由金样例锁死，但 `scan` 的解码路径不同
（原版 ffmpeg rawvideo，这里 OpenCV）。真实视频上两边的**切点数**应当一致或非常接近。

原版需要 Node + dsh-video-storyboard 在场，所以这条测试默认 **skip**；
要跑就设 `` + "`RUN_STORYBOARD_PARITY=1`" + String.raw` 并给出视频路径 `` + "`STORYBOARD_PARITY_VIDEO`" + String.raw`。
"""
from __future__ import annotations

import os
import subprocess

import pytest

from core.utils.video.storyboard import tiers

VIDEO = os.environ.get("STORYBOARD_PARITY_VIDEO")
DSS = os.environ.get("DSH_STORYBOARD_DIR", os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "..", "..", "dsh-video-storyboard"))
ENABLED = os.environ.get("RUN_STORYBOARD_PARITY") == "1"

pytestmark = pytest.mark.skipif(
    not (ENABLED and VIDEO and os.path.exists(VIDEO)),
    reason="对拍需要 RUN_STORYBOARD_PARITY=1 + STORYBOARD_PARITY_VIDEO=<mp4>",
)


def _decode_frames(path):
    import cv2

    from core.utils.video.frames import VideoFrame

    cap = cv2.VideoCapture(path)
    frames = []
    index = 0
    while True:
        ok, image = cap.read()
        if not ok:
            break
        ok2, buf = cv2.imencode(".jpg", image)
        if ok2:
            frames.append(VideoFrame(data=buf.tobytes(), timestamp_ms=index * 100))
        index += 1
    cap.release()
    return frames


def test_cut_count_matches_js_on_real_video(tmp_path):
    """同一段视频：Python 的切点数与 JS 原版一致（或最多差 1 刀）。"""
    from core.utils.video.storyboard import build_storyboard

    frames = _decode_frames(VIDEO)
    assert frames, "视频解不出帧"
    result = build_storyboard(
        frames,
        span=(0, len(frames) * 100),
        fps=10,
        config={"strategy": "compact", "max_images": 2},
        output_dir=str(tmp_path),
    )
    assert result.ok, result.error
    py_cuts = result.stats["cuts"]

    manifest = tmp_path / "js.json"
    proc = subprocess.run(
        [
            "node", os.path.join(DSS, "bin", "storyboard.mjs"), VIDEO,
            "--out", str(tmp_path / "js.png"),
            "--manifest", str(manifest),
        ],
        capture_output=True, timeout=600, cwd=DSS,
    )
    # Windows 控制台默认 GBK，Node 输出里有 UTF-8 字符会炸解码 —— 只解 err 的最后一段用于报错
    assert proc.returncode == 0, (proc.stderr or b"")[-2000:].decode("utf-8", "replace")

    import json

    with open(manifest, encoding="utf-8") as handle:
        js = json.load(handle)
    js_cuts = len(js.get("cuts") or [])
    # 解码器不同（ffmpeg vs OpenCV），允许 1 刀的差异；再大就说明口径没对齐
    assert abs(py_cuts - js_cuts) <= 1, "Python=%d JS=%d 切点数差异过大" % (py_cuts, js_cuts)


def test_tier_histogram_matches_js_on_real_video(tmp_path):
    """档位直方图（格子大小的分布）与 JS 原版一致。"""
    from core.utils.video.storyboard import build_storyboard

    frames = _decode_frames(VIDEO)
    result = build_storyboard(
        frames,
        span=(0, len(frames) * 100),
        fps=10,
        config={"strategy": "compact", "max_images": 2},
        output_dir=str(tmp_path),
    )
    assert result.ok
    py_hist = {int(k): int(v) for k, v in (result.stats.get("tiers") or {}).items()}

    manifest = tmp_path / "js2.json"
    proc = subprocess.run(
        [
            "node", os.path.join(DSS, "bin", "storyboard.mjs"), VIDEO,
            "--out", str(tmp_path / "js2.png"),
            "--manifest", str(manifest),
        ],
        capture_output=True, timeout=600, cwd=DSS,
    )
    assert proc.returncode == 0, (proc.stderr or b"")[-2000:].decode("utf-8", "replace")
    import json

    with open(manifest, encoding="utf-8") as handle:
        js = json.load(handle)
    # 原版把格子挂在 sheets[].cells 下（顶层没有 cells），字段名是 tier 不是 k
    js_hist = {}
    for sheet in js.get("sheets") or []:
        for cell in sheet.get("cells") or []:
            tier = int(cell.get("tier") or 0)
            if tier:
                js_hist[tier] = js_hist.get(tier, 0) + 1
    assert py_hist == js_hist, "档位分布不一致 Python=%s JS=%s" % (py_hist, js_hist)


def test_canvas_matches_js_geometry(tmp_path):
    """画布尺寸与 JS 原版一致（同一套 fitCanvas 口径）。"""
    from core.utils.video.storyboard import build_storyboard

    frames = _decode_frames(VIDEO)
    result = build_storyboard(
        frames,
        span=(0, len(frames) * 100),
        fps=10,
        config={"strategy": "compact", "max_images": 2},
        output_dir=str(tmp_path),
    )
    assert result.ok
    # 画布由源画面比例决定（16:9 -> 798x443；其它比例另算），
    # 断言"报的 token 数就是按画布尺寸算出来的那一个"，而不是写死一个数。
    tokens = int(result.stats["tokens_est"])
    assert tokens > 0
    # 与 JS 原版的画布一致：读 manifest 里的 plan.canvas 比一比
    manifest = tmp_path / "js3.json"
    proc = subprocess.run(
        [
            "node", os.path.join(DSS, "bin", "storyboard.mjs"), VIDEO,
            "--out", str(tmp_path / "js3.png"),
            "--manifest", str(manifest),
        ],
        capture_output=True, timeout=600, cwd=DSS,
    )
    assert proc.returncode == 0, (proc.stderr or b"")[-2000:].decode("utf-8", "replace")
    import json

    with open(manifest, encoding="utf-8") as handle:
        js = json.load(handle)
    js_canvas = (js.get("plan") or {}).get("canvas") or {}
    assert js_canvas, "原版 manifest 里没有 plan.canvas"
    assert tokens == tiers.image_tokens(
        int(js_canvas["width"]), int(js_canvas["height"])
    ), "报的 token 数必须等于按原版画布尺寸算出来的数"
