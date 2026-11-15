"""切点扫描（scan）的行为测试：合成素材上"该切的切、不该切的不切"。

素材是程序生成的，不依赖任何真实视频文件：

- **硬切**：每 N 帧换一张完全不同的画面 → 必须检出，且数量对得上；
- **匀速运镜**：每帧整体平移一小段 → 不该出切点（运动补偿的意义就在这里）；
- **静态**：整段同一张画面 → 0 个切点；
- **黑边**：上下加黑边的同一内容 → bar_fraction > 0（差分会自动补偿）。
"""
from __future__ import annotations

import numpy as np
import pytest

from core.utils.video.storyboard import scan


def _scene(seed: int, width: int = 320, height: int = 240) -> np.ndarray:
    """一张低对比度、大色块的"场景"（接近真实摄像头画面，不是白噪声）。"""
    rng = np.random.default_rng(seed * 17 + 3)
    base = rng.integers(30, 200, (6, 8, 3), dtype=np.uint8)
    img = np.repeat(np.repeat(base, height // 6 + 1, axis=0), width // 8 + 1, axis=1)
    img = img[:height, :width, :]
    noise = rng.integers(-8, 9, (height, width, 3), dtype=np.int16)
    return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def _wide_scene(seed: int, width: int = 480, height: int = 240) -> np.ndarray:
    """一张更宽的场景，用来"移动取景窗"模拟运镜（避免 np.roll 的环绕接缝）。"""
    return _scene(seed, width=width, height=height)


def _pan_window(wide: np.ndarray, offset: int, width: int = 320) -> np.ndarray:
    """从宽图里取一个移动的取景窗 —— 等价于摄像机匀速平移（内容只是挪位置）。"""
    return np.ascontiguousarray(wide[:, offset : offset + width, :])


def test_hard_cuts_are_detected():
    """每 20 帧硬切一次：150 帧 = 8 个场景 = 7 刀，必须全部检出。"""
    frames = [_scene(index // 20) for index in range(150)]
    result = scan.scan_frames(frames, fps=10, threshold="auto")
    assert result["frames"] == 150
    assert len(result["cuts"]) == 7, "cuts=%d" % len(result["cuts"])
    # 每一刀都落在场景切换点（20 帧 = 2.0 秒）上
    assert [round(c["t"], 1) for c in result["cuts"]] == [2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0]


def test_static_clip_has_no_cuts():
    """整段同一张画面 → 0 个切点（阈值下限兜住"整片不动"的素材）。"""
    still = _scene(42)
    frames = [still.copy() for _ in range(100)]
    result = scan.scan_frames(frames, fps=10, threshold="auto")
    assert result["cuts"] == []


def test_steady_pan_does_not_produce_cuts():
    """匀速运镜：取景窗每帧挪 2px，画面一直在动但没有换镜头 → 不该出切点。

    这正是"运动补偿"存在的理由：内容只是被送到附近，邻域里能找到对应，不算变。
    """
    wide = _wide_scene(7)
    frames = [_pan_window(wide, index * 2) for index in range(80)]
    result = scan.scan_frames(frames, fps=10, threshold="auto")
    assert len(result["cuts"]) == 0, "运镜被误判成 %d 刀" % len(result["cuts"])


def test_frame_to_hsv_matches_reference_formula():
    """HSV 换算：逐元素对照原版公式（H 环形、S 归一、V 取最大）。"""
    rgb = np.array([255, 0, 0, 0, 255, 0, 0, 0, 255, 128, 128, 128], dtype=np.uint8)
    out = scan.frame_to_hsv(rgb)
    assert out[0] == pytest.approx(0.0)      # 纯红 H=0
    assert out[3] == pytest.approx(85.0)     # 纯绿 H=120 -> 120/360*255
    assert out[6] == pytest.approx(170.0)    # 纯蓝 H=240 -> 240/360*255
    assert out[9] == pytest.approx(0.0)      # 灰 H=0
    assert out[10] == pytest.approx(0.0)     # 灰 S=0
    assert list(out[1::3]) == pytest.approx([255.0, 255.0, 255.0, 0.0])
    assert list(out[2::3]) == pytest.approx([255.0, 255.0, 255.0, 128.0])


def test_score_pair_is_zero_for_identical_frames():
    hsv = scan.frame_to_hsv(_scene(1).reshape(-1))
    assert scan.score_pair(hsv, hsv) == pytest.approx(0.0)


def test_score_pair_ignores_hue_of_gray_pixels():
    """近灰像素的色相变化应被饱和度降权掉（否则"画面没变"会被记成切镜）。"""
    gray_a = scan.frame_to_hsv(np.full(27, 128, dtype=np.uint8))
    gray_b = scan.frame_to_hsv(np.array([128, 127, 128] * 9, dtype=np.uint8))
    assert scan.score_pair(gray_a, gray_b) < 1.0


def test_bar_fraction_detects_letterbox():
    """上下各 5 行一直是黑的 → 黑边占比约 10/36。"""
    row_v = [0.0] * 5 + [100.0] * 26 + [0.0] * 5
    row_v_max = [0.0] * 5 + [200.0] * 26 + [0.0] * 5
    frac = scan.bar_fraction(row_v, row_v_max, frames=10)
    assert frac == pytest.approx(10 / 36, abs=0.01)


def test_bar_fraction_ignores_dark_scene():
    """整帧都黑（片尾黑场）不算黑边 —— 否则补偿会把分母除到 0。"""
    row_v = [0.0] * 36
    row_v_max = [0.0] * 36
    assert scan.bar_fraction(row_v, row_v_max, frames=10) == 0.0


def test_auto_threshold_respects_floor():
    """全片 0 分时阈值不会掉到 floor 以下。"""
    assert scan.auto_threshold([0.0] * 100, duration=10, floor=12) == 12


def test_auto_threshold_breaks_ties_downward():
    """分位点正好落在"刀带分数"上时，判据(严格大于)会把整批刀挡掉 —— 必须退一步。"""
    scores = [40.0] * 33 + [2.0] * 67
    assert scan.auto_threshold(scores, duration=10, floor=12) < 40


def test_cut_budget_scales_with_duration():
    """30 秒片子的预算 = min(帧数 25%, 30s/0.5s gap) —— gap 由时长推出来，短片粒度更细。"""
    budget = scan.cut_budget([0.0] * 300, duration=30)
    assert budget["gap"] == pytest.approx(0.5)      # max(0.5, 30/60) = 0.5
    assert budget["target"] == pytest.approx(60.0)  # min(300*0.25, 30/0.5)''',
    assert budget["total"] == 30.0


def test_decide_cuts_on_empty_stats():
    assert scan.decide_cuts([], threshold="auto")["cuts"] == []


def test_normalize_scores_keeps_raw_for_threshold():
    """归一化后的分数要保留 raw：阈值必须在**原始刻度**上算。"""
    stats = [{"t": 0.1, "score": 20.0}]
    means = [10.0, 10.0]      # 暗场 -> gain = 160/40 = 4（被 GAIN_MAX=3 夹住）
    out = scan.normalize_scores(stats, means, bar_frac=0.0)
    assert out[0]["raw"] == 20.0
    assert out[0]["score"] > 20.0


def test_scan_frames_returns_expected_shape():
    frames = [_scene(index // 10) for index in range(50)]
    result = scan.scan_frames(frames, fps=10, threshold="auto")
    for key in ("cuts", "stats", "frames", "threshold", "degraded", "summary", "means", "bars"):
        assert key in result
    assert result["frames"] == 50
    assert len(result["stats"]) == 49      # 首帧没有"前一帧"
    assert len(result["means"]) == 50
