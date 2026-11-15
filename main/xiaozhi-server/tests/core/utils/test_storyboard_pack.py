"""排布（pack）与档位（tiers）的**金样例对拍**。

金样例的数字来自 dsh-video-storyboard 原版 JS 实跑结果（`` + "`node -e "...pack.solve(c)"`" + String.raw`）。
两边必须逐值一致 —— 一旦漂移，切点/档位/张数就全对不上了，而那种漂移肉眼极难发现。
"""
from __future__ import annotations

import pytest

from core.utils.video.storyboard import pack, tiers


#: (档位序列, bins, fill, area) —— 原版 JS 同一组输入的真实输出
#: 取法：node -e "import('./src/storyboard/pack.js').then(p => p.solve([...]))"
PACK_GOLDEN = [
    ([2, 2], 1, 0.5, 0.5),
    ([2, 4, 6, 8], 1, 0.421519, 0.421519),
    ([1], 1, 1.0, 1.0),
    ([8, 8, 8, 8, 8, 8, 8, 8], 1, 0.163265, 0.163265),
    ([3, 3, 3, 3, 3, 3], 1, 0.75, 0.75),
]


@pytest.mark.parametrize("tier_seq,bins,fill,area", PACK_GOLDEN)
def test_solve_matches_js_golden(tier_seq, bins, fill, area):
    """同样的档位序列 → 同样的张数 / 占用率 / 面积。"""
    result = pack.solve(tier_seq)
    assert result["bins"] == bins
    assert result["fill"] == pytest.approx(fill, abs=1e-4)
    assert result["area"] == pytest.approx(area, abs=1e-4)


def test_solve_cells_cover_every_tier_in_order():
    """格子数 = 档位数，且**时序一格不动**（第 i 格放第 i 帧）。"""
    seq = [2, 3, 4, 5, 6, 7, 8, 1]
    result = pack.solve(seq)
    assert len(result["cells"]) == len(seq)
    assert [c["t"] for c in result["cells"]] == seq
    assert [c["seq"] for c in result["cells"]] == list(range(len(seq)))


def test_solve_prefers_fewer_bins_when_fill_equal():
    """两张 100% 与一张并排两个 1/2：必须选后者（binCost 的作用）。"""
    result = pack.solve([2, 2])
    assert result["bins"] == 1


def test_solve_empty_returns_zero():
    assert pack.solve([]) == {"bins": 0, "fill": 0.0, "cells": [], "area": 0.0}


def test_bounds_respect_tier_rules():
    """k=1 只许缩到一半；k=2 只许缩小；k>=3 可在相邻档之间连续取值。"""
    assert pack.bounds(1) == [pack.UNIT / 2, pack.UNIT]
    assert pack.bounds(2) == [pack.UNIT / 3, pack.UNIT / 2]
    assert pack.bounds(4) == [pack.UNIT / 5, pack.UNIT / 3]


def test_to_rects_indexes_globally_across_sheets():
    """编号跨张连续：第 2 张接着第 1 张数，不从头开始。"""
    seq = [1] * 12
    result = pack.solve(seq)
    assert result["bins"] >= 2
    first = pack.to_rects(result["cells"], 800, 450, bin_index=0)
    second = pack.to_rects(result["cells"], 800, 450, bin_index=1)
    assert first[0]["index"] == 1
    assert second[0]["index"] == len(first) + 1


def test_to_rects_stay_inside_canvas():
    seq = [2, 4, 6, 8, 3, 5, 7]
    result = pack.solve(seq)
    for rect in pack.to_rects(result["cells"], 798, 443):
        assert 0 <= rect["px"]
        assert 0 <= rect["py"]
        assert rect["px"] + rect["pw"] <= 798 + 2
        assert rect["py"] + rect["ph"] <= 443 + 2


# ---------------------------------------------------------------- tiers


@pytest.mark.parametrize(
    "width,height,expected",
    [
        (800, 450, 233),
        (544, 544, 184),
        (1300, 1300, 994),
        (192, 108, 192),
        (0, 0, 0),
    ],
)
def test_image_tokens_matches_js(width, height, expected):
    """像素 → token：与宿主计费口径一致（报数 = 计费）。"""
    assert tiers.image_tokens(width, height) == expected


def test_fit_canvas_default_is_798x443():
    """16:9 + 默认预算 → 798x443（宽度落在 42px 计费网格上，比 800x450 便宜一行）。"""
    canvas = tiers.fit_canvas(16 / 9)
    assert canvas["width"] == 798
    assert canvas["height"] == 443


def test_fit_canvas_portrait_uses_height_gate():
    """竖屏：高度卡线用的是相对闸门（1.8%），不是写死的 8px。"""
    canvas = tiers.fit_canvas(9 / 16)
    assert canvas["width"] == 420
    assert canvas["height"] == 738


def test_level_curve_is_identity_at_30fps():
    """30fps 时帧率归一化系数 = 1，档位应与不归一化逐位相同。"""
    cuts = [1.0, 2.0, 3.0, 10.0, 11.0]
    a = tiers.level_curve(duration=20.0, fps=30, cuts=cuts, time_normalize=True)
    b = tiers.level_curve(duration=20.0, fps=30, cuts=cuts, time_normalize=False)
    assert list(a["levels"]) == list(b["levels"])


def test_level_curve_dense_cuts_get_higher_tier():
    """切点密的地方档位数字更大（格子更小）。"""
    dense = [i * 0.2 for i in range(40)]
    sparse = [i * 5.0 for i in range(4)]
    curve_dense = tiers.level_curve(duration=20.0, fps=30, cuts=dense)
    curve_sparse = tiers.level_curve(duration=20.0, fps=30, cuts=sparse)
    assert max(curve_dense["levels"]) > max(curve_sparse["levels"])


def test_level_curve_requires_positive_duration():
    with pytest.raises(ValueError):
        tiers.level_curve(duration=0, fps=30, cuts=[])


def test_apply_strategy_moves_tiers():
    """compact 降一档、full 升一档、standard 只压 1 档；补位帧(0)原样保留。"""
    base = [1, 3, 8, 0]
    assert tiers.apply_strategy(base, "compact") == [2, 4, 8, 0]
    assert tiers.apply_strategy(base, "full") == [1, 2, 7, 0]
    assert tiers.apply_strategy(base, "standard") == [2, 3, 8, 0]
    assert tiers.apply_strategy(base, "skim") == [8, 8, 8, 0]


def test_apply_strategy_accepts_legacy_names():
    """旧名（quality/balanced/saver/frugal/thrifty/ultra）仍然认，不报错。"""
    assert tiers.resolve_strategy("quality") == "full"
    assert tiers.resolve_strategy("thrifty") == "skim"
    assert tiers.resolve_strategy("ultra") == "brief"
    assert tiers.apply_strategy([3], "quality") == tiers.apply_strategy([3], "full")


def test_frames_from_bounds_one_frame_per_segment():
    """真切点 + 两端 = 段数，每段一帧。"""
    segs = tiers.frames_from_bounds(duration=10.0, cuts=[2.0, 5.0, 8.0])
    assert len(segs) == 4
    assert segs[0]["from"] == 0.0
    assert segs[-1]["to"] == 10.0
    assert segs[1]["via"] == "cut"


def test_frames_from_bounds_max_frames_merges_shortest():
    """给了 max_frames 就合并最短段，且时间覆盖不变。"""
    cuts = [1.0, 1.2, 1.4, 5.0, 9.0]
    full = tiers.frames_from_bounds(duration=10.0, cuts=cuts)
    capped = tiers.frames_from_bounds(duration=10.0, cuts=cuts, max_frames=3)
    assert len(full) > len(capped)
    assert len(capped) <= 3
    assert capped[0]["from"] == 0.0
    assert capped[-1]["to"] == 10.0


def test_integral_marks_threshold_is_absolute():
    """积分阈值是绝对分（不随本片平均变化量浮动）：同样的分数序列、同样的输出。"""
    # 每秒 10 分 x 300 帧 = 3000 分，阈值 4*30*6 = 720 -> 约 4 个点
    series = [{"t": i * 0.1, "score": 10.0} for i in range(300)]
    marks = tiers.integral_marks(duration=30.0, series=series, cuts=[], equiv_seconds=6)
    assert 2 <= len(marks) <= 6
    # 分数翻倍应该让点变多（绝对阈值下"动得快补得密"）
    series2 = [{"t": i * 0.1, "score": 40.0} for i in range(300)]
    marks2 = tiers.integral_marks(duration=30.0, series=series2, cuts=[], equiv_seconds=6)
    assert len(marks2) > len(marks)


def test_readability_thresholds():
    """可读性口径是**像素**不是比例。"""
    assert tiers.readability_of(400, 225) == "scene"
    assert tiers.readability_of(160, 90) == "shot"
    assert tiers.readability_of(100, 56) == "composition"


def test_apply_mark_boost_only_for_mark_segments():
    """积分假切点的格子再小 3 档，真切点不动。"""
    segs = [{"via": "cut"}, {"via": "mark"}, {"via": "start"}]
    assert tiers.apply_mark_boost([3, 3, 3], segs) == [3, 6, 3]


def test_tier_histogram():
    assert tiers.tier_histogram([2, 2, 3]) == {2: 2, 3: 1}
