"""排布：把 N 个格子（各自不同档位）按行排进方形画布，最大化占用率。

移植自 dsh-video-storyboard/src/storyboard/pack.js（Apache-2.0）。纯数学、零 IO。

## 几何约定（与原版完全一致）

- 在**归一化方形容器** [0,1]^2 里排方块，格子边长 s 就是"占容器宽度的比例"；
- 行高 = 该行最大边长；行内上沿对齐；
- 档位 k 的边长 1/k，可缩放到 [1/(k+1), 1/(k-1)]；1/2 不许放大，1 只许缩到 1/2。

换回像素时：格子是正方形 → 直接乘 width/height 就变成 width:height 的矩形。
所以**源画面比例 = 画布比例**时格子不变形。

## 目标函数

`` + "`sum(面积) - 箱数 x 每箱面积 x binCost`" + String.raw`。那个 binCost 是**箱子本身的代价**：
多一张图就多付一份图像的钱。占用率相同时必须选箱数少的 —— 否则 [1,1] 会被排成
"两张各 100%"，而正确解是"一张里并排两个 1/2"。
"""
from __future__ import annotations

import threading
from typing import Dict, List, Optional, Sequence

#: 允许"升"的档位（1 和 1/2 一律不许升：它们已经是"满格"了）。
DEFAULT_GROW = [3, 4, 5, 6, 7, 8]
#: 高度网格精度：容器宽度分成多少份。840 = lcm(1..8)，让所有档位都是整数。
UNIT = 840

#: 宽高比容差：一行里最宽的格压到 1/(1+t)、最窄格拉到 1/(1-t) 还算"同一个格子"。
DEFAULT_STRETCH = 0.3

#: 默认：一格都不许裁。拉伸想生效，必须由调用方给出"能裁多少"的预算。
DEFAULT_CROP = {"cropX": 0.0, "cropY": 0.0}
#: 自由尺寸（补位帧用）：边长可以在 1/12 - 1/1 之间任意取，由排布器决定。
FREE = 0

_ROW_CACHE: Dict[str, List[dict]] = {}
_ROW_CACHE_MAX = 20000
_ROW_CACHE_LOCK = threading.Lock()


def bounds(k: int, grow: Sequence[int] = DEFAULT_GROW) -> List[float]:
    """档位 k 的边长区间（UNIT 单位）。

    k=1  [1/2, 1]     —— 整幅只许缩到一半（两张 1 档正好并排）
    k=2  [1/3, 1/2]   —— 只许缩小（1/2 已经是"能看清"的上限）
    k>=3 [1/(k+1), 1/(k-1)] —— 相邻一档之间连续取值
    """
    if k == FREE:
        # FREE 档：没有"档位"这回事，只给物理下限（再小就认不出画面）和上限（半幅）。
        return [UNIT / 24.0, UNIT / 2.0]
    lo = UNIT / (k + 1)
    up = UNIT / (k - 1) if (k >= 3 and k in grow) else UNIT / k
    return [lo, up]


def stretch_for_crop(crop: Optional[dict]) -> float:
    """裁切预算 → 允许的拉伸系数。

    一格被拉高 s 倍，cover 就裁掉 1 - 1/(1+s)。所以"最多裁 c" <=> "最多拉 c/(1-c)"。
    **预算 0 时结果恒为 0**，这就是默认的"一格不裁"。
    """
    crop = crop or DEFAULT_CROP
    c = max(0.0, min(0.9, max(float(crop.get("cropX") or 0), float(crop.get("cropY") or 0))))
    return c / (1 - c)


def effective_stretch(stretch: float, crop: Optional[dict] = None) -> float:
    """**crop 是硬上限**：不管调用方传多大的 stretch，实际拉伸都不许超过预算。"""
    return max(0.0, min(float(stretch or 0), stretch_for_crop(crop or DEFAULT_CROP)))


def _row_options_raw(
    tiers: Sequence[int],
    grow: Sequence[int],
    stretch: float,
    fill_rows: bool = True,
) -> List[dict]:
    cs = [UNIT / 4.0 if k == FREE else UNIT / k for k in tiers]
    los = [bounds(k, grow)[0] for k in tiers]
    his = [bounds(k, grow)[1] for k in tiers]
    if sum(los) > UNIT + 1e-9:
        return []

    out: List[dict] = []
    if sum(cs) <= UNIT:
        out.append({"c": max(cs), "A": sum(x * x for x in cs), "s": list(cs)})
    # fill_rows=False：**不强行把这一行填满**。格子按自己的档位尺寸放，换行就行。
    if not fill_rows:
        return out

    # 二分出行高，把矮的往高的拉平，使总宽正好 = UNIT
    if sum(his) < UNIT - 1e-9:
        s = list(his)                       # 全放到最大也填不满
    else:
        a, b = 0.0, max(his)
        for _ in range(24):
            m = (a + b) / 2
            tot = sum(min(max(m, los[j]), his[j]) for j in range(len(tiers)))
            if tot < UNIT:
                a = m
            else:
                b = m
        s = [min(max(b, los[j]), his[j]) for j in range(len(tiers))]
        tot = sum(s)
        if tot > UNIT:
            s = [v * UNIT / tot for v in s]
    c = max(s)
    A = sum(v * v for v in s)
    if not out or abs(out[0]["c"] - c) > 1e-9 or abs(out[0]["A"] - A) > 1e-9:
        out.append({"c": c, "A": A, "s": s})

    # 格内拉伸：同一行里各自纵向拉高到行高（宽高比变化 <= stretch）
    # 可行条件是"最宽的格 / 最窄的格 <= (1+stretch)^2"。
    if stretch > 0 and len(s) > 1:
        wmax = max(s)
        wmin = min(s)
        lim = (1 + stretch) * (1 + stretch)
        if wmax <= wmin * lim + 1e-9:
            c2 = wmax / (1 + stretch)
            A2 = c2 * sum(s)                # 面积 = 行高 x 本行实占宽度（未满宽就不许虚报）
            if not any(abs(o["c"] - c2) < 1e-9 and abs(o["A"] - A2) < 1e-9 for o in out):
                out.append({"c": c2, "A": A2, "s": list(s), "flat": True})
    return out


def row_options(
    tiers: Sequence[int],
    grow: Sequence[int] = DEFAULT_GROW,
    stretch: float = DEFAULT_STRETCH,
    fill_rows: bool = True,
    crop: Optional[dict] = None,
) -> List[dict]:
    """一行（连续若干格）的候选方案（带进程级缓存）。

    **键必须覆盖所有影响结果的参数**：原版踩过"只编码 stretch>0.15 这个布尔、grow 完全没编"
    的坑，导致「允许升档」和「不允许升档」命中同一份候选。
    """
    crop = crop or DEFAULT_CROP
    st = effective_stretch(stretch, crop)
    key = (
        ",".join(str(int(t)) for t in tiers)
        + "|" + ",".join(str(int(g)) for g in grow)
        + "|" + repr(st)
        + "|" + ("1" if fill_rows else "0")
    )
    with _ROW_CACHE_LOCK:
        hit = _ROW_CACHE.get(key)
        if hit is not None:
            return hit
    val = _row_options_raw(tiers, grow, st, fill_rows)
    with _ROW_CACHE_LOCK:
        if len(_ROW_CACHE) > _ROW_CACHE_MAX:
            _ROW_CACHE.clear()
        _ROW_CACHE[key] = val
    return val


def precompute(
    tiers: Sequence[int],
    grow: Sequence[int] = DEFAULT_GROW,
    stretch: float = DEFAULT_STRETCH,
    fill_rows: bool = True,
    crop: Optional[dict] = None,
) -> List[List[List[dict]]]:
    """预计算：ropt[i][ln-1] = seq[i..i+ln) 这一行的候选。DP 内层只查表。"""
    n = len(tiers)
    ropt: List[List[List[dict]]] = [[] for _ in range(n)]
    for i in range(n):
        for ln in range(1, 9):
            if i + ln > n:
                break
            opts = row_options(tiers[i : i + ln], grow, stretch, fill_rows, crop)
            if not opts:
                break                       # 更长只会更宽
            ropt[i].append(opts)
    return ropt


def solve(
    tiers: Sequence[int],
    grow: Sequence[int] = DEFAULT_GROW,
    mu: float = 1.0,
    stretch: float = DEFAULT_STRETCH,
    bin_cost: float = 1.02,
    fill_rows: bool = True,
    crop: Optional[dict] = None,
) -> Dict[str, object]:
    """精确 DP：给定档位序列，求占用率最高的按行排布。

    返回 `` + "`{bins, fill, area, cells}`" + String.raw`；cells 的 x/y/w/h 是归一化坐标（0-1，
    y 相对本张），t=档位，f=实际缩放系数，bin=第几张图（0-based），seq=时序。
    """
    crop = crop or DEFAULT_CROP
    n = len(tiers)
    if not n:
        return {"bins": 0, "fill": 0.0, "cells": [], "area": 0.0}
    # **重建几何和生成候选用同一个 stretch**：只夹一半会造出"DP 以为裁 10%、实际裁 30%"的图。
    st = effective_stretch(stretch, crop)
    ropt = precompute(tiers, grow, st, fill_rows, crop)
    cap = UNIT
    bin_area = UNIT * UNIT
    close = bin_area * bin_cost

    # dp[i] = {累计行高: [score, areaSum, back]}
    dp: List[Dict[int, list]] = [dict() for _ in range(n + 1)]
    dp[0][0] = [0.0, 0.0, None]

    for i in range(n):
        cur = dp[i]
        if not cur:
            continue
        # 就地封箱
        best_close = None
        best_v = -float("inf")
        best_a = 0.0
        best_c = None
        for c_key, val in cur.items():
            v2 = val[0] - close
            if v2 > best_v:
                best_v, best_a, best_c = v2, val[1], c_key
        if best_c is not None and 0 not in cur:
            cur[0] = [best_v, best_a, {"close": best_c}]

        for c_key, val in list(cur.items()):
            v, a = val[0], val[1]
            for ln in range(1, len(ropt[i]) + 1):
                j = i + ln
                tgt = dp[j]
                for opt in ropt[i][ln - 1]:
                    ci = int(round(opt["c"]))
                    n_c = c_key + ci
                    n_v = v + mu * opt["A"]
                    n_a = a + opt["A"]
                    if n_c > cap:
                        n_v -= close
                        n_c = ci
                    old = tgt.get(n_c)
                    if old is None or n_v > old[0]:
                        tgt[n_c] = [
                            n_v,
                            n_a,
                            {
                                "i": i,
                                "C": c_key,
                                "s": opt["s"],
                                "flat": bool(opt.get("flat")),
                                "c": opt["c"],
                            },
                        ]

    best_v = -float("inf")
    best_rec = None
    for c_key, val in dp[n].items():
        v2 = val[0] - close
        if v2 > best_v:
            best_v, best_rec = v2, [v2, val[1], c_key]
    if best_rec is None:
        return {"bins": 0, "fill": 0.0, "cells": [], "area": 0.0}
    a_sum = best_rec[1]
    c_key = best_rec[2]

    # 回溯
    rows: List[dict] = []
    i = n
    guard = 0
    while i > 0 and guard < n * 4 + 8:
        guard += 1
        entry = dp[i].get(c_key)
        if entry is None:
            break
        back = entry[2]
        if back is None:
            break
        if "close" in back:
            c_key = back["close"]
            continue
        rows.append({"i0": back["i"], "s": back["s"], "flat": back["flat"], "c": back["c"]})
        i = back["i"]
        c_key = back["C"]
    rows.reverse()

    cells: List[dict] = []
    bin_h = 0.0
    bin_index = 0
    for row in rows:
        s = row["s"]
        flat = row["flat"]
        c = row["c"]
        row_h = c if flat else max(s)           # 拉伸行：统一拉高到行高
        c_n = row_h / UNIT
        if bin_h + c_n > 1 + 1e-9:
            bin_h = 0.0
            bin_index += 1
        x = 0.0
        i0 = row["i0"]
        for k, sv in enumerate(s):
            tier = tiers[i0 + k]
            # 逐格部分拉伸：行高不变，每格最多拉到自己 (1+stretch) 倍，够不到行高的部分才留空。
            hh = row_h if flat else min(row_h, sv * (1 + st))
            cells.append(
                {
                    "x": x / UNIT,
                    "y": bin_h,
                    "w": sv / UNIT,
                    "h": hh / UNIT,
                    "s": sv / UNIT,
                    "stretch": sv / hh,
                    "t": tier,
                    "f": (sv * tier) / UNIT,
                    "bin": bin_index,
                    "seq": len(cells),
                }
            )
            x += sv
        bin_h += c_n

    # 箱数与占用率一律按**重建后的真实几何**算，避免 DP 记账与渲染不一致
    bins_real = (max(c["bin"] for c in cells) + 1) if cells else 0
    area_real = sum(c["w"] * c["h"] for c in cells)
    return {
        "bins": bins_real,
        "fill": (area_real / bins_real) if bins_real else 0.0,
        "cells": cells,
        "area": area_real,
    }


def to_rects(
    cells: Sequence[dict],
    width: int,
    height: int,
    gutter: int = 0,
    bin_index: Optional[int] = None,
) -> List[dict]:
    """归一化格子 → 像素矩形。

    width/height 决定画布尺寸；两者之比 = 每个格子的画面比例。
    bin_index 给定时只取那一张的格子。
    """
    if bin_index is None:
        picked = list(cells)
    else:
        picked = [c for c in cells if c.get("bin") == bin_index]
    out: List[dict] = []
    for idx, c in enumerate(picked):
        item = dict(c)
        seq = c.get("seq")
        # 编号是**全局**的：跨张连续，第 2 张从第 17 格接着数
        item["index"] = (int(seq) + 1) if isinstance(seq, int) else (idx + 1)
        item["px"] = int(round(c["x"] * width)) + gutter
        item["py"] = int(round(c["y"] * height)) + gutter
        item["pw"] = max(1, int(round((c.get("w") or c.get("s")) * width)))
        item["ph"] = max(1, int(round((c.get("h") or c.get("s")) * height)))
        out.append(item)

    # 取整会让相邻格子差 1px（重叠/裂缝）。两个方向各修一次，只动 1-2px：
    #   水平——同一行里把左边缘贴到前一格的右边缘；
    #   垂直——下一行的上边缘贴到本行的下边缘（否则相邻行会重叠 1px）。
    rows: Dict[int, List[dict]] = {}
    for c in out:
        rows.setdefault(c["py"], []).append(c)
    for _, group in rows.items():
        group.sort(key=lambda c: c["px"])
        for prev, cur in zip(group, group[1:]):
            edge = prev["px"] + prev["pw"]
            if 0 < cur["px"] - edge <= 2:
                cur["px"] = edge
    ordered = sorted(out, key=lambda c: c["py"])
    for prev, cur in zip(ordered, ordered[1:]):
        edge = prev["py"] + prev["ph"]
        if 0 < cur["py"] - edge <= 2 and cur["py"] != prev["py"]:
            cur["py"] = edge
    return out
