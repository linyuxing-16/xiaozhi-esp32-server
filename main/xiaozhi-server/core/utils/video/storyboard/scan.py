"""切点扫描：逐帧画面差异 → 切点 + 逐帧分数。

移植自 dsh-video-storyboard/src/storyboard/scan.js（Apache-2.0）的**纯函数部分**。

## 与原版的唯一差异：帧从哪来

原版 spawn 一条 ffmpeg（`` + "`scale=64:36:flags=area,format=rgb24 -f rawvideo -`" + String.raw`）
把整段视频流式解成 64x36 的原始 RGB；本模块直接接收**已解码的帧**（`` + "`np.ndarray`" + String.raw`，BGR），
用 `` + "`cv2.resize(INTER_AREA)`" + String.raw` 缩到同一尺寸。这样做的好处：

- 调用方只需解码一次，出图与扫描共用同一批帧（原版要解两次）；
- 不依赖 ffmpeg 进程与管道，纯内存、可单测、无子进程泄漏风险。

**但打分口径必须一模一样**（SCAN 64x36、score_mode="mc"、tau=15、radius=2、BAR_MEAN=16、
BAR_MAX=24、BAR_CAP=0.35、REF_V=160、GAIN_MAX=3），否则切点数对不上原版。

## 打分口径：mc（运动补偿）vs abs（整帧平均差）

`` + "`mc`" + String.raw`：上一帧的每个色块，去下一帧周围 5x5 里找最像的；连最像的都超过 tau 才算"变了"。
分数 = 变了的比例 x 255。连续运镜只是把内容挪到附近，不算变；真换镜头才找不到。
实测短视频 69.8→74.4、纪录片 86.1→89.4，代价是每帧打分 0.04→0.155 ms（整段扫描 +5%）。
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

#: 扫描尺寸。**改这个数等于改掉整套标定**，切点数会与原版对不上。
SCAN_W = 64
SCAN_H = 36
FP_W = 16
FP_H = 9

DEFAULT_THRESHOLD = 15.0
HUE_WEIGHT = 1.0
SAT_WEIGHT = 1.0
VAL_WEIGHT = 1.0

#: 亮度参考值：暗场分数按 REF_V/V均值 放大，最多 GAIN_MAX 倍。
REF_V = 160.0
GAIN_MAX = 3.0
V_FLOOR = 40.0

#: abs 口径下的切点判定下限。
MIN_CUT_SCORE = 12.0
#: 黑边检测：这一行的均值低于 BAR_MEAN 且峰值低于 BAR_MAX 才算"一直是黑的"。
BAR_MEAN = 16.0
BAR_MAX = 24.0
BAR_CAP = 0.35
#: 长时差窗口（秒）：0.4s 是叠化/淡入淡出的主场。
LONG_SEC = 0.4

#: mc 口径的默认下限（0-255 刻度）。实测 BBC 11 集：40→79.8%、60→85.2%、80→88.4%。
MC_FLOOR = 80.0
#: mc 口径的尖峰门倍数（只在候选稀疏时启用）。
MC_SPIKE_K = 2.5


def rgb_to_hsv(r: float, g: float, b: float) -> Tuple[float, float, float]:
    """RGB(0-255) → HSV，各通道归一到 0-255（H 由角度缩放到 0-255）。"""
    rn, gn, bn = r / 255.0, g / 255.0, b / 255.0
    mx = max(rn, gn, bn)
    mn = min(rn, gn, bn)
    d = mx - mn
    h = 0.0
    if d != 0:
        if mx == rn:
            h = ((gn - bn) / d) % 6
        elif mx == gn:
            h = (bn - rn) / d + 2
        else:
            h = (rn - gn) / d + 4
        h *= 60
        if h < 0:
            h += 360
    return (h / 360.0) * 255.0, (0.0 if mx == 0 else d / mx) * 255.0, mx * 255.0


def frame_to_hsv(rgb: np.ndarray, out: Optional[np.ndarray] = None) -> np.ndarray:
    """把整帧 RGB 缓冲转成 HSV 缓冲（float32，长度 = pixels*3）。

    向量化实现，语义与 JS 的 `` + "`frameToHsv`" + String.raw` 逐元素一致（逐行逐列同样的公式）。
    """
    # 用 float64 而不是 float32：JS 版虽把结果存进 Float32Array，但中间计算全是双精度，
    # 逐元素比对时 float32 会在小数点后第 6 位就出现偏差，进而影响阈值附近的切点判定。
    arr = np.asarray(rgb, dtype=np.float64).reshape(-1)
    if out is None:
        out = np.empty(arr.size, dtype=np.float64)
    rn = arr[0::3] / 255.0
    gn = arr[1::3] / 255.0
    bn = arr[2::3] / 255.0
    mx = np.maximum(np.maximum(rn, gn), bn)
    mn = np.minimum(np.minimum(rn, gn), bn)
    d = mx - mn

    h = np.zeros_like(mx)
    nonzero = d != 0
    # max==r 分支
    is_r = nonzero & (mx == rn)
    is_g = nonzero & (mx == gn) & ~is_r
    is_b = nonzero & ~is_r & ~is_g
    with np.errstate(divide="ignore", invalid="ignore"):
        h = np.where(is_r, ((gn - bn) / np.where(d == 0, 1, d)) % 6, h)
        h = np.where(is_g, (bn - rn) / np.where(d == 0, 1, d) + 2, h)
        h = np.where(is_b, (rn - gn) / np.where(d == 0, 1, d) + 4, h)
    h = h * 60.0
    h = np.where(h < 0, h + 360.0, h)

    out[0::3] = (h / 360.0) * 255.0
    with np.errstate(divide="ignore", invalid="ignore"):
        out[1::3] = np.where(mx == 0, 0.0, d / np.where(mx == 0, 1, mx)) * 255.0
    out[2::3] = mx * 255.0
    return out


def score_pair(prev: np.ndarray, cur: np.ndarray) -> float:
    """两帧 HSV 的加权绝对差均值，0-255。**色相按环形距离且按饱和度降权**。

    不这么做的话：红→品红（跨 0 度）会被判成巨大变化；近灰像素的色相被编码噪声甩到色环另一端，
    肉眼完全一样的画面会被记成一次切镜。
    """
    if prev.size != cur.size:
        raise ValueError("frames must have the same length")
    dh = np.abs(cur[0::3] - prev[0::3])
    hue_diff = np.minimum(dh, 255.0 - dh)
    hue_weight = np.minimum(cur[1::3], prev[1::3]) / 255.0
    total = (
        hue_diff * hue_weight * HUE_WEIGHT
        + np.abs(cur[1::3] - prev[1::3]) * SAT_WEIGHT
        + np.abs(cur[2::3] - prev[2::3]) * VAL_WEIGHT
    )
    weight_sum = HUE_WEIGHT + SAT_WEIGHT + VAL_WEIGHT
    return float(total.mean() / weight_sum)


def mc_ratio_score(
    prev: np.ndarray,
    cur: np.ndarray,
    width: int,
    height: int,
    tau: float = 15.0,
    radius: int = 2,
) -> float:
    """**运动补偿差异**：返回"变了多少像素"的占比（0-1）。

    对每个色块，在下一帧的 (2r+1)^2 邻域里找一个最像的；连最像的都超过 tau，才算这个格子"变了"。
    依据：连续运动只会把内容送到附近，换机位则会在邻域里找不到对应。
    """
    n = width * height
    c = cur.reshape(height, width, 3)
    p = prev.reshape(height, width, 3)
    matched = np.zeros((height, width), dtype=bool)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            # 原版口径：**遍历 prev 的像素 (y,x)，去 cur 的 (y+dy, x+dx) 找最像的**。
            # 边界处 prev 的范围要相应收窄，保证 cur 的下标不越界（否则边缘会少算改动）。
            ps = slice(max(0, -dy), height - max(0, dy))
            cs = slice(max(0, dy), height - max(0, -dy))
            pxs = slice(max(0, -dx), width - max(0, dx))
            cxs = slice(max(0, dx), width - max(0, -dx))
            q = p[ps, pxs, :]
            cc = c[cs, cxs, :]
            dh = np.abs(cc[..., 0] - q[..., 0])
            hue_diff = np.minimum(dh, 255.0 - dh)
            hue_weight = np.minimum(cc[..., 1], q[..., 1]) / 255.0
            d = (
                hue_diff * hue_weight
                + np.abs(cc[..., 1] - q[..., 1])
                + np.abs(cc[..., 2] - q[..., 2])
            ) / 3.0
            matched[ps, pxs] |= d <= tau
    changed = int((~matched).sum())
    return changed / float(n)


def bar_fraction(
    row_v: Sequence[float],
    row_v_max: Sequence[float],
    frames: int,
    cap: float = BAR_CAP,
) -> float:
    """黑边占比：整窗里"一直是黑的"顶部/底部行占多少。

    2.39:1 的片子上下各有 12% 黑边，这两块永远差 0，等于把分母里塞了常数 ——
    实测同样内容加黑边后，9 个硬切从 9/9 掉到 7/9。

    判据是"一直是黑的"而不只是"这一帧是黑的"：片头黑场每一行都黑，但它后来亮了，
    所以不会被当成黑边（累计均值会被拉高、峰值会超过 BAR_MAX）。
    """
    if not row_v or not row_v_max or not (frames > 0):
        return 0.0
    h = len(row_v)

    def dark(y: int) -> bool:
        return row_v[y] / frames < BAR_MEAN and row_v_max[y] < BAR_MAX

    top = 0
    while top < h and dark(top):
        top += 1
    bottom = 0
    while bottom < h - top and dark(h - 1 - bottom):
        bottom += 1
    frac = (top + bottom) / h
    # 整帧都黑（片尾黑场）时 top+bottom 会吃满，这时"补偿"没有意义
    return 0.0 if (frac >= cap or frac >= 0.999) else round(frac, 3)


def normalize_scores(
    stats: Sequence[dict],
    means: Sequence[float],
    bar_frac: float = 0.0,
    ref_v: float = REF_V,
    gain_max: float = GAIN_MAX,
    v_floor: float = V_FLOOR,
    offset: int = 1,
) -> List[dict]:
    """把绝对差分数换成"同等亮度下的分数"（亮度增益 + 黑边补偿）。

    两个补偿都是纯乘法：
    - 亮度：gain = clamp(REF_V / V均值, 1, 3)；只在 V 均值低于 REF_V 时放大。
    - 黑边：/(1 - 黑边占比)。

    `` + "`raw`" + String.raw` 留着：阈值必须在**原始刻度**上算 —— 对放大后的分数再取分位数会抬高门槛。
    `` + "`stats[i]`" + String.raw` 是"第 i+1 帧相对第 i 帧"的分数，所以亮度取 `` + "`means[i + offset]`" + String.raw`。
    """
    if not stats:
        return []
    content = max(0.05, 1 - (bar_frac or 0))
    has_means = bool(means)
    out: List[dict] = []
    for i, s in enumerate(stats):
        v = float("nan")
        if has_means:
            idx = i + offset
            v = float(means[idx] if idx < len(means) else means[i])
        gain = 1.0
        if math.isfinite(v):
            gain = min(gain_max, max(1.0, ref_v / max(v_floor, v)))
        if gain == 1.0 and content == 1.0:
            out.append(dict(s))
            continue
        item = dict(s)
        item["raw"] = s.get("score", 0.0)
        item["score"] = (float(s.get("score", 0.0)) * gain) / content
        item["gain"] = round(gain, 2)
        out.append(item)
    return out


def quantile(scores: Sequence[float], q: float) -> float:
    """取分位（0-1）。用于"这片就是很快"时的低阈值：按片中自己的分数分布定。"""
    if not scores:
        return 0.0
    s = sorted(scores)
    i = min(len(s) - 1, max(0, int(len(s) * q)))
    return float(s[i])


def cut_budget(
    scores: Sequence[float],
    duration: Optional[float] = None,
    min_gap: Optional[float] = None,
) -> Dict[str, float]:
    """切点预算（"这部片本来就该有几刀"的粗估）。"""
    n = len(scores) if scores is not None else 0
    total = float(duration) if (duration and duration > 0) else n / 25.0
    # 短片要有更细的粒度：5s 的片子按 1.5s 一个切点只剩 3 个名额，会砍掉真实的快切
    if isinstance(min_gap, (int, float)):
        gap = float(min_gap)
    else:
        gap = min(1.5, max(0.5, total / 60.0))
    target = max(1.0, min(n * 0.25, total / gap))
    return {"target": target, "gap": gap, "total": total}


def _upper_bound(arr: Sequence[float], v: float) -> int:
    """升序数组里第一个 > v 的下标。"""
    lo, hi = 0, len(arr)
    while lo < hi:
        mid = (lo + hi) >> 1
        if arr[mid] <= v:
            lo = mid + 1
        else:
            hi = mid
    return lo


def auto_threshold(
    scores: Sequence[float],
    duration: Optional[float] = None,
    min_gap: Optional[float] = None,
    floor: float = MIN_CUT_SCORE,
) -> float:
    """自适应阈值：按"每秒大约多少个切点"反推，而不是按分数倍数。

    倍数法在"切点极密"的素材上会把阈值推进切点带里（快剪 PV 的 3xp95 会给出 0 个切点）。
    速率法：目标约 1 个切点 / minGap 秒，再用 floor 兜住"整片不动"的素材。
    """
    if not scores:
        return float(floor)
    s = sorted(float(x) for x in scores)
    n = len(s)
    target = cut_budget(scores, duration, min_gap)["target"]
    idx = max(0, min(n - 1, int(math.floor(n - target))))
    # 取整朝下：宁可多报一个切点（后续会合并），也不要因为四舍五入丢掉真切镜
    v = float(math.floor(s[idx]))
    # **并列段的坑**：判据是严格大于，而分位点常常正好落在"刀带的那个分数"上，
    # 于是整批刀被一起挡掉（实测 100 帧里 1/3 是 40 分 → 阈值 40 → 切点 0）。
    if n - _upper_bound(s, v) == 0 and idx > 0:
        j = _upper_bound(s, v) - 1
        while j > 0 and s[j - 1] == s[j]:
            j -= 1
        v = s[max(0, j - 1)]
    return max(float(floor), v)


def suppress_close(cuts: Sequence[dict], min_gap: float = 0.35) -> List[dict]:
    """抑制过密切点：同窗口内只保留分数最高的那个。"""
    ordered = sorted(cuts, key=lambda c: c["t"])
    kept: List[dict] = []
    for cut in ordered:
        if kept and (cut["t"] - kept[-1]["t"]) < min_gap:
            if cut["score"] > kept[-1]["score"]:
                kept[-1] = cut
        else:
            kept.append(cut)
    return kept


def cuts_from_events(
    above: Sequence[dict],
    step: float,
    min_gap: float = 0.35,
    adaptive: bool = True,
) -> List[dict]:
    """把"超阈值的连续帧"并成一个个**事件**，再按间隔抑制。

    旧写法按固定 0.35s 窗口抑制会把真快剪成对合并（实测 12 镜 0.32s 的快剪只数出 5 刀）。
    这里先按"帧间隔小于 1.5 帧"聚类成一刀，再看这批事件的**典型间隔**：
    如果比 minGap 还密，说明 minGap 假设错了（内容确实是快剪），把半径收到 0.8x 典型间隔。
    """
    if not above:
        return []
    dt = step if step > 0 else 0.04
    events: List[dict] = []
    last_t = -float("inf")
    for s in above:
        if s["t"] - last_t > dt * 1.5:
            events.append(dict(s))
        elif s["score"] > events[-1]["score"]:
            events[-1] = dict(s)
        last_t = s["t"]
    # 少于 6 刀时"典型间隔"没有统计意义，别拿它推翻调用方的 minGap
    if len(events) < 6 or not (min_gap > 0) or not adaptive:
        return suppress_close(events, min_gap)
    gaps = sorted(events[i + 1]["t"] - events[i]["t"] for i in range(len(events) - 1))
    # 取 25% 分位而不是中位数：正常片子里偶尔的"闪白对"会给出两个很近的间隔。
    typical = gaps[int(len(gaps) * 0.25)]
    eff_gap = max(dt * 1.2, typical * 0.8) if (typical > 0 and typical < min_gap) else min_gap
    return suppress_close(events, eff_gap)


def apply_spike_gate(
    cuts: Sequence[dict],
    stats: Sequence[dict],
    step: float,
    k: float = 2.5,
    floor: float = 2.0,
) -> List[dict]:
    """尖峰门：只留"明显高于左右相邻帧"的候选。

    一次真剪辑是"安静 → 一下 → 安静"；运镜、粒子、字幕只在局部变化，邻域里同样是高分。
    对**快剪**是负收益，所以由调用方按密度门控。
    """
    if not cuts or not stats:
        return list(cuts)

    def at(i: int) -> float:
        return float(stats[i]["score"]) if 0 <= i < len(stats) else 0.0

    t0 = stats[0]["t"]
    out: List[dict] = []
    for c in cuts:
        i = int(round((c["t"] - t0) / step)) if step > 0 else 0
        if at(i) > k * max(floor, at(i - 1), at(i + 1)):
            out.append(c)
    return out


def assess_degraded(
    span: float,
    cuts: int,
    hot_ratio: float,
    score_cv: float,
    score_mean: float,
) -> Optional[str]:
    """切点计数是不是不可信？（连续运镜会被逐帧切成"切点"）

    判据：中位镜头 < 0.5 秒，且超过 30% 的帧都在阈值之上。
    但要区分"每帧一剪"和"匀速运镜"：前者变异系数高，后者低。
    """
    if not (span > 0) or not (cuts > 0):
        return None
    median_shot = span / cuts
    if median_shot >= 0.5 or hot_ratio <= 0.3:
        return None
    if score_cv >= 0.4 and score_mean >= 30:
        return None
    return "motion"


def decide_cuts(
    stats: Sequence[dict],
    threshold="auto",
    min_gap: float = 0.35,
    duration: Optional[float] = None,
    adaptive_gap: bool = True,
    floor: float = MIN_CUT_SCORE,
    spike_k: float = 0.0,
    spike_max_per_sec: float = 0.5,
    spike_floor: float = 2.0,
) -> Dict[str, object]:
    """从逐帧分数里"判定切点"。纯函数：同一份 stats 可以反复用不同参数重判。"""
    if not stats:
        return {"cuts": [], "threshold": float(threshold if threshold != "auto" else floor), "degraded": None}
    scores = [float(s["score"]) for s in stats]
    if threshold == "auto":
        used = auto_threshold([float(s.get("raw", s["score"])) for s in stats], duration, floor=floor)
    elif threshold == "auto-low":
        used = max(4.0, quantile(scores, 0.10))
    else:
        used = float(threshold)
    eps = 1e-6
    # 分数够高还不够，**一次真剪辑得改掉半幅画面**：动画一拍二、局部爆炸/字幕、粒子这些
    # 帧差能到 30-60，但只动了一小块。
    above = [s for s in stats if float(s["score"]) > used + eps]
    cap = cut_budget(scores, duration)["target"] if threshold == "auto" else float("inf")
    if math.isfinite(cap) and cap > 0 and len(above) > cap * 2:
        picked = sorted(sorted(above, key=lambda s: -float(s["score"]))[: int(cap)], key=lambda s: s["t"])
    else:
        picked = above
    step = (stats[1]["t"] - stats[0]["t"]) if len(stats) > 1 else 0.04

    # 甩镜护栏：一次剪辑是"安静 → 一下 → 安静"；甩镜/快速摇镜在切口前后同样吵。
    def lower_bound_t(t: float) -> int:
        lo, hi = 0, len(stats)
        while lo < hi:
            mid = (lo + hi) >> 1
            if stats[mid]["t"] < t:
                lo = mid + 1
            else:
                hi = mid
        return lo

    def neighborhood_quiet(t: float, frm: float, to: float, self_score: float) -> bool:
        loud = 0
        total = 0
        bar = max(1.5, self_score * 0.5)
        i = lower_bound_t(frm)
        while i < len(stats) and stats[i]["t"] <= to:
            total += 1
            if float(stats[i]["score"]) >= bar:
                loud += 1
            i += 1
        if total == 0:
            return True
        return loud / total < 0.6

    events = cuts_from_events(picked, step, min_gap=min_gap, adaptive=adaptive_gap)
    # 密到"每 2 帧一剪"时邻域里根本没有安静的时候，这条护栏无从判断 —— 跳过它。
    def nearest(i: int) -> float:
        d = float("inf")
        if i > 0:
            d = min(d, events[i]["t"] - events[i - 1]["t"])
        if i + 1 < len(events):
            d = min(d, events[i + 1]["t"] - events[i]["t"])
        return d

    kept = [
        c
        for i, c in enumerate(events)
        if nearest(i) < 0.15
        or (
            neighborhood_quiet(c["t"], c["t"] - 0.18, c["t"] - 0.06, c["score"])
            and neighborhood_quiet(c["t"], c["t"] + 0.06, c["t"] + 0.18, c["score"])
        )
    ]
    # 尖峰门（按密度门控）：慢节奏素材上它把 BBC 从 89.4 抬到 94.7，但快剪素材上只会掉召回。
    cuts = kept
    if spike_k > 0 and duration and duration > 0 and (len(kept) / duration) <= spike_max_per_sec:
        cuts = apply_spike_gate(kept, stats, step, k=spike_k, floor=spike_floor)

    hot_ratio = (len(above) / len(stats)) if stats else 0.0
    mean = (sum(scores) / len(scores)) if scores else 0.0
    score_cv = 0.0
    if mean > 0:
        score_cv = math.sqrt(sum((b - mean) ** 2 for b in scores) / len(scores)) / mean
    return {
        "cuts": cuts,
        "threshold": used,
        "degraded": assess_degraded(
            span=float(duration or 0.0),
            cuts=len(cuts),
            hot_ratio=hot_ratio,
            score_cv=score_cv,
            score_mean=mean,
        ),
    }


def scan_summary(scores: Sequence[float]) -> Dict[str, float]:
    """分数分布的摘要（给清单报数用）。"""
    if not scores:
        return {"p50": 0.0, "p90": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0, "frames": 0}
    s = sorted(float(x) for x in scores)

    def q(p: float) -> float:
        return s[min(len(s) - 1, int(len(s) * p))]

    return {
        "p50": round(q(0.5), 2),
        "p90": round(q(0.9), 2),
        "p95": round(q(0.95), 2),
        "p99": round(q(0.99), 2),
        "max": round(s[-1], 2),
        "frames": len(s),
    }


def scan_frames(
    frames: Sequence[np.ndarray],
    fps: float,
    start_sec: float = 0.0,
    score_mode: str = "mc",
    mc_tau: float = 15.0,
    mc_radius: int = 2,
    threshold="auto",
    min_gap: float = 0.35,
    min_cut_score: Optional[float] = None,
    duration: Optional[float] = None,
) -> Dict[str, object]:
    """扫描一段已解码的帧序列，返回切点与逐帧分数。

    `` + "`frames`" + String.raw` 为 BGR `` + "`np.ndarray`" + String.raw` 序列（分辨率不限，内部缩到 64x36）。
    调用方只需解码一次：扫描与原版一样只吃缩略帧，出图时再对**选中的那几帧**用原图。

    返回::

        {
          "cuts": [{"t": 秒, "score": 分数}],       # 已过 decide_cuts 的最终切点
          "stats": [{"t": 秒, "score": 分数}],      # 逐帧原始差分开（已做亮度/黑边归一）
          "frames": 参与打分的帧数,
          "threshold": 判定阈值,
          "degraded": "motion" | None,
          "summary": {...},
          "means": [逐帧 V 均值],
          "bars": 黑边占比,
          "scoring": {"mode", "min_cut_score"},
        }
    """
    rate = float(fps) if (fps and fps > 0) else 25.0
    scale_w, scale_h = SCAN_W, SCAN_H
    n_pixels = scale_w * scale_h

    prev = None
    stats: List[dict] = []
    long_stats: List[dict] = []
    means: List[float] = []
    prints: List[np.ndarray] = []
    row_v = np.zeros(scale_h, dtype=np.float64)
    row_v_max = np.zeros(scale_h, dtype=np.float64)
    lag = max(1, int(round(LONG_SEC * rate)))
    ring: List[Optional[np.ndarray]] = [None] * lag
    ring_idx = 0
    ring_warm = 0
    frame_count = 0

    for image in frames:
        if image is None:
            continue
        try:
            small = image
            if small.shape[0] != scale_h or small.shape[1] != scale_w:
                import cv2

                small = cv2.resize(small, (scale_w, scale_h), interpolation=cv2.INTER_AREA)
            # curl 只给了 BGR；转成 RGB 再算 HSV，与 ffmpeg 的 rgb24 口径一致
            if small.ndim == 3 and small.shape[2] == 3:
                rgb = small[:, :, ::-1].copy()
            else:
                rgb = small
        except Exception:  # noqa: BLE001 - 单帧解码失败不拖垮整段
            continue
        cur = frame_to_hsv(np.ascontiguousarray(rgb).reshape(-1))
        t = start_sec + frame_count / rate
        if prev is not None:
            if score_mode == "mc":
                # mc 返回 0-1 占比，x255 是为了让下游继续在 0-255 量级工作
                score = mc_ratio_score(prev, cur, scale_w, scale_h, tau=mc_tau, radius=mc_radius) * 255.0
            else:
                score = score_pair(prev, cur)
            stats.append({"t": t, "score": score})
        # 长时差：ring 里躺着 lag 帧之前那一帧
        if ring_warm >= lag and ring[ring_idx] is not None:
            long_stats.append({"t": t, "score": score_pair(ring[ring_idx], cur)})
        else:
            ring_warm += 1
        ring[ring_idx] = cur.copy()
        ring_idx = (ring_idx + 1) % lag

        # 亮度均值 + 16x9 指纹 + 逐行 V（黑边检测）
        v_channel = cur[2::3]
        means.append(float(v_channel.mean()))
        block = v_channel.reshape(scale_h, scale_w)
        row_v += block.mean(axis=1)
        np.maximum(row_v_max, block.max(axis=1), out=row_v_max)
        rows = np.array_split(block, FP_H, axis=0)
        fp = np.zeros(FP_H * FP_W, dtype=np.uint8)
        for r_i, row_block in enumerate(rows):
            cols = np.array_split(row_block, FP_W, axis=1)
            for c_i, cell in enumerate(cols):
                fp[r_i * FP_W + c_i] = int(round(float(cell.mean())))
        prints.append(fp)

        prev = cur
        frame_count += 1

    span = float(duration) if (duration and duration > 0) else (frame_count / rate)
    bar = bar_fraction(row_v.tolist(), row_v_max.tolist(), frame_count)
    norm_means = [m / (1 - bar) for m in means] if bar > 0 else list(means)
    norm_stats = normalize_scores(stats, means, bar_frac=bar)
    norm_long = normalize_scores(long_stats, means, bar_frac=bar, offset=lag)

    # 下限跟着本片底噪走：同样的 80，在安静素材上是"够高"，在颗粒/暗场/常运镜的素材上就是"太低"。
    if min_cut_score is not None:
        floor = float(min_cut_score)
    elif score_mode == "mc":
        p75 = quantile([float(s["score"]) for s in norm_stats], 0.75)
        floor = min(150.0, max(80.0, 80.0 + 14.6 * (p75 - 2.5)))
    else:
        floor = MIN_CUT_SCORE

    spike_k = MC_SPIKE_K if score_mode == "mc" else 0.0
    decided = decide_cuts(
        norm_stats,
        threshold=threshold,
        min_gap=min_gap,
        duration=span,
        floor=floor,
        spike_k=spike_k,
    )
    return {
        "cuts": decided["cuts"],
        "stats": norm_stats,
        "longStats": norm_long,
        "frames": frame_count,
        "threshold": decided["threshold"],
        "degraded": decided["degraded"],
        "summary": scan_summary([float(s["score"]) for s in norm_stats]),
        "means": norm_means,
        "prints": prints,
        "bars": bar,
        "scoring": {"mode": score_mode, "min_cut_score": floor},
    }
