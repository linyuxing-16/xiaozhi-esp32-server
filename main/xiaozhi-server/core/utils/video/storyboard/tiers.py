"""档位：切点密度 → 格子边长（1/1 … 1/8），以及画布尺寸与图片 token 估算。

移植自 dsh-video-storyboard/src/storyboard/tiers.js（Apache-2.0）。纯数学、零 IO，只用标准库 math。

## 这一层回答三个问题

1. **某个位置该给多大的格子**：切点越密的地方格子越小（level_curve）。
2. **画布画多大**：面积不超过预算、单边不超过上限，且宽度落在 42px 计费网格上（fit_canvas）。
3. **一张图值多少钱**：按官方 patch 网格算 token（image_tokens）——只用于报数，不参与选档。

## 与本场景的裁剪（不是漏移植）

- **没有 auto 策略的时长决策器**（auto_sheet_cap / pick_auto_strategy / 三档对拍）：
  服务端是实时对话，张数由 video.multimodal.max_images 硬上限 + 实际切点决定，
  "按时长自动摊图"会让首字延迟不可预期。
- **没有静态长镜头时间兜底**（needs_time_floor / split_static_shots）：
  设备推流片段受 max_segment_ms（默认 60s）约束，触发条件（>=60s 且 <=1 个切点）几乎不可能命中。
- **没有 uniform_tier / cellRange**：那是缩放工具的交互能力。

保留的部分与 JS 版**逐值对齐**（同样的常量、同样的运算顺序），便于与原版对拍。
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

# ---------------------------------------------------------------- 档位常量

#: 7 道阈值 → 8 个档位（每帧的切点概率，照抄 docx）。
LEVEL_THRESHOLDS = [0.0085, 0.02, 0.03, 0.04, 0.06, 0.08, 0.1]

#: 按人眼瞬时记忆定标的那套（see-now）。默认不用，留作可选项。
PERCEPTUAL_THRESHOLDS = [0.0111, 0.0163, 0.0239, 0.0351, 0.0516, 0.0757, 0.1111]

TIER_CURVES: Dict[str, List[float]] = {
    "docx": LEVEL_THRESHOLDS,
    "perceptual": PERCEPTUAL_THRESHOLDS,
}

#: 滞回：升档要越过 +(1+h)，降档要跌穿 -(1-h)，免得在阈值附近反复横跳。
HYSTERESIS = 0.05
#: 切点密度的积分窗（帧）。docx 的 dt = 100。
INTEGRAL_FRAMES = 100
#: 密度曲线的平滑窗（帧）。docx 的 movmean 窗口 50。
SMOOTH_FRAMES = 50
#: 阈值表是按这个帧率标定的；time_normalize 用它当基准做折算，换基准等于换掉整套标定。
BASE_FPS = 30

TIER_MIN = 1
TIER_MAX = 8

#: 积分阈值标定在同一条基准上（与 BASE_FPS 是同一个数，别分开改）。
INTEGRAL_BASE_FPS = BASE_FPS
#: 积分阈值的绝对参考分："中等强度画面"每帧该有的变化量（0-255 尺度）。
INTEGRAL_REF_SCORE = 4

#: 积分假切点切出来的帧，档位提 3 档（真切点是"换镜头"，假切点是"一直在变"）。
MARK_BOOST = 3

# ---------------------------------------------------------------- 画布常量

MAX_CANVAS_SIDE = 1300
MAX_IMAGE_AREA = MAX_CANVAS_SIDE * MAX_CANVAS_SIDE
_IMAGE_TOKEN_CAP = 1024
#: 地板：小于 544x544 的图**计费时**会被放大到这个面积（发送时并不放大）。
IMAGE_UPSCALE_AREA = 544 * 544
#: 默认画布像素预算 = 360k（16:9 → 800x450 约 233 token）。
DEFAULT_BUDGET = 360_000

_IMAGE_PATCH = 14
_IMAGE_DOWNSAMPLE = 3
#: 一个 token 格覆盖的像素边长（14x3）。
_IMAGE_CELL = _IMAGE_PATCH * _IMAGE_DOWNSAMPLE


def thresholds_for(curve: Optional[str]) -> List[float]:
    """名字 → 阈值表。认不出来的名字一律退回 docx，不抛（配置写错不该让整个分镜失败）。"""
    return TIER_CURVES.get(str(curve or "").strip(), LEVEL_THRESHOLDS)


def tier_side(tier) -> Optional[float]:
    """档位 → 边长（占容器宽度的比例）。0 = 自由尺寸，返回 None。"""
    t = int(round(float(tier)))
    if t == 0:
        return None
    return 1.0 / max(TIER_MIN, min(TIER_MAX, t or 1))


# ---------------------------------------------------------------- 像素 → token


def _int_div(v: int, d: int) -> int:
    return v // d


def _ceil_div(v: int, d: int) -> int:
    return (v + d - 1) // d


def _pad_to_patch(px: int) -> int:
    return _ceil_div(px, _IMAGE_PATCH) * _IMAGE_PATCH


def _grid_cells(padded: int) -> int:
    """patch 对齐（向上取整到 14 的倍数）后，这一轴有多少个 token 格。"""
    return _ceil_div(_int_div(padded, _IMAGE_PATCH), _IMAGE_DOWNSAMPLE)


def _grid_tokens(rows: int, cols: int) -> int:
    """网格 → token：每行带 1 个分隔符，另加 2 个框架 token。"""
    return rows * (cols + 1) + 2


def _project_size(width: int, height: int, cap: int):
    """一次"对齐 → 投影"：塞得下就原样，塞不下解出最大网格（宿主的闭式解）。"""
    tokens = _grid_tokens(
        _grid_cells(_pad_to_patch(height)), _grid_cells(_pad_to_patch(width))
    )
    if tokens <= cap:
        return width, height, tokens
    aspect = height / width
    ideal_w = math.sqrt((cap - 2) / aspect + 0.25) - 0.5
    solved_w = math.trunc(ideal_w)
    solved_h = math.trunc(ideal_w * aspect)
    if solved_w < 1:
        solved_w = 1
        solved_h = _int_div(cap - 2, 2)
    elif solved_h < 1:
        solved_h = 1
        solved_w = _int_div(cap - 2, solved_h) - 1
    scale = min((solved_w * _IMAGE_CELL) / width, (solved_h * _IMAGE_CELL) / height)
    bw = math.trunc((width * scale) / _IMAGE_PATCH) * _IMAGE_PATCH
    bh = math.trunc((height * scale) / _IMAGE_PATCH) * _IMAGE_PATCH
    return bw, bh, _grid_tokens(_grid_cells(bh), _grid_cells(bw))


def image_tokens(width: int, height: int, cap: int = _IMAGE_TOKEN_CAP) -> int:
    """**像素 → token**。全仓库只有这一处把尺寸换成钱，别在别处再写死一个数。

    口径（照抄宿主实现，报数 = 计费）：

    - 图先按 14px 的 patch 对齐（向上取整）；
    - 每轴再 3:1 降采样 → 一个 token 格 = 42x42 px；
    - 每行多带 1 个分隔 token，整张再加 2 个框架 token：rows x (cols + 1) + 2；
    - 超过 1024 时按长宽比解出能塞进预算的最大网格。
    """
    try:
        w = int(round(float(width) or 0))
        h = int(round(float(height) or 0))
    except (TypeError, ValueError):
        return 0
    if w <= 0 or h <= 0:
        return 0
    # 地板：计费时先按面积放大到 544x544（宿主发送时不会放大，只是这么收费）
    px = w * h
    if px < IMAGE_UPSCALE_AREA:
        scale = math.sqrt(IMAGE_UPSCALE_AREA / px)
        w = max(1, math.trunc(w * scale))
        h = max(1, math.trunc(h * scale))
    cur_w, cur_h, cur_tokens = _project_size(w, h, cap)
    for _ in range(10):
        next_w, next_h, next_tokens = _project_size(cur_w, cur_h, cap)
        if next_tokens == cur_tokens and next_w == cur_w and next_h == cur_h:
            return next_tokens
        cur_w, cur_h, cur_tokens = next_w, next_h, next_tokens
    return cur_tokens


# ---------------------------------------------------------------- 画布


def header_height(width: int) -> int:
    """顶部时间抬头的高度（像素）。只跟图宽有关。"""
    return max(18, int(round((float(width) or 0) * 0.024)))


def _snap_height_to_header(height: int, width: int) -> int:
    """把格子区高度压回"格子区 + 页眉 = 42 的整数倍"，只在溢出量 <= 高度 1.8% 时生效。"""
    hh = header_height(width)
    over = (height + hh) % _IMAGE_CELL
    gate = max(8, int(round((float(height) or 0) * 0.018)))
    if over <= 0 or over > gate:
        return height
    nxt = height - over
    if nxt < 36:
        return height
    # 只在真降价时才压：地板区（<544^2）压多少都是同一个价，白掉像素反而是亏。
    return nxt if image_tokens(width, nxt + hh) < image_tokens(width, height + hh) else height


def fit_canvas(
    aspect: float,
    max_side: int = MAX_CANVAS_SIDE,
    budget: int = DEFAULT_BUDGET,
) -> Dict[str, float]:
    """画布尺寸：面积 <= budget，且任一边不超过 max_side。

    宽度向下对齐到 42px（计费网格），只在真能降价时才对齐。
    """
    a = max(0.2, min(5.0, float(aspect) if aspect else 16 / 9))
    area = min(MAX_IMAGE_AREA, max(IMAGE_UPSCALE_AREA, float(budget or DEFAULT_BUDGET)))
    w = math.sqrt(area * a)
    h = w / a
    shrink = min(1.0, max_side / w, max_side / h)
    width = max(64, int(round(w * shrink)))
    height = _snap_height_to_header(max(36, int(round(h * shrink))), width)

    snapped = (width // _IMAGE_CELL) * _IMAGE_CELL
    if snapped >= 64:
        snap_h = _snap_height_to_header(max(36, int(round(snapped / a))), snapped)
        if image_tokens(snapped, snap_h) < image_tokens(width, height):
            return {"width": snapped, "height": snap_h, "aspect": a}
    return {"width": width, "height": height, "aspect": a}


def tier_sizes(canvas: Dict[str, float]) -> List[Dict[str, int]]:
    """每个档位在这块画布上占多少像素 —— 也就是这一档该按什么分辨率抓帧。"""
    out = []
    for t in range(TIER_MIN, TIER_MAX + 1):
        out.append(
            {
                "tier": t,
                "w": max(2, int(round(canvas["width"] / t))),
                "h": max(2, int(round(canvas["height"] / t))),
            }
        )
    return out


# ---------------------------------------------------------------- 档位曲线


def level_curve(
    duration: float,
    fps: float,
    cuts: Sequence[float] = (),
    thresholds: Optional[Sequence[float]] = None,
    hysteresis: float = HYSTERESIS,
    integral_frames: int = INTEGRAL_FRAMES,
    smooth_frames: int = SMOOTH_FRAMES,
    time_normalize: bool = True,
) -> Dict[str, object]:
    """切点密度曲线 + 逐帧档位序列。

    帧率归一化：窗宽和阈值一起按 fps / 30 折算，30fps 时三个系数都是 1
    （**行为与原版逐位一致**）；非 30fps 素材会被拉回"30fps 标定"的含义上。
    """
    if not (duration > 0):
        raise ValueError(f"duration must be > 0, got {duration}")
    rate = float(fps) if float(fps) > 0 else 30.0
    n = max(1, int(math.ceil(duration * rate)))

    # 1) 切点落到帧桶里，前缀和 O(1) 查任意窗
    thresholds = list(thresholds if thresholds is not None else LEVEL_THRESHOLDS)
    bucket = [0.0] * n
    for c in cuts:
        try:
            value = float(c)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(value) or value < 0 or value >= duration:
            continue
        bucket[min(n - 1, max(0, int(round(value * rate))))] += 1.0
    cum = [0.0] * (n + 1)
    for i in range(n):
        cum[i + 1] = cum[i] + bucket[i]

    # 帧率归一化：窗**帧数** x K，阈值 / K。30fps 时 K = 1，两式都是恒等。
    k = (rate / BASE_FPS) if time_normalize else 1.0
    th = [v / k for v in thresholds] if time_normalize else list(thresholds)

    def frames_k(v):
        return max(1, int(round(v * k)))

    # 2) 卷积 = 窗内切点数 / 窗宽（帧）→ "每帧切点概率"
    win = max(1, min(n, frames_k(integral_frames)))
    density = [0.0] * n
    half = int(math.ceil(win / 2))
    for i in range(n):
        hi = min(n, i + half)
        lo = max(0, hi - win)
        density[i] = (cum[hi] - cum[lo]) / win

    # 3) movmean 平滑
    smooth = max(1, min(n, frames_k(smooth_frames)))
    pre = [0.0] * (n + 1)
    for i in range(n):
        pre[i + 1] = pre[i] + density[i]
    smoothed = [0.0] * n
    for i in range(n):
        lo = max(0, i - smooth // 2)
        hi = min(n, lo + smooth)
        smoothed[i] = (pre[hi] - pre[lo]) / (hi - lo)

    # 4) 带滞回的状态机（照抄 docx 的 calc_levels_and_jumps）
    up = [v * (1 + hysteresis) for v in th]
    down = [v * (1 - hysteresis) for v in th]

    def count_at_least(val: float, arr: Sequence[float]) -> int:
        return sum(1 for v in arr if val >= v)

    levels = [0] * n
    cur = 1 + count_at_least(smoothed[0], up)
    levels[0] = cur
    for i in range(1, n):
        val = smoothed[i]
        if cur < TIER_MAX and val > up[cur - 1]:
            cur = 1 + count_at_least(val, up)
        elif cur > TIER_MIN and val < down[cur - 2]:
            cur = 1 + count_at_least(val, down)
        levels[i] = max(TIER_MIN, min(TIER_MAX, cur))
    return {
        "fps": rate,
        "frames": n,
        "density": density,
        "smoothed": smoothed,
        "levels": levels,
        "thresholds": th,
        "time_normalize": time_normalize,
    }


def level_at(curve: Optional[Dict[str, object]], t: float) -> int:
    """某一时刻的档位（就近取帧）。"""
    if not curve or not curve.get("levels"):
        return TIER_MIN
    levels = curve["levels"]
    fps = float(curve.get("fps") or 0) or 1.0
    i = int(round((float(t) or 0.0) * fps))
    return levels[min(len(levels) - 1, max(0, i))] or TIER_MIN

# ---------------------------------------------------------------- 策略

#: 六个省钱/画质取向。**改的是档位，不是排布** —— 排布永远按真实档位求最优。
STRATEGIES: Dict[str, dict] = {
    "full": {"bump": -1, "floor": 1, "label": "全尺寸", "note": "每帧尺寸升一档（1 档不再升）"},
    "standard": {"bump": 0, "floor": 2, "label": "标准", "note": "1 档压成 1/2 尺寸"},
    "compact": {"bump": 1, "label": "紧凑", "note": "每帧尺寸降一档"},
    # 原生：什么都不挪，按密度算出来几档就是几档（给"逐档自定义"当底座）。
    "native": {"bump": 0, "label": "原生", "note": "按密度算出来的档位原样使用"},
    # 速览：全部 1/8 档 + 不要假切点 + 扫描期按最小间隔合并切点。
    "skim": {
        "fixed": 8,
        "label": "速览",
        "note": "全部 1/8 档、无假切点、切点按 0.35s 合并",
        "no_integral": True,
        "default_scan_gap": 0.35,
    },
    # 一图：自适应最小间隔，把整段压进一张图。
    "brief": {
        "fixed": 8,
        "label": "一图",
        "note": "全部 1/8 档、自适应加大切点间隔直到装进一张图",
        "no_integral": True,
        "fit_one_sheet": True,
    },
}

#: 旧名 → 新名（原版保留一年兼容，这里直接支持，配置写旧名不会报错）。
STRATEGY_ALIASES = {
    "quality": "full",
    "balanced": "standard",
    "saver": "compact",
    "frugal": "compact",
    "thrifty": "skim",
    "ultra": "brief",
}

STRATEGY_NAMES = list(STRATEGIES.keys())
DEFAULT_STRATEGY = "compact"

#: 每种策略下"多开一张图"的代价（pack.solve 的 bin_cost）。
#: 这个数决定**档位保真度 vs 张数**的取舍。
BIN_COST = {
    "full": 0.55,
    "standard": 1.02,
    "compact": 1.5,
    "native": 1.02,
    "skim": 2.5,
    "brief": 2.5,
}

#: 可读性从差到好。调用方要比较"够不够清楚"时用它，别自己排字符串数组。
READABILITY_ORDER = ["composition", "shot", "scene", "text"]


def resolve_strategy(name) -> str:
    """把可能过时的策略名解析成当前的名字；不认识的原样返回（交给上层兜底）。"""
    key = str(name or "").strip()
    return STRATEGY_ALIASES.get(key, key)


def apply_strategy(tiers: Sequence[int], strategy=DEFAULT_STRATEGY) -> List[int]:
    """按策略整体挪档位。**补位帧（tier 0）原样保留**，因为它们没有档位可调。"""
    meta = STRATEGIES.get(resolve_strategy(strategy)) or STRATEGIES[DEFAULT_STRATEGY]
    fixed = meta.get("fixed")
    if fixed:
        return [0 if int(t) == 0 else int(fixed) for t in tiers]
    bump = int(meta.get("bump") or 0)
    floor = meta.get("floor")
    out: List[int] = []
    for t in tiers:
        n = int(t)
        if n == 0:
            out.append(0)
            continue
        v = n + bump
        if floor:
            v = max(int(floor), v)
        out.append(max(TIER_MIN, min(TIER_MAX, v)))
    return out


def apply_mark_boost(
    tiers: Sequence[int], segs: Sequence[dict], boost: int = MARK_BOOST
) -> List[int]:
    """积分假切点切出来的帧，档位提 3 档（一帧代表不了多久，给更小的格子）。

    加在 apply_strategy **之前**：策略是全局偏向，假切点的加成是内容驱动的。
    """
    out: List[int] = []
    for i, t in enumerate(tiers):
        n = int(t)
        if n == 0:
            out.append(0)
            continue
        extra = boost if (i < len(segs) and segs[i].get("via") == "mark") else 0
        out.append(max(TIER_MIN, min(TIER_MAX, n + extra)))
    return out


def apply_tier_map(tiers: Sequence[int], tier_map: Optional[dict]) -> List[int]:
    """档位映射表：最后一道闸门，接在 apply_strategy 之后（调用方说啥就是啥）。

    **没写的档位原样保留**（不是"消失"），补位帧（tier 0）不参与映射。
    """
    if not tier_map or not isinstance(tier_map, dict):
        return list(tiers)
    norm: Dict[int, int] = {}
    for k, v in tier_map.items():
        try:
            src = int(round(float(k)))
            dst = int(round(float(v)))
        except (TypeError, ValueError):
            continue
        if TIER_MIN <= src <= TIER_MAX and TIER_MIN <= dst <= TIER_MAX:
            norm[src] = dst
    if not norm:
        return list(tiers)
    return [0 if int(t) == 0 else norm.get(int(t), int(t)) for t in tiers]


def tier_histogram(tiers: Sequence[int]) -> Dict[int, int]:
    """档位分布，给清单用：{1: 2, 3: 8, 4: 5}。"""
    out: Dict[int, int] = {}
    for t in tiers:
        key = int(t)
        out[key] = out.get(key, 0) + 1
    return out


def readability_of(w: float, h: float) -> str:
    """可读性分档：清单要据此说"这格能不能认字"，而不只是报两个数字。

    口径是**像素**不是比例 —— 换画布大小不该改变"读不清"这个结论：

        text        480x270 以上，字能认
        scene       320x180 以上，能认出脸和动作
        shot        160x90 以上，能分辨"是不是同一个镜头"
        composition 再小就只是色块
    """
    w = float(w) or 0.0
    h = float(h) or 0.0
    if w >= 480 and h >= 270:
        return "text"
    if w * h >= 320 * 180:
        return "scene"
    if w * h >= 160 * 90:
        return "shot"
    return "composition"


# ---------------------------------------------------------------- 积分取帧


def integral_marks(
    duration: float,
    series: Sequence[dict] = (),
    cuts: Sequence[float] = (),
    start: float = 0.0,
    equiv_seconds: float = 6.0,
    min_gap: float = 0.8,
    skip_near_cut: float = 0.35,
    fps: Optional[float] = None,
    time_normalize: bool = True,
) -> List[float]:
    """**积分采样点（假切点）**：沿时间累加画面变化率，累够阈值就记一个点、然后清零。

    顺序上排在真切点之后：真切点先定边界（硬切不能动），假切点只在真切点之间补。

    **阈值必须是绝对值**：T = INTEGRAL_REF_SCORE x INTEGRAL_BASE_FPS x equiv_seconds。
    注意乘的是**基准帧率（30）而不是实际 fps** —— 逐帧分与 fps 成反比，sum(score) 与 fps 无关，
    乘实际 fps 会让高帧率素材的采样点直接消失。

    曾经写成"T = 全片平均每秒变化量 x equivSeconds" —— 那是错的：画面动得越厉害阈值也越高，
    两者抵消，于是不管素材多快多慢都是固定 equiv_seconds 秒一个点，积分退化成等间隔抽样。
    """
    if not (duration > 0):
        raise ValueError(f"duration must be > 0, got {duration}")
    points = [
        s
        for s in (series or ())
        if isinstance(s, dict) and s.get("t") is not None and start <= float(s["t"]) < start + duration
    ]
    points.sort(key=lambda s: float(s["t"]))
    real = sorted(float(c) for c in cuts if c is not None)
    # 真切点附近的分不参与累加：那一帧的分是"跨过这一刀"的差值（40-100），混进来会把阈值抬高。
    clean = [
        s
        for s in points
        if not any(abs(c - float(s["t"])) < skip_near_cut for c in real)
    ]
    # 缺省用 series 自身的采样率推 fps：stats 是逐帧来的，间隔就是 1/fps。
    if fps and fps > 0:
        rate = float(fps)
    elif len(points) > 1 and float(points[-1]["t"]) > float(points[0]["t"]):
        rate = (len(points) - 1) / (float(points[-1]["t"]) - float(points[0]["t"]))
    else:
        rate = 12.0
    threshold = INTEGRAL_REF_SCORE * (INTEGRAL_BASE_FPS if time_normalize else rate) * equiv_seconds
    if not (threshold > 0):
        return []

    out: List[float] = []
    acc = 0.0
    last = -float("inf")
    for point in clean:
        t = float(point["t"])
        acc += max(0.0, float(point.get("score") or 0.0))
        if acc < threshold:
            continue
        acc = 0.0                              # 触发即清零，重新积
        if t - last < min_gap:
            continue
        if any(abs(c - t) < skip_near_cut for c in real):
            continue
        out.append(round(t, 3))
        last = t
    return out


# ---------------------------------------------------------------- 帧序列


def frames_from_bounds(
    duration: float,
    cuts: Sequence[float] = (),
    marks: Sequence[float] = (),
    max_frames: int = 0,
    min_len: float = 0.08,
    start: float = 0.0,
) -> List[dict]:
    """边界 → 帧序列（**一段一帧**）。

    边界 = 真切点 + 积分假切点 + 两端。太短的段（< min_len）并进前一段：
    0.03 秒的"段"取不出有意义的画面，只会多花一次取帧。

    `` + "`max_frames <= 0`" + String.raw` = **不封顶**（默认）。给了正数才按"合并最短的段"收缩：
    快剪区的段本来就短、相邻画面也最像，合并它们的损失最小。

    每段带 `` + "`via`" + String.raw`：cut（真切点之后）/ mark（积分假切点之后）/ start（片头第一段）。
    """
    if not (duration > 0):
        raise ValueError(f"duration must be > 0, got {duration}")
    try:
        cap_value = int(max_frames or 0)
    except (TypeError, ValueError):
        cap_value = 0
    cap = max(1, cap_value) if cap_value > 0 else float("inf")

    cut_set = {round(float(c), 3) for c in cuts}
    mark_set = {round(float(m), 3) for m in marks}
    all_bounds = sorted(
        float(t)
        for t in list(cuts) + list(marks)
        if t is not None and math.isfinite(float(t)) and start < float(t) < start + duration
    )

    bounds = [start]
    for t in all_bounds:
        if t - bounds[-1] >= min_len:
            bounds.append(t)
    bounds.append(start + duration)

    segs: List[dict] = []
    for i in range(len(bounds) - 1):
        frm = bounds[i]
        to = bounds[i + 1]
        if not (to > frm):
            continue
        key = round(frm, 3)
        segs.append(
            {
                "from": frm,
                "to": to,
                "t": (frm + to) / 2,
                "cut": key in cut_set,
                "via": "cut" if key in cut_set else ("mark" if key in mark_set else "start"),
            }
        )
    if not segs:
        return [{"from": start, "to": start + duration, "t": start + duration / 2, "cut": False, "via": "start"}]

    # 合并最短段 → 直到不超过上限
    guard = 0
    while len(segs) > cap and guard < 10000:
        guard += 1
        k = 0
        for i in range(1, len(segs)):
            if (segs[i]["to"] - segs[i]["from"]) < (segs[k]["to"] - segs[k]["from"]):
                k = i
        left = segs[k - 1] if k > 0 else None
        right = segs[k + 1] if k < len(segs) - 1 else None
        pick_left = left is not None and (
            right is None or (left["to"] - left["from"]) <= (right["to"] - right["from"])
        )
        if pick_left:
            merged = {
                "from": left["from"],
                "to": segs[k]["to"],
                "t": (left["from"] + segs[k]["to"]) / 2,
                "cut": left["cut"],
                "via": left["via"],
            }
            segs[k - 1 : k + 1] = [merged]
        elif right is not None:
            merged = {
                "from": segs[k]["from"],
                "to": right["to"],
                "t": (segs[k]["from"] + right["to"]) / 2,
                "cut": segs[k]["cut"],
                "via": segs[k]["via"],
            }
            segs[k : k + 2] = [merged]
        else:
            break
    return segs


#: 至少取几帧：摄像头片段常常一个切点都没有（固定机位、说话人不动），
#: 只出 1 格等于"3 秒钟只看一个瞬间"。原版 board.js 同样默认 4。
DEFAULT_MIN_FRAMES = 4


def ensure_min_frames(segs: Sequence[dict], minimum: int) -> List[dict]:
    """段数不足时，把**最长的段**反复二等分，直到够数（或段已经短到没意义）。

    这是"固定机位"场景的兜底：一镜到底的片段靠真切点只有 1 段，
    不补就变成一格覆盖整段 —— 中间发生的事全看不见。

    只在**没给 max_frames** 时启用（与 applyStrategy 的顺序一致：先补帧，再定档位）。
    """
    if minimum <= 1:
        return list(segs)
    out = list(segs)
    guard = 0
    while len(out) < minimum and guard < 64:
        guard += 1
        idx = 0
        longest = 0.0
        for i, seg in enumerate(out):
            length = seg["to"] - seg["from"]
            if length > longest:
                longest = length
                idx = i
        if longest < 0.25:
            break                     # 段已经太短，再切没意义
        seg = out[idx]
        mid = (seg["from"] + seg["to"]) / 2
        out[idx : idx + 1] = [
            {**seg, "to": mid, "t": (seg["from"] + mid) / 2},
            {**seg, "from": mid, "t": (mid + seg["to"]) / 2, "cut": False},
        ]
    return out
