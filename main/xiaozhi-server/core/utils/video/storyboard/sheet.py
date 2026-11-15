"""拼图：把已抓好的帧按**可变矩形**贴到画布上，再烧上格子编号。

移植自 dsh-video-storyboard/src/storyboard/sheet.js（Apache-2.0）的绘制部分。

## 为什么不用 cv2.putText 画编号

原版的理由同样适用于这里：

- `` + "`cv2.putText`" + String.raw` 依赖 Hershey 字体，小字号在 H.264/WebP 二次压缩后先糊掉；
- 编号只有 0-9 和几个符号，用内置 5x7 点阵放大（整数倍）边缘绝对锐利，压缩后最抗糊；
- 不需要字体文件、不需要 fontconfig、跨平台行为完全一致。

## 布局约定（与 pack.py 一致）

- 每格按 cover 方式缩放裁切（不变形，溢出部分裁掉）—— 缩放发生在**取帧那一步**，这里只搬运；
- 格子之间留 1px 缝（画布底色透出来），否则小格子会连成一片。
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

BACKGROUND = (18, 18, 20)
PAD_FILL = (42, 42, 46)
PAD_GLYPH = (110, 110, 116)
BADGE_FG = (255, 235, 59)
#: 格子之间的缝（像素）。1px 就够把相邻小格分开，再宽就吃掉画面。
SEAM = 1

#: 5x7 点阵，只有 0-9 与时间码要用的 : /。-。scale 必须是整数，保证放大后边缘锐利。
DIGITS: Dict[str, List[str]] = {
    "0": ["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
    "1": ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
    "2": ["01110", "10001", "00001", "00010", "00100", "01000", "11111"],
    "3": ["11111", "00010", "00100", "00010", "00001", "10001", "01110"],
    "4": ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
    "5": ["11111", "10000", "11110", "00001", "00001", "10001", "01110"],
    "6": ["00110", "01000", "10000", "11110", "10001", "10001", "01110"],
    "7": ["11111", "00001", "00010", "00100", "01000", "01000", "01000"],
    "8": ["01110", "10001", "10001", "01110", "10001", "10001", "01110"],
    "9": ["01110", "10001", "10001", "01111", "00001", "00010", "01100"],
    ":": ["00000", "00100", "00100", "00000", "00100", "00100", "00000"],
    "/": ["00001", "00010", "00010", "00100", "01000", "01000", "10000"],
}

DIGIT_W = 5
DIGIT_H = 7


def fill_rect(
    buf: np.ndarray,
    width: int,
    height: int,
    x: int,
    y: int,
    w: int,
    h: int,
    color: Sequence[int],
    alpha: float = 1.0,
) -> None:
    """在 RGB 画布上填一块矩形（支持 alpha 混合）。buf 形状为 (height, width, 3)。"""
    x0 = max(0, x)
    y0 = max(0, y)
    x1 = min(width, x + w)
    y1 = min(height, y + h)
    if x1 <= x0 or y1 <= y0:
        return
    r, g, b = color[0], color[1], color[2]
    if alpha >= 1.0:
        buf[y0:y1, x0:x1, 0] = r
        buf[y0:y1, x0:x1, 1] = g
        buf[y0:y1, x0:x1, 2] = b
    else:
        region = buf[y0:y1, x0:x1, :]
        region[..., 0] = np.clip(region[..., 0] * (1 - alpha) + r * alpha, 0, 255)
        region[..., 1] = np.clip(region[..., 1] * (1 - alpha) + g * alpha, 0, 255)
        region[..., 2] = np.clip(region[..., 2] * (1 - alpha) + b * alpha, 0, 255)


def draw_glyphs(
    buf: np.ndarray,
    width: int,
    height: int,
    text: str,
    x: int,
    y: int,
    scale: int,
    color: Sequence[int],
) -> Dict[str, int]:
    """用点阵字形画一个字符串（0-9 与 - : /，空格只走位），返回实际占用尺寸。"""
    cursor = x
    for ch in str(text):
        if ch == " ":
            cursor += (DIGIT_W + 1) * scale
            continue
        if ch == "-":
            fill_rect(
                buf, width, height,
                cursor, y + int(DIGIT_H * scale * 0.6),
                DIGIT_W * scale, max(1, scale), color,
            )
            cursor += (DIGIT_W + 1) * scale
            continue
        glyph = DIGITS.get(ch)
        if not glyph:
            continue
        for row in range(DIGIT_H):
            for col in range(DIGIT_W):
                if glyph[row][col] == "1":
                    fill_rect(
                        buf, width, height,
                        cursor + col * scale, y + row * scale,
                        scale, scale, color,
                    )
        cursor += (DIGIT_W + 1) * scale
    return {"width": cursor - x, "height": DIGIT_H * scale}


def draw_glyphs_outlined(
    buf: np.ndarray,
    width: int,
    height: int,
    text: str,
    x: int,
    y: int,
    scale: int,
    fg: Sequence[int],
    outline: Sequence[int] = (0, 0, 0),
    dist: int = 1,
) -> None:
    """带描边的点阵字：先在 8 个方向画深色，再叠彩色，保证在亮/暗画面上都看得清。"""
    for dx, dy in (
        (-dist, 0), (dist, 0), (0, -dist), (0, dist),
        (-dist, -dist), (dist, -dist), (-dist, dist), (dist, dist),
    ):
        draw_glyphs(buf, width, height, text, x + dx, y + dy, scale, outline)
    draw_glyphs(buf, width, height, text, x, y, scale, fg)


def badge_scale(width: int) -> int:
    """编号的字号（点阵整数倍）。

    原版盲测结论：**scale 3 是可靠下限**，scale 2 会把 86 读成 88（5x7 点阵里 6 和 8 只差两个像素）。
    所以画布 800 宽也保底 3，上限 5（再大就在小格上喧宾夺主）。
    """
    return max(3, min(5, int(round(width / 280.0))))


def draw_badge_plain(
    buf: np.ndarray,
    width: int,
    height: int,
    x: int,
    y: int,
    label,
    scale: int,
) -> Dict[str, int]:
    """无底版编号：只有描边数字，不画黑框（黑底在小格上视觉噪音太大）。"""
    text = str(label)
    draw_glyphs_outlined(buf, width, height, text, x, y, scale, BADGE_FG, (0, 0, 0), max(1, int(round(scale / 2))))
    return {"w": len(text) * (DIGIT_W + 1) * scale, "h": DIGIT_H * scale}


def draw_padding(
    buf: np.ndarray,
    width: int,
    height: int,
    x: int,
    y: int,
    cell_w: int,
    cell_h: int,
) -> None:
    """空位：灰底 + 居中横杠，且绝对不编号。"""
    fill_rect(buf, width, height, x, y, cell_w, cell_h, PAD_FILL)
    bar_w = max(6, int(round(cell_w * 0.32)))
    bar_h = max(2, int(round(cell_h * 0.03)))
    fill_rect(
        buf, width, height,
        x + int(round((cell_w - bar_w) / 2)), y + int(round((cell_h - bar_h) / 2)),
        bar_w, bar_h, PAD_GLYPH,
    )


def blit(
    dst: np.ndarray,
    dst_w: int,
    dst_h: int,
    x: int,
    y: int,
    cell_w: int,
    cell_h: int,
    src: np.ndarray,
    src_w: Optional[int] = None,
) -> None:
    """把一张 RGB 图贴到目标缓冲区的 (x,y)，占 cell_w x cell_h。

    src_w 是**源图自己的行宽**。黑场格会取一张只占半格的小图（宽度就是 cell_w/2），
    靠它才能按小图的行宽正确拷贝 —— 否则每行都会错位成斜的。
    """
    src_w = src_w or cell_w
    if src.size < src_w * cell_h * 3:
        raise ValueError(f"frame buffer too small: {src.size} < {src_w * cell_h * 3}")
    # 源图形状是 (src_h, src_w, 3)；只取左上角 cell_w x cell_h 那块（尺寸已由调用方保证一致）
    block = src[:cell_h, :cell_w, :]
    for row in range(block.shape[0]):
        dy = y + row
        if dy < 0 or dy >= dst_h:
            continue
        dst[dy, x : x + block.shape[1], :] = block[row, :, :]


def compose_packed(
    frames: Sequence[Optional[np.ndarray]],
    rects: Sequence[dict],
    width: int,
    height: int,
    burn: str = "index",
    seam: int = SEAM,
) -> np.ndarray:
    """把已经抓好的帧按**可变矩形**拼成一张画布（RGB uint8，形状 (height, width, 3)）。

    与固定网格的区别：矩形来自 `` + "`pack.to_rects()`" + String.raw`（归一化 → 像素），每格大小可以不同。
    帧的尺寸必须**正好等于该格**（pw x ph）—— 缩放已经在取帧那一步做完，这里只搬运。
    """
    buf = np.zeros((height, width, 3), dtype=np.uint8)
    buf[..., 0] = BACKGROUND[0]
    buf[..., 1] = BACKGROUND[1]
    buf[..., 2] = BACKGROUND[2]

    # 第一轮：贴画面。留 1px 缝（右/下），底色透出来就是分隔线。
    for i, rect in enumerate(rects):
        frame = frames[i] if i < len(frames) else None
        cw = max(1, int(rect["pw"]) - seam)
        ch = max(1, int(rect["ph"]) - seam)
        if frame is None:
            draw_padding(buf, width, height, int(rect["px"]), int(rect["py"]), cw, ch)
            continue
        blit(buf, width, height, int(rect["px"]), int(rect["py"]), cw, ch, frame, frame.shape[1])

    # 排布留白铺灰条：每一行最后一个格子的右边、以及画布底部没被占的部分。
    # 纯黑的空白看起来像渲染失败，灰底 + 横杠才读得出"这里就是空的"。
    lines: Dict[int, List[dict]] = {}
    for rect in rects:
        lines.setdefault(int(rect["py"]), []).append(rect)
    for py_value, group in lines.items():
        right = max(int(r["px"]) + int(r["pw"]) for r in group)
        row_h = max(int(r["ph"]) for r in group)
        if width - right > 8:
            draw_padding(buf, width, height, right, py_value, width - right, row_h)
    bottom = max((int(r["py"]) + int(r["ph"]) for r in rects), default=0)
    if height - bottom > 8:
        draw_padding(buf, width, height, 0, bottom, width, height - bottom)

    # 第二轮：编号。**单独一轮**，否则后画的格子会盖掉前一格伸出来的描边。
    # 两条规则：
    #   1. 6 档及以上（1/6…1/8）用 scale 2：格子只有 100px 宽，scale 3 的两位数要占 1/3；
    #   2. 积分假切点的格子不编号：它不是"换镜头"，编号会让模型以为那是独立镜头。
    if burn != "none":
        base = badge_scale(width)
        for i, rect in enumerate(rects):
            if i >= len(frames) or frames[i] is None:
                continue
            if rect.get("via") == "mark":
                continue
            scale = min(2, base) if int(rect.get("t") or 0) >= 6 else base
            draw_badge_plain(
                buf, width, height,
                int(rect["px"]) + 2, int(rect["py"]) + 1,
                rect["index"], scale,
            )
    return buf


def cover_resize(image_bgr: np.ndarray, cell_w: int, cell_h: int) -> np.ndarray:
    """**cover 方式缩放**：先按目标比例居中裁掉多余的一边，再缩放到 (cell_w, cell_h)。

    等价于原版 ffmpeg 的 `` + "`scale=...:force_original_aspect_ratio=increase,crop=...`" + String.raw`：
    只缩不裁会把画面拉变形（格子比例与源画面比例通常不同）。

    返回 RGB（供 compose_packed 用）。
    """
    import cv2

    src_h, src_w = image_bgr.shape[:2]
    if src_w <= 0 or src_h <= 0:
        return np.zeros((cell_h, cell_w, 3), dtype=np.uint8)
    scale = max(cell_w / src_w, cell_h / src_h)
    new_w = max(cell_w, int(round(src_w * scale)))
    new_h = max(cell_h, int(round(src_h * scale)))
    resized = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
    x0 = max(0, (new_w - cell_w) // 2)
    y0 = max(0, (new_h - cell_h) // 2)
    cropped = resized[y0 : y0 + cell_h, x0 : x0 + cell_w]
    if cropped.shape[0] != cell_h or cropped.shape[1] != cell_w:
        cropped = cv2.resize(cropped, (cell_w, cell_h), interpolation=cv2.INTER_AREA)
    # BGR -> RGB（compose_packed 与 encode_png 都按 RGB 口径）
    return np.ascontiguousarray(cropped[:, :, ::-1])


def encode_png(rgb: np.ndarray, compression: int = 3) -> Optional[bytes]:
    """RGB 画布 → PNG 字节。

    用 PNG 而不是 JPEG：分镜图要保住编号的锐利边缘，而下游（网关/视觉模型）还会再压一次，
    无损一次再压比"压两次"清楚得多。`` + "`compression=3`" + String.raw` 是速度与体积的折中。
    """
    try:
        import cv2
    except ImportError:
        return None
    ok, buf = cv2.imencode(
        ".png", np.ascontiguousarray(rgb[:, :, ::-1]),
        [int(cv2.IMWRITE_PNG_COMPRESSION), int(compression)],
    )
    if not ok:
        return None
    return bytes(buf.tobytes())
