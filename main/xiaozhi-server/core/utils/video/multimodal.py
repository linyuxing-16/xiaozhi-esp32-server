"""多模态消息组装（用户说话段 + 小智输出段）。

## 三种投喂形态（由 `video.multimodal.mode` 决定）

1. **video_url（旧行为，默认兼容）**：整段视频原样以 `video_url` 内容块 + base64 内联发出：

       {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,<...>"}}

   不设体积上限、不截断、不降码率。只有"支持视频的网关"（如 minimax-m3）能消费。

2. **storyboard（新能力）**：把视频压成 1-2 张**宫格图** + 一份**时间码清单**，
   以标准 `image_url` 内容块发出。普通视觉模型（GPT-4o / Qwen-VL / GLM-4V / 本地 vLLM）
   都能读，token 也从"按视频比特数"变成"每张图约 233 token"。

3. **off**：只发 ASR 文本，不发任何画面。

## 内存

base64 按块拼接，避免同时持有"原始 + 完整 base64"两份大对象造成内存峰值翻倍。
"""
from __future__ import annotations

import base64
import os
from typing import Any, Dict, List, Optional, Sequence

from config.logger import setup_logging

TAG = __name__
logger = setup_logging()

CHUNK_SIZE = 3 * 1024 * 1024  # 3MB 原始字节 -> 约 4MB base64


def guess_mime(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    return {
        ".mp4": "video/mp4",
        ".m4v": "video/mp4",
        ".webm": "video/webm",
        ".mov": "video/quicktime",
        ".mkv": "video/x-matroska",
    }.get(ext, "video/mp4")


def guess_image_mime(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    return {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".webp": "image/webp",
    }.get(ext, "image/jpeg")


def file_to_base64(path: str, chunk_size: int = CHUNK_SIZE) -> str:
    """分块读取并 base64 编码（避免 2 倍内存峰值）。

    关键：base64 以 3 字节为一组，块大小必须是 3 的倍数，否则块边界会插入
    填充符 `=` 导致拼接结果错误。这里先对齐块大小，并把余数字节留到下一轮。
    """
    chunk_size = max(3, chunk_size - (chunk_size % 3))
    parts: List[str] = []
    remainder = b""
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            chunk = remainder + chunk
            usable = len(chunk) - (len(chunk) % 3)
            if usable:
                parts.append(base64.b64encode(chunk[:usable]).decode("ascii"))
            remainder = chunk[usable:]
    if remainder:
        parts.append(base64.b64encode(remainder).decode("ascii"))
    return "".join(parts)


def video_data_url(path: str, mime: Optional[str] = None) -> str:
    """生成本地视频的 data URL。"""
    mime = mime or guess_mime(path)
    return f"data:{mime};base64,{file_to_base64(path)}"


def video_url_block(path: str, mime: Optional[str] = None) -> Dict[str, Any]:
    """构造 OpenAI 兼容网关的 video_url 内容块（原样内联）。"""
    return {"type": "video_url", "video_url": {"url": video_data_url(path, mime)}}


def image_data_url(path: str, mime: Optional[str] = None) -> str:
    """生成本地图片的 data URL。

    短视频兜底路径用：上游网关对 <0.5s 的 mp4 会 400 拒绝（code 11133），
    但接受 image_url 图片块，因此把短视频按 0.1s 抽帧后以图片形式发送。
    """
    mime = mime or guess_image_mime(path)
    return f"data:{mime};base64,{file_to_base64(path)}"


def image_url_block(path: str, mime: Optional[str] = None) -> Dict[str, Any]:
    """构造 OpenAI 兼容网关的 image_url 内容块。"""
    return {"type": "image_url", "image_url": {"url": image_data_url(path, mime)}}


def text_block(text: str) -> Dict[str, Any]:
    return {"type": "text", "text": text or ""}


def analysis_to_text(attachments: Sequence[dict]) -> str:
    """把逐帧结构化结果压成一段可供 LLM 阅读的文本（不替代视频本身）。"""
    lines: List[str] = []
    for attachment in attachments:
        if not isinstance(attachment, dict):
            continue
        kind = attachment.get("kind", "video")
        label = "用户说话" if kind == "user" else "小智说话"
        analysis = attachment.get("analysis") or {}
        stats = analysis.get("stats") or {}
        frames = analysis.get("frames") or []
        persons: Dict[int, dict] = {}
        for frame in frames:
            for person in frame.get("persons") or []:
                pid = person.get("person_id")
                if pid is None:
                    continue
                record = persons.setdefault(
                    pid, {"face_id": None, "speaking_frames": 0, "frames": 0}
                )
                record["frames"] += 1
                if person.get("speaking"):
                    record["speaking_frames"] += 1
                if person.get("face_id"):
                    record["face_id"] = person["face_id"]
        if not persons:
            lines.append(f"[{label}视频] 画面中未检出人物")
            continue
        parts = []
        for pid, record in sorted(persons.items()):
            face = record["face_id"] or "未露出可识别人脸"
            parts.append(
                f"人物{pid}（人脸:{face}，说话帧 {record['speaking_frames']}/{record['frames']}）"
            )
        lines.append(
            f"[{label}视频] 共 {len(frames)} 帧，检出 {len(persons)} 人：" + "；".join(parts)
        )
    return "\n".join(lines)


def build_content_blocks(
    text: str, attachments: Sequence[dict], mode: str = "video_url"
) -> List[Dict[str, Any]]:
    """把一条消息组装成 OpenAI 兼容的 content 数组。

    顺序：文本块在前，然后按 attachments 顺序插入媒体块（调用方保证小智输出段在用户说话段之前），
    最后是视觉分析摘要与分镜清单。

    附件类型分流（attachment["type"]）：

    - "video"：mode == "video_url" 时发 video_url 内容块 + base64 内联（原样发送）；
      mode == "storyboard" 时**忽略该附件**（同一轮会有 storyboard 附件替代）；
      mode == "off" 时同样忽略。
    - "image"：image_url 内容块（短视频兜底：<0.5s 的 mp4 会被上游 400 拒绝，
      改为每 0.1s 抽一帧发图片）。
    - "storyboard"：分镜宫格图（image_url 块）+ 清单（文本块）。
    """
    mode = str(mode or "video_url").strip().lower()
    blocks: List[Dict[str, Any]] = []
    if text:
        blocks.append(text_block(text))
    manifests: List[str] = []
    for attachment in attachments or []:
        if not isinstance(attachment, dict):
            continue
        kind = str(attachment.get("type") or "video").lower()
        # 分镜附件：可能有多张图 + 一份清单，清单最后统一拼成一个文本块
        if kind == "storyboard":
            if mode == "off":
                continue
            manifest = attachment.get("manifest")
            if manifest:
                manifests.append(str(manifest))
            for path in attachment.get("images") or ():
                if not path or not os.path.exists(path):
                    logger.bind(tag=TAG).warning(f"[video] 分镜图不存在，跳过: {path}")
                    continue
                try:
                    blocks.append(image_url_block(path))
                except OSError as exc:
                    logger.bind(tag=TAG).error(f"[video] 读取分镜图失败 {path}: {exc}")
            continue
        if mode == "off":
            continue
        # 分镜模式下不再发原始视频块：由同轮的 storyboard 附件替代
        if kind == "video" and mode == "storyboard":
            continue
        path = attachment.get("path")
        if not path:
            continue
        if not os.path.exists(path):
            logger.bind(tag=TAG).warning(f"[video] 附件不存在，跳过: {path}")
            continue
        try:
            if kind == "image":
                blocks.append(image_url_block(path))
            else:
                blocks.append(video_url_block(path))
        except OSError as exc:
            logger.bind(tag=TAG).error(f"[video] 读取附件失败 {path}: {exc}")
    if mode != "off":
        # off 的契约是"只发 ASR 文本"：连视觉分析摘要也不带，
        # 否则模型会收到"检出 2 人、人物1 在说话"这类描述却没有对应画面可看。
        summary = analysis_to_text(attachments or [])
        if summary:
            blocks.append(text_block(summary))
    if manifests:
        blocks.append(text_block("\n\n".join(manifests)))
    return blocks


def storyboard_attachment(images: Sequence[str], manifest: str, kind: str) -> Dict[str, Any]:
    """构造一个分镜附件（供 RoundArtifacts.attachments 使用）。

    images 为 PNG 路径列表；manifest 是带时间码的清单文本；kind 为 "user" / "tts"。
    """
    return {
        "type": "storyboard",
        "kind": kind,
        "images": list(images or ()),
        "manifest": manifest or "",
    }


def resolve_mode(config: Optional[dict], supports_video: bool) -> str:
    """把 video.multimodal.mode 解析成实际生效的模式（video_url / storyboard / off）。

    auto：供应商声明 supports_video 时走 video_url（保持旧行为），否则走 storyboard。
    认不出来的值一律退回 video_url —— 配置写错不该改变历史行为。
    """
    raw = str(((config or {}).get("multimodal") or {}).get("mode") or "auto").strip().lower()
    if raw in ("video_url", "storyboard", "off"):
        return raw
    return "video_url" if supports_video else "storyboard"
