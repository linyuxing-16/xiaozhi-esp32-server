"""声纹 HTTP 接口（与 xinnan-tech/voiceprint-api 的对外契约逐字对齐）。

为什么在 xiaozhi-server 里重实现这 4 个接口：
    智控台（manager-api）通过参数 server.voice_print 里的 URL 调 voiceprint-api。
    这里在 xiaozhi-server 自己的 HTTP 端口上提供同名同格式的接口后，
    manager-api 的 Java 代码一行都不用改，用户只需把该参数指向本服务的 8003 端口。

契约（必须字符级兼容，Java 侧用 String.contains 判断响应体）：
    GET    /voiceprint/health?key=<token>   -> {"total_voiceprints":N,"status":"healthy"}
    POST   /voiceprint/register             -> {"success":true,...}
    POST   /voiceprint/identify             -> {"speaker_id":"...","score":0.77}
    DELETE /voiceprint/{speaker_id}         -> {"success":true,...}

额外的运维接口（不属于上面的对外契约，智控台不会调用）：
    GET    /voiceprint/unknown?key=<token>      -> 列出未注册说话人的自动编号
    DELETE /voiceprint/unknown/{cluster_id}     -> 删除一个自动编号
"""
from __future__ import annotations

import asyncio
import json
import secrets
import threading

import numpy as np
from aiohttp import web

from core.api.base_handler import BaseHandler

TAG = __name__

MAX_FILE_SIZE = 5 * 1024 * 1024  # 5MB，与原 voiceprint-api 的体积约束一致
DEFAULT_THRESHOLD = 0.45
# 与 core/utils/voiceprint/store.py 保持一致：单模块部署拿不到智能体 id
DEFAULT_CLUSTER_SCOPE = "default"


class VoiceprintHandler(BaseHandler):
    """声纹注册 / 识别 / 删除 / 健康检查。"""

    def __init__(self, config: dict):
        super().__init__(config)
        self._engine = None
        self._db = None
        self._ready = False
        self._init_lock = threading.Lock()
        self._init_attempted = False
        self._threshold = DEFAULT_THRESHOLD
        self._vp_config = (config or {}).get("voiceprint") or {}
        try:
            self._threshold = float(
                self._vp_config.get("similarity_threshold", DEFAULT_THRESHOLD)
            )
        except (TypeError, ValueError):
            self._threshold = DEFAULT_THRESHOLD
        # 注意：这里刻意不加载模型。引擎首次加载可能要 1~2 秒，
        # 模型缺失时还可能要下载 28MB；放在服务启动路径上会拖慢启动。
        # 改为首次请求时懒加载（见 _ensure_ready）。

    def _ensure_ready(self) -> bool:
        """懒加载引擎与底库；失败只降级，不影响主服务。"""
        if self._init_attempted:
            return self._ready
        with self._init_lock:
            if self._init_attempted:
                return self._ready
            self._init_attempted = True
            try:
                from core.utils.voiceprint.embedding import get_embedding_engine
                from core.utils.voiceprint.store import get_speaker_database

                self._engine = get_embedding_engine(self._vp_config)
                self._db = get_speaker_database(
                    self._vp_config.get("db_path") or "data/voiceprint/speakers.db"
                )
                self._ready = self._engine is not None and self._db is not None
                if self._ready:
                    self.logger.bind(tag=TAG).info(
                        f"声纹 HTTP 接口已就绪（特征维度={self._engine.dim}，"
                        f"阈值={self._threshold}）"
                    )
                else:
                    self.logger.bind(tag=TAG).warning(
                        "声纹 HTTP 接口未就绪（引擎或底库不可用），接口将返回 503"
                    )
            except Exception as exc:  # noqa: BLE001 - 接口不可用不能影响主服务
                self.logger.bind(tag=TAG).warning(f"声纹 HTTP 接口初始化失败: {exc}")
            return self._ready

    # ------------------------------------------------------------------ 工具
    def _token(self) -> str:
        server = (self.config or {}).get("server") or {}
        return str(server.get("auth_key") or "")

    def _check_bearer(self, request) -> bool:
        """校验 Authorization: Bearer <token>（注册/识别/删除用）。"""
        expected = self._token()
        if not expected:
            return False
        header = request.headers.get("Authorization", "")
        if not header.startswith("Bearer "):
            return False
        return secrets.compare_digest(header[7:].strip(), expected)

    def _check_query_key(self, request) -> bool:
        """校验 ?key=<token>（health 接口用，与 voiceprint-api 保持一致）。"""
        expected = self._token()
        if not expected:
            return False
        return secrets.compare_digest(request.query.get("key", ""), expected)

    def _json(self, payload: dict, status: int = 200) -> web.Response:
        response = web.Response(
            text=json.dumps(payload, ensure_ascii=False),
            content_type="application/json",
            status=status,
        )
        self._add_cors_headers(response)
        return response

    async def handle_options(self, request):
        """声纹接口的预检请求（需要放行 DELETE）。"""
        response = web.Response(body=b"", content_type="text/plain")
        self._add_cors_headers(response)
        response.headers["Access-Control-Allow-Methods"] = "GET, POST, DELETE, OPTIONS"
        return response

    async def _parse_multipart(self, request) -> tuple[dict, bytes]:
        """一次性解析 multipart，返回 (普通字段, WAV 字节)。

        注意：request.post() 会读完整个请求体，因此普通字段与文件必须在
        同一次解析里一起取出，不能分两次调用（第二次会拿到空 body）。
        """
        try:
            post = await request.post()
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"请求体解析失败: {exc}") from exc

        fields = {
            key: str(value)
            for key, value in post.items()
            if not hasattr(value, "file")
        }

        file_field = post.get("file")
        if file_field is None or not hasattr(file_field, "file"):
            raise ValueError("缺少音频文件字段 file")

        filename = (getattr(file_field, "filename", "") or "").lower()
        if not filename.endswith(".wav"):
            raise ValueError("只支持WAV格式音频文件")

        audio_bytes = file_field.file.read()
        if not audio_bytes:
            raise ValueError("音频文件为空")
        if len(audio_bytes) > MAX_FILE_SIZE:
            raise ValueError(f"音频文件超过 {MAX_FILE_SIZE // 1024 // 1024}MB 限制")
        return fields, audio_bytes

    # ------------------------------------------------------------- 各接口实现
    async def handle_health(self, request):
        if not self._check_query_key(request):
            return self._json({"detail": "密钥验证失败"}, status=401)
        # 健康检查也懒加载：智控台保存 URL 时会打这个接口，正好借此确认模型可用
        await asyncio.to_thread(self._ensure_ready)
        try:
            count = await asyncio.to_thread(self._db.count) if self._db else 0
        except Exception as exc:  # noqa: BLE001
            self.logger.bind(tag=TAG).error(f"获取声纹统计失败: {exc}")
            return self._json({"detail": f"获取统计信息失败: {exc}"}, status=500)
        return self._json({"total_voiceprints": count, "status": "healthy"})

    async def handle_register(self, request):
        if not self._check_bearer(request):
            return self._json({"detail": "认证失败"}, status=401)
        if not await asyncio.to_thread(self._ensure_ready):
            return self._json({"detail": "声纹引擎未就绪"}, status=503)

        try:
            fields, audio_bytes = await self._parse_multipart(request)
        except ValueError as exc:
            return self._json({"detail": str(exc)}, status=400)

        speaker_id = (fields.get("speaker_id") or "").strip()
        if not speaker_id:
            return self._json({"detail": "speaker_id 不能为空"}, status=400)

        try:
            embedding = await asyncio.to_thread(
                self._engine.embed_wav_bytes, audio_bytes
            )
            ok = await asyncio.to_thread(self._db.upsert, speaker_id, embedding)
        except ValueError as exc:
            return self._json({"detail": str(exc)}, status=400)
        except Exception as exc:  # noqa: BLE001
            self.logger.bind(tag=TAG).error(f"声纹注册失败 {speaker_id}: {exc}")
            return self._json({"detail": f"声纹注册失败: {exc}"}, status=500)

        if not ok:
            return self._json({"detail": "声纹注册失败"}, status=500)
        self.logger.bind(tag=TAG).info(f"声纹已登记: {speaker_id}")
        return self._json({"success": True, "msg": f"已登记: {speaker_id}"})

    async def handle_identify(self, request):
        if not self._check_bearer(request):
            return self._json({"detail": "认证失败"}, status=401)
        if not await asyncio.to_thread(self._ensure_ready):
            return self._json({"detail": "声纹引擎未就绪"}, status=503)

        started = asyncio.get_event_loop().time()
        try:
            fields, audio_bytes = await self._parse_multipart(request)
        except ValueError as exc:
            return self._json({"detail": str(exc)}, status=400)

        raw_ids = fields.get("speaker_ids") or ""
        candidate_ids = [x.strip() for x in raw_ids.split(",") if x.strip()]
        if not candidate_ids:
            return self._json({"detail": "候选说话人ID不能为空"}, status=400)

        try:
            embedding = await asyncio.to_thread(
                self._engine.embed_wav_bytes, audio_bytes
            )
            # 必须返回原始最高分（即使低于阈值），
            # 因为智控台用 score > 0.5 判断「这个声音是否已被注册过」
            speaker_id, score = await asyncio.to_thread(
                self._db.match,
                np.asarray(embedding, dtype=np.float32),
                candidate_ids,
                self._threshold,
            )
        except ValueError as exc:
            return self._json({"detail": str(exc)}, status=400)
        except Exception as exc:  # noqa: BLE001
            self.logger.bind(tag=TAG).error(f"声纹识别失败: {exc}")
            return self._json({"detail": f"声纹识别失败: {exc}"}, status=500)

        elapsed = asyncio.get_event_loop().time() - started
        self.logger.bind(tag=TAG).info(
            f"声纹识别请求完成，耗时 {elapsed:.3f}s，"
            f"结果={speaker_id or '(未匹配)'}，分数={score:.4f}"
        )
        return self._json(
            {"speaker_id": speaker_id or "", "score": round(float(score), 6)}
        )

    async def handle_delete(self, request):
        if not self._check_bearer(request):
            return self._json({"detail": "认证失败"}, status=401)
        if not await asyncio.to_thread(self._ensure_ready):
            return self._json({"detail": "声纹引擎未就绪"}, status=503)

        speaker_id = request.match_info.get("speaker_id", "")
        try:
            ok = await asyncio.to_thread(self._db.delete, speaker_id)
        except Exception as exc:  # noqa: BLE001
            self.logger.bind(tag=TAG).error(f"删除声纹失败 {speaker_id}: {exc}")
            return self._json({"detail": f"删除声纹失败: {exc}"}, status=500)

        if not ok:
            return self._json({"detail": f"未找到说话人: {speaker_id}"}, status=404)
        self.logger.bind(tag=TAG).info(f"声纹已删除: {speaker_id}")
        return self._json({"success": True, "msg": f"已删除: {speaker_id}"})

    # ------------------------------------------------ 未注册说话人自动编号
    #
    # 这两个接口只服务于排查/清理，不参与 /voiceprint 的注册识别契约：
    # - 自动编号是 voiceprint.unknown_mode=cluster 时本地生成的临时身份；
    # - 智控台不需要知道它们，所以不放进 register/identify 的字段里。
    def _cluster_scope(self) -> str:
        return str(
            (self._vp_config or {}).get("agent_id") or ""
        ).strip() or DEFAULT_CLUSTER_SCOPE

    async def handle_unknown_list(self, request):
        """列出当前作用域下的自动编号（供运维确认「这个 id 是谁」）。"""
        if not self._check_query_key(request):
            return self._json({"detail": "密钥验证失败"}, status=401)
        if not await asyncio.to_thread(self._ensure_ready):
            return self._json({"detail": "声纹引擎未就绪"}, status=503)

        scope = self._cluster_scope()
        try:
            clusters = await asyncio.to_thread(self._db.list_clusters, scope)
        except Exception as exc:  # noqa: BLE001
            self.logger.bind(tag=TAG).error(f"获取自动编号列表失败: {exc}")
            return self._json({"detail": f"获取自动编号列表失败: {exc}"}, status=500)

        return self._json(
            {
                "total": len(clusters),
                "scope": scope,
                "unknown_mode": str(
                    (self._vp_config or {}).get("unknown_mode") or "off"
                ).lower(),
                "clusters": [
                    {
                        "cluster_id": item["cluster_id"],
                        "seen_count": item["seen_count"],
                        "last_seen_at": item["last_seen_at"],
                        "created_at": item["created_at"],
                    }
                    for item in clusters
                ],
            }
        )

    async def handle_unknown_delete(self, request):
        """删除一个自动编号（不传 scope 时用当前配置的作用域）。"""
        if not self._check_bearer(request):
            return self._json({"detail": "认证失败"}, status=401)
        if not await asyncio.to_thread(self._ensure_ready):
            return self._json({"detail": "声纹引擎未就绪"}, status=503)

        cluster_id = request.match_info.get("cluster_id", "")
        scope = self._cluster_scope()
        try:
            ok = await asyncio.to_thread(self._db.delete_cluster, scope, cluster_id)
        except Exception as exc:  # noqa: BLE001
            self.logger.bind(tag=TAG).error(f"删除自动编号失败 {cluster_id}: {exc}")
            return self._json({"detail": f"删除自动编号失败: {exc}"}, status=500)

        if not ok:
            return self._json(
                {"detail": f"未找到自动编号: {cluster_id}"}, status=404
            )
        self.logger.bind(tag=TAG).info(f"自动编号已删除: {scope}/{cluster_id}")
        return self._json({"success": True, "msg": f"已删除: {cluster_id}"})
