import asyncio
from aiohttp import web
from config.logger import setup_logging
from core.api.ota_handler import OTAHandler
from core.api.vision_handler import VisionHandler
from core.api.voiceprint_handler import VoiceprintHandler

TAG = __name__


class SimpleHttpServer:
    def __init__(self, config: dict):
        self.config = config
        self.logger = setup_logging()
        self.ota_handler = OTAHandler(config)
        self.vision_handler = VisionHandler(config)
        # 声纹接口：替代独立的 voiceprint-api 服务，供智控台注册/识别/删除声纹
        self.voiceprint_handler = VoiceprintHandler(config)

    def _get_websocket_url(self, local_ip: str, port: int) -> str:
        """获取websocket地址

        Args:
            local_ip: 本地IP地址
            port: 端口号

        Returns:
            str: websocket地址
        """
        server_config = self.config["server"]
        websocket_config = server_config.get("websocket")

        if websocket_config and "你" not in websocket_config:
            return websocket_config
        else:
            return f"ws://{local_ip}:{port}/xiaozhi/v1/"

    async def start(self):
        try:
            server_config = self.config["server"]
            read_config_from_api = self.config.get("read_config_from_api", False)
            host = server_config.get("ip", "0.0.0.0")
            port = int(server_config.get("http_port", 8003))

            if port:
                # client_max_size：aiohttp 默认只允许 1MB 请求体，
                # 而声纹注册要上传 WAV（上限 5MB），所以放宽到 8MB 留余量。
                app = web.Application(client_max_size=8 * 1024 * 1024)

                if not read_config_from_api:
                    # 如果没有开启智控台，只是单模块运行，就需要再添加简单OTA接口，用于下发websocket接口
                    app.add_routes(
                        [
                            web.get("/xiaozhi/ota/", self.ota_handler.handle_get),
                            web.post("/xiaozhi/ota/", self.ota_handler.handle_post),
                            web.options(
                                "/xiaozhi/ota/", self.ota_handler.handle_options
                            ),
                            # 下载接口，仅提供 data/bin/*.bin 下载
                            web.get(
                                "/xiaozhi/ota/download/{filename}",
                                self.ota_handler.handle_download,
                            ),
                            web.options(
                                "/xiaozhi/ota/download/{filename}",
                                self.ota_handler.handle_options,
                            ),
                        ]
                    )
                # 添加路由
                app.add_routes(
                    [
                        web.get("/mcp/vision/explain", self.vision_handler.handle_get),
                        web.post(
                            "/mcp/vision/explain", self.vision_handler.handle_post
                        ),
                        web.options(
                            "/mcp/vision/explain", self.vision_handler.handle_options
                        ),
                    ]
                )
                # 声纹接口（与 voiceprint-api 契约一致）：
                # 智控台只需把参数 server.voice_print 指向本服务的该端口即可。
                app.add_routes(
                    [
                        web.get("/voiceprint/health", self.voiceprint_handler.handle_health),
                        web.post(
                            "/voiceprint/register",
                            self.voiceprint_handler.handle_register,
                        ),
                        web.post(
                            "/voiceprint/identify",
                            self.voiceprint_handler.handle_identify,
                        ),
                        # 未注册说话人自动编号的运维接口：必须注册在
                        # /voiceprint/{speaker_id} 之前，避免被通配路由吞掉。
                        web.get(
                            "/voiceprint/unknown",
                            self.voiceprint_handler.handle_unknown_list,
                        ),
                        web.delete(
                            "/voiceprint/unknown/{cluster_id}",
                            self.voiceprint_handler.handle_unknown_delete,
                        ),
                        web.delete(
                            "/voiceprint/{speaker_id}",
                            self.voiceprint_handler.handle_delete,
                        ),
                        web.options(
                            "/voiceprint/{tail:.*}",
                            self.voiceprint_handler.handle_options,
                        ),
                    ]
                )

                # 运行服务
                runner = web.AppRunner(app)
                await runner.setup()
                site = web.TCPSite(runner, host, port)
                await site.start()

                # 保持服务运行
                while True:
                    await asyncio.sleep(3600)  # 每隔 1 小时检查一次
        except Exception as e:
            self.logger.bind(tag=TAG).error(f"HTTP服务器启动失败: {e}")
            import traceback

            self.logger.bind(tag=TAG).error(f"错误堆栈: {traceback.format_exc()}")
            raise
