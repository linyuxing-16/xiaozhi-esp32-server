from abc import ABC, abstractmethod
from config.logger import setup_logging

TAG = __name__
logger = setup_logging()

class LLMProviderBase(ABC):
    #: 是否支持把整段视频（video_url 内容块）直接交给供应商。
    #: 默认 False —— 普通视觉模型只认图片内容块，发给它 video_url 会被忽略或直接报错。
    #: 支持视频的适配器（core/providers/llm/video_url、MockVideoLLM）自己覆盖成 True。
    #: 服务端据此决定 video.multimodal.mode=auto 时走"原样视频"还是"分镜图 + 清单"。
    supports_video = False

    @abstractmethod
    def response(self, session_id, dialogue):
        """LLM response generator"""
        pass

    def response_no_stream(self, system_prompt, user_prompt, **kwargs):
        # 构造对话格式
        dialogue = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        result = ""
        for part in self.response("", dialogue, **kwargs):
            result += part
        return result
    
    def response_with_functions(self, session_id, dialogue, functions=None):
        """
        Default implementation for function calling (streaming)
        This should be overridden by providers that support function calls

        Returns: generator that yields either text tokens or a special function call token
        """
        # For providers that don't support functions, just return regular response
        for token in self.response(session_id, dialogue):
            yield token, None

