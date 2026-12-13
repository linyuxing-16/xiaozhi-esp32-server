import openai
import json
from config.logger import setup_logging
from core.utils.util import check_model_key
from core.providers.vllm.base import VLLMProviderBase

TAG = __name__
logger = setup_logging()


class VLLMProvider(VLLMProviderBase):
    def __init__(self, config):
        self.model_name = config.get("model_name")
        self.api_key = config.get("api_key")
        if "base_url" in config:
            self.base_url = config.get("base_url")
        else:
            self.base_url = config.get("url")

        param_defaults = {
            "max_tokens": (500, int),
            "temperature": (0.7, lambda x: round(float(x), 1)),
            "top_p": (1.0, lambda x: round(float(x), 1)),
        }

        # 只有显式配置的参数才写进请求体，未配置时保持"不传"的原有行为
        self.explicit_params = {}
        for param, (default, converter) in param_defaults.items():
            value = config.get(param)
            try:
                if value in (None, ""):
                    setattr(self, param, default)
                else:
                    setattr(self, param, converter(value))
                    self.explicit_params[param] = getattr(self, param)
            except (ValueError, TypeError):
                setattr(self, param, default)

        # 原样透传给接口的额外参数（如关闭推理：reasoning_effort: "off"）
        self.extra_body = config.get("extra_body") or {}

        model_key_msg = check_model_key("VLLM", self.api_key)
        if model_key_msg:
            logger.bind(tag=TAG).error(model_key_msg)
        self.client = openai.OpenAI(api_key=self.api_key, base_url=self.base_url)

    def response(self, question, base64_image):
        question = question + "(请使用中文回复)"
        try:
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": question},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{base64_image}"
                            },
                        },
                    ],
                }
            ]

            request_params = {
                "model": self.model_name,
                "messages": messages,
                "stream": False,
            }
            request_params.update(self.explicit_params)
            if self.extra_body:
                request_params["extra_body"] = self.extra_body

            response = self.client.chat.completions.create(**request_params)

            return response.choices[0].message.content

        except Exception as e:
            logger.bind(tag=TAG).error(f"Error in response generation: {e}")
            raise
