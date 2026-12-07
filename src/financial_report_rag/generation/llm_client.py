"""OpenAI-compatible Chat Completions 客户端。"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
import os

import httpx

from ..request_context import check_request_connected, request_id_headers

DEFAULT_MAX_TOKENS = 2400


class MissingAPIKeyError(RuntimeError):
    pass


def create_shared_http_client(
    *,
    timeout: float = 120.0,
    max_connections: int = 20,
    max_keepalive_connections: int = 10,
) -> httpx.Client:
    """Create a reusable pooled httpx.Client for upstream LLM requests."""
    limits = httpx.Limits(
        max_connections=max_connections,
        max_keepalive_connections=max_keepalive_connections,
    )
    return httpx.Client(limits=limits, timeout=timeout, trust_env=False)


@dataclass
class OpenAIChatConfig:
    """保存 OpenAI-compatible API 调用参数。"""

    api_key: str = ""
    base_url: str = "https://api.vveai.com/v1"
    model: str = "gpt-4o-mini"
    temperature: float = 0.0
    max_tokens: int = DEFAULT_MAX_TOKENS
    timeout: float = 120.0
    max_retries: int = 5


class OpenAIChatClient:
    """使用 OpenAI Python SDK 调用 Chat Completions（支持连接池复用、流式读取与 X-Request-ID 透传）。"""

    def __init__(self, config: OpenAIChatConfig, *, http_client=None):
        """初始化 OpenAI-compatible 客户端。"""
        self.config = config
        self._http_client = http_client
        self._owns_http_client = http_client is None
        if not config.api_key:
            raise MissingAPIKeyError("未配置 API Key，请检查对应环境变量（如 DEEPSEEK_API_KEY）。")
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("未安装 openai，请先运行 `pip install openai` 或 `pip install -r requirements.txt`。") from exc
        self.client = OpenAI(
            api_key=config.api_key,
            base_url=config.base_url,
            timeout=config.timeout,
            max_retries=config.max_retries,
            http_client=http_client,
        )

    def close(self) -> None:
        """Close the SDK client only when this instance owns its HTTP transport."""
        if self._owns_http_client and hasattr(self.client, "close"):
            self.client.close()

    @classmethod
    def from_env(
        cls,
        api_key_env: str = "OPENAI_API_KEY",
        base_url_env: str = "OPENAI_BASE_URL",
        model_env: str = "OPENAI_MODEL",
        temperature: float = 0.0,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        timeout: float = 120.0,
        http_client=None,
    ) -> "OpenAIChatClient":
        """从环境变量创建客户端。"""
        return cls(
            OpenAIChatConfig(
                api_key=os.getenv(api_key_env, ""),
                base_url=os.getenv(base_url_env, "https://api.vveai.com/v1"),
                model=os.getenv(model_env, "gpt-4o-mini"),
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=timeout,
            ),
            http_client=http_client,
        )

    @staticmethod
    def _request_options(*, response_format=None, extra_body=None, request_id: str | None = None) -> dict:
        options = {}
        if response_format is not None:
            options["response_format"] = response_format
        if extra_body is not None:
            options["extra_body"] = extra_body
        if headers := request_id_headers(request_id):
            options["extra_headers"] = headers
        return options

    def generate(self, messages: list[dict[str, str]], *, request_id: str | None = None) -> str:
        """调用模型生成答案。"""
        response = self.generate_response(messages, request_id=request_id)
        message = response.choices[0].message
        return str(message.content or "").strip()

    def generate_response(
        self,
        messages: list[dict[str, str]],
        *,
        response_format=None,
        extra_body=None,
        request_id: str | None = None,
    ):
        """Expose the provider receipt for callers that need structured output or usage."""
        check_request_connected()
        options = self._request_options(
            response_format=response_format,
            extra_body=extra_body,
            request_id=request_id,
        )
        return self.client.chat.completions.create(
            model=self.config.model,
            messages=messages,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
            **options,
        )

    def generate_stream(
        self,
        messages: list[dict[str, str]],
        *,
        response_format=None,
        extra_body=None,
        request_id: str | None = None,
    ) -> Iterator[dict]:
        """Stream incremental text deltas from Chat Completions without buffering the full body."""
        options = self._request_options(
            response_format=response_format,
            extra_body=extra_body,
            request_id=request_id,
        )
        stream = self.client.chat.completions.create(
            model=self.config.model,
            messages=messages,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
            stream=True,
            **options,
        )
        for chunk in stream:
            choices = getattr(chunk, "choices", None) or []
            delta_text = ""
            finish_reason = None
            if choices:
                choice = choices[0]
                delta = getattr(choice, "delta", None)
                delta_text = str(getattr(delta, "content", None) or "")
                finish_reason = getattr(choice, "finish_reason", None)
            usage_obj = getattr(chunk, "usage", None)
            usage = (
                {
                    "prompt_tokens": getattr(usage_obj, "prompt_tokens", None),
                    "completion_tokens": getattr(usage_obj, "completion_tokens", None),
                    "total_tokens": getattr(usage_obj, "total_tokens", None),
                }
                if usage_obj is not None else None
            )
            if delta_text or finish_reason is not None or usage is not None:
                yield {"delta": delta_text, "finish_reason": finish_reason, "usage": usage}
