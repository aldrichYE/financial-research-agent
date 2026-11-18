"""Resolve the Chat Completions endpoint before reading a provider credential."""
from __future__ import annotations

from ipaddress import ip_address
import os
from urllib.parse import urlsplit

from .answer_service import FLASH_BASE_URL, FLASH_MODEL


def _endpoint(base_url: str, provider: str, key_env: str) -> str:
    # The OpenAI SDK uses HTTPX. Reject ambiguous authority spelling before
    # IDNA mapping, then bind to and return the same URL representation as HTTPX.
    import httpx

    try:
        authority = urlsplit(base_url).netloc
        if (not authority or not authority.isascii() or "%" in authority or "@" in authority
                or "\\" in base_url or "?" in base_url or "#" in base_url
                or any(ord(c) < 32 or ord(c) == 127 or c.isspace() for c in base_url)):
            raise ValueError
        url = httpx.URL(base_url)
        host = url.raw_host.decode("ascii").removesuffix(".")
        if not host or host.endswith("."):
            raise ValueError
    except (ValueError, httpx.InvalidURL):
        raise ValueError("供应商端点地址含有无效或不明确的主机、凭据或参数。") from None

    try:
        local = ip_address(host).is_loopback
    except ValueError:
        local = host == "localhost"
    if url.scheme != "https" and not (url.scheme == "http" and local):
        raise ValueError("远程供应商端点须使用 HTTPS。")
    if (provider == "deepseek" or key_env == "DEEPSEEK_API_KEY") and (
            host != "api.deepseek.com" or url.scheme != "https" or url.port not in (None, 443)):
        raise ValueError("DeepSeek 配置或凭据仅能使用其官方 HTTPS 端点。")
    if (provider == "openai" or key_env == "OPENAI_API_KEY") and (
            host == "deepseek.com" or host.endswith(".deepseek.com")):
        raise ValueError("OpenAI 配置或凭据不能发送到 DeepSeek 服务。")
    return str(url)


def resolve_provider_route(*, provider: str | None, key_env: str | None, base_url: str,
                           model: str, judge: bool = False) -> tuple[str, str, str]:
    """Resolve generation and judge defaults. The returned tuple has no secret values."""
    if provider is None:
        inferred = {None: "openai" if judge else "deepseek", "DEEPSEEK_API_KEY": "deepseek",
                    "OPENAI_API_KEY": "openai"}
        provider = inferred.get(key_env, "custom")
    if provider == "custom":
        if not (key_env and base_url and model):
            raise ValueError("自定义服务需要显式指定凭据变量、端点与模型。")
    elif provider == "openai":
        key_env = key_env or "OPENAI_API_KEY"
        if key_env == "DEEPSEEK_API_KEY":
            raise ValueError("OpenAI 配置与 DeepSeek 凭据不匹配。")
        base_url = base_url or os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1"
        default_model = "gpt-5.4-mini" if judge else "gpt-4o-mini"
        judge_model = os.getenv("OPENAI_JUDGE_MODEL") if judge else None
        model = model or judge_model or os.getenv("OPENAI_MODEL") or default_model
    elif provider == "deepseek":
        if key_env not in (None, "DEEPSEEK_API_KEY"):
            raise ValueError("DeepSeek 配置需要显式匹配的 DeepSeek 凭据。")
        key_env = "DEEPSEEK_API_KEY"
        base_url, model = base_url or FLASH_BASE_URL, model or FLASH_MODEL
    else:
        raise ValueError("未知供应商。")
    return key_env, _endpoint(base_url, provider, key_env), model
