"""Official DeepSeek Flash client for structured research answers."""
import http.client
import json
import os
import time

import jsonschema

MODEL = "deepseek-flash"


class DeepSeekModel:
    def __init__(self):
        key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
        if not key:
            raise RuntimeError("缺少 DEEPSEEK_API_KEY 环境变量，无法初始化 DeepSeek 客户端。")
        if not key.isascii() or any(not 33 <= ord(char) <= 126 for char in key):
            raise RuntimeError("DEEPSEEK_API_KEY 含有无效字符。")
        self._key = key
        self.stats = []

    def generate(self, system: str, payload: dict, *, schema: dict, max_tokens: int = 500) -> dict:
        instructions = (system + "\n请只返回符合以下 JSON Schema 的 JSON 对象。\n"
                        + json.dumps(schema, ensure_ascii=False))
        body = {
            "model": MODEL,
            "messages": [
                {"role": "system", "content": instructions},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            "response_format": {"type": "json_object"},
            "thinking": {"type": "disabled"},
            "temperature": 0,
            "max_tokens": max_tokens,
        }
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        headers = {
            "Authorization": f"Bearer {self._key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        start = time.monotonic()
        conn = http.client.HTTPSConnection("api.deepseek.com", timeout=120)
        try:
            conn.request("POST", "/chat/completions", body=data, headers=headers)
            resp = conn.getresponse()
            if resp.status != 200:
                raise RuntimeError(f"DeepSeek 请求失败（HTTP {resp.status}）。")
            raw = resp.read(1024 * 1024 + 1)
            if len(raw) > 1024 * 1024:
                raise RuntimeError("DeepSeek 响应超出大小限制。")
        except (OSError, http.client.HTTPException):
            raise RuntimeError("无法连接 DeepSeek 官方服务或响应传输中断。") from None
        finally:
            conn.close()
        elapsed_ms = int((time.monotonic() - start) * 1000)
        if not raw:
            raise RuntimeError("DeepSeek 返回空响应体。")
        try:
            envelope = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise RuntimeError("DeepSeek 响应不是合法 JSON。") from None
        if not isinstance(envelope, dict):
            raise RuntimeError("DeepSeek 响应顶层不是 JSON 对象。")
        choices = envelope.get("choices")
        if not isinstance(choices, list) or not choices:
            raise RuntimeError("DeepSeek 响应缺少 choices。")
        choice = choices[0]
        if not isinstance(choice, dict):
            raise RuntimeError("DeepSeek choice 结构异常。")
        finish_reason = choice.get("finish_reason")
        if finish_reason != "stop":
            raise RuntimeError("DeepSeek 未完整生成回答。")
        message = choice.get("message")
        if not isinstance(message, dict):
            raise RuntimeError("DeepSeek 响应缺少 message。")
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError("DeepSeek 返回内容为空或被截断。")
        try:
            result = json.loads(content)
        except json.JSONDecodeError:
            raise RuntimeError("DeepSeek 输出不是合法 JSON。") from None
        if not isinstance(result, dict):
            raise RuntimeError("DeepSeek 输出不是 JSON 对象。")
        try:
            jsonschema.validate(instance=result, schema=schema)
        except jsonschema.ValidationError:
            raise RuntimeError("DeepSeek 输出不符合本次请求的 JSON Schema。") from None
        usage = envelope.get("usage") or {}
        model = envelope.get("model")
        if not isinstance(usage, dict) or not isinstance(model, str) or not model.strip():
            raise RuntimeError("DeepSeek 回执缺少有效模型身份或用量结构。")
        self.stats.append({
            "model": model,
            "elapsed_ms": elapsed_ms,
            "input_tokens": usage.get("prompt_tokens"),
            "output_tokens": usage.get("completion_tokens"),
            "done_reason": finish_reason,
        })
        return result
