"""回答生成链路：上下文格式化、提示词构造和 LLM 调用。"""

from importlib import import_module as _import_module

from .llm_client import OpenAIChatClient, OpenAIChatConfig

__all__ = [
    "ContextFormatConfig",
    "OpenAIChatClient",
    "OpenAIChatConfig",
    "build_answer_messages",
    "format_contexts",
]


_LAZY_EXPORTS = {
    "context_formatter": ("context_formatter", None),
    "prompt_builder": ("prompt_builder", None),
    "ContextFormatConfig": ("context_formatter", "ContextFormatConfig"),
    "format_contexts": ("context_formatter", "format_contexts"),
    "build_answer_messages": ("prompt_builder", "build_answer_messages"),
}


def __getattr__(name):
    """Resolve the original exports without loading retrieval for chat-only callers."""
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attribute = _LAZY_EXPORTS[name]
    module = _import_module(f".{module_name}", __name__)
    value = module if attribute is None else getattr(module, attribute)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | _LAZY_EXPORTS.keys())
