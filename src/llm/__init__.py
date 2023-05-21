"""LLM provider adapters."""

from .openai import OpenAIProvider
from .anthropic import AnthropicProvider
from .local import EchoProvider


_REGISTRY = {
    "openai": OpenAIProvider,
    "anthropic": AnthropicProvider,
    "echo": EchoProvider,
}


def get_provider(name, **kw):
    if name not in _REGISTRY:
        raise KeyError("unknown provider: %s" % name)
    return _REGISTRY[name](**kw)


__all__ = ["OpenAIProvider", "AnthropicProvider", "EchoProvider",
           "get_provider"]
