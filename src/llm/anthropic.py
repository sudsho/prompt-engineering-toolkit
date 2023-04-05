"""Anthropic provider adapter (claude-instant / claude-1)."""

import time

from .base import LLMResponse, Provider, env_key


HUMAN = "\n\nHuman: "
ASSISTANT = "\n\nAssistant:"


def to_claude_prompt(text):
    """Wrap a raw prompt in the human/assistant tags Claude expects."""
    return HUMAN + text + ASSISTANT


class AnthropicProvider(Provider):
    name = "anthropic"

    def __init__(self, model="claude-instant-1", api_key=None,
                 max_tokens=256, **kw):
        super(AnthropicProvider, self).__init__(model, api_key, **kw)
        self.max_tokens = max_tokens

    def _client(self):
        import anthropic  # lazy
        return anthropic.Client(self.api_key or env_key("ANTHROPIC_API_KEY"))

    def complete(self, prompt, **kw):
        c = self._client()
        wrapped = to_claude_prompt(prompt)
        resp = c.completion(
            prompt=wrapped,
            stop_sequences=["\n\nHuman:"],
            model=self.model,
            max_tokens_to_sample=kw.get("max_tokens", self.max_tokens),
        )
        text = resp.get("completion", "").strip()
        return LLMResponse(text=text, raw=resp)

    async def acomplete(self, prompt, **kw):
        # The 0.2.x SDK is sync-only; emulate async with an executor in runner.
        return self.complete(prompt, **kw)
