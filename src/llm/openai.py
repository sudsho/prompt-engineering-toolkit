"""OpenAI provider adapter."""

import os
import time

from .base import LLMResponse, Provider, env_key


class OpenAIProvider(Provider):
    name = "openai"

    def __init__(self, model="gpt-3.5-turbo", api_key=None, temperature=0.0,
                 max_tokens=256, **kw):
        super(OpenAIProvider, self).__init__(model, api_key, **kw)
        self.temperature = temperature
        self.max_tokens = max_tokens

    def _client(self):
        import openai  # imported lazily so unit tests can mock
        openai.api_key = self.api_key or env_key("OPENAI_API_KEY")
        return openai

    def complete(self, prompt, **kw):
        oai = self._client()
        t0 = time.time()
        resp = oai.ChatCompletion.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=kw.get("temperature", self.temperature),
            max_tokens=kw.get("max_tokens", self.max_tokens),
        )
        text = resp["choices"][0]["message"]["content"]
        usage = resp.get("usage", {}) or {}
        return LLMResponse(
            text=text,
            tokens_in=usage.get("prompt_tokens"),
            tokens_out=usage.get("completion_tokens"),
            raw=resp,
        )

    async def acomplete(self, prompt, **kw):
        oai = self._client()
        resp = await oai.ChatCompletion.acreate(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=kw.get("temperature", self.temperature),
            max_tokens=kw.get("max_tokens", self.max_tokens),
        )
        text = resp["choices"][0]["message"]["content"]
        usage = resp.get("usage", {}) or {}
        return LLMResponse(
            text=text,
            tokens_in=usage.get("prompt_tokens"),
            tokens_out=usage.get("completion_tokens"),
            raw=resp,
        )
