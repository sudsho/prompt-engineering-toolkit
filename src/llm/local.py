"""Local / HuggingFace inference API provider (optional)."""

import os
import httpx

from .base import LLMResponse, Provider, env_key


HF_BASE = "https://api-inference.huggingface.co/models/"


class HFProvider(Provider):
    name = "hf"

    def __init__(self, model="google/flan-t5-base", api_key=None,
                 max_tokens=256, **kw):
        super(HFProvider, self).__init__(model, api_key, **kw)
        self.max_tokens = max_tokens

    def complete(self, prompt, **kw):
        token = self.api_key or env_key("HF_API_TOKEN")
        url = HF_BASE + self.model
        headers = {"Authorization": "Bearer %s" % token}
        payload = {
            "inputs": prompt,
            "parameters": {
                "max_new_tokens": kw.get("max_tokens", self.max_tokens),
                "temperature": kw.get("temperature", 0.0),
                "return_full_text": False,
            },
            "options": {"wait_for_model": True},
        }
        with httpx.Client(timeout=60.0) as h:
            r = h.post(url, headers=headers, json=payload)
            r.raise_for_status()
            data = r.json()
        if isinstance(data, list) and data:
            text = data[0].get("generated_text", "")
        else:
            text = str(data)
        return LLMResponse(text=text, raw=data)


class EchoProvider(Provider):
    """Trivial provider used in tests; just returns the input."""
    name = "echo"

    def __init__(self, model="echo", **kw):
        super(EchoProvider, self).__init__(model, None, **kw)

    def complete(self, prompt, **kw):
        return LLMResponse(text=prompt, tokens_in=len(prompt.split()),
                           tokens_out=len(prompt.split()))

    async def acomplete(self, prompt, **kw):
        return self.complete(prompt, **kw)
