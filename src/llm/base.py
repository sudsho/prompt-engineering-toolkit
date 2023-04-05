"""Provider base class and shared types."""

import os


class LLMResponse(object):
    __slots__ = ("text", "tokens_in", "tokens_out", "raw")

    def __init__(self, text, tokens_in=None, tokens_out=None, raw=None):
        self.text = text
        self.tokens_in = tokens_in
        self.tokens_out = tokens_out
        self.raw = raw


class Provider(object):
    name = "base"

    def __init__(self, model, api_key=None, **kw):
        self.model = model
        self.api_key = api_key
        self.opts = kw

    def complete(self, prompt, **kw):
        raise NotImplementedError

    async def acomplete(self, prompt, **kw):
        raise NotImplementedError


def env_key(name, default=None):
    v = os.environ.get(name, default)
    if not v:
        raise RuntimeError("missing env var %s" % name)
    return v
