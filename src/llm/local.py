"""Local providers (echo for tests / dry runs)."""

from .base import LLMResponse, Provider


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
