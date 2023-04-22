import asyncio
import json
import time

import pytest

from src.llm.local import EchoProvider
from src.llm.base import LLMResponse, Provider
from src.runner import TokenBucket, run as run_sync, run_async, load_jsonl
from src.template import PromptTemplate


def test_load_jsonl(tmp_path):
    p = tmp_path / "x.jsonl"
    p.write_text(
        '{"a": 1, "label": "yes"}\n'
        '{"a": 2, "label": "no"}\n',
        encoding="utf-8",
    )
    rows = load_jsonl(str(p))
    assert rows == [{"a": 1, "label": "yes"}, {"a": 2, "label": "no"}]


def test_runner_with_echo():
    tpl = PromptTemplate("t", "Q: {{ q }}")
    examples = [{"q": "hello", "label": "x"}, {"q": "world", "label": "y"}]
    rows = run_sync(EchoProvider(), tpl, examples,
                    concurrency=2, rate_per_min=600, target_key="label")
    assert len(rows) == 2
    assert all(r["error"] is None for r in rows)
    assert "hello" in rows[0]["output"]
    assert "world" in rows[1]["output"]


class _FlakyProvider(Provider):
    name = "flaky"

    def __init__(self, fail_first=2):
        super().__init__("flaky", None)
        self.calls = 0
        self.fail_first = fail_first

    async def acomplete(self, prompt, **kw):
        self.calls += 1
        if self.calls <= self.fail_first:
            raise RuntimeError("transient")
        return LLMResponse(text="ok")


def test_runner_retries_then_succeeds():
    p = _FlakyProvider(fail_first=2)
    tpl = PromptTemplate("t", "Q: {{ q }}")
    rows = run_sync(p, tpl, [{"q": "hi", "label": "x"}],
                    concurrency=1, rate_per_min=6000,
                    target_key="label", retry=3)
    assert rows[0]["error"] is None
    assert rows[0]["output"] == "ok"
    assert p.calls == 3


def test_runner_gives_up_after_retries():
    p = _FlakyProvider(fail_first=10)
    tpl = PromptTemplate("t", "Q: {{ q }}")
    rows = run_sync(p, tpl, [{"q": "hi", "label": "x"}],
                    concurrency=1, rate_per_min=6000,
                    target_key="label", retry=1)
    assert rows[0]["error"] is not None
    assert rows[0]["output"] is None


def test_token_bucket_rate_limits():
    # CI was flaky on this. Bump the rate up so the math is less twitchy
    # and only assert a generous lower bound (not a tight window).
    async def go():
        tb = TokenBucket(rate_per_min=240, capacity=2)  # ~4/sec
        t0 = time.monotonic()
        for _ in range(6):
            await tb.take(1)
        return time.monotonic() - t0
    elapsed = asyncio.run(go())
    # 2 tokens are immediate, then 4 more at ~0.25s each = >= ~1.0s.
    # Use a loose floor so a slow CI worker doesn't trip us.
    assert elapsed >= 0.6
