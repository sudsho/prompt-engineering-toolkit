"""Async batch runner: take a template + eval set + provider, run all examples,
write results to the store.

Concurrency is bounded by an asyncio.Semaphore. Rate limiting uses a simple
token-bucket so we don't hammer the API.
"""

import asyncio
import json
import time
import traceback
from typing import Any, Dict, Iterable, List, Optional


class TokenBucket(object):
    """Simple async token bucket. Fills `rate_per_min` tokens per minute."""

    def __init__(self, rate_per_min, capacity=None):
        self.rate = float(rate_per_min) / 60.0
        self.capacity = capacity or rate_per_min
        self.tokens = float(self.capacity)
        self.last = time.monotonic()
        self._lock = asyncio.Lock()

    async def take(self, n=1):
        async with self._lock:
            now = time.monotonic()
            self.tokens = min(self.capacity, self.tokens + (now - self.last) * self.rate)
            self.last = now
            if self.tokens >= n:
                self.tokens -= n
                return
            wait = (n - self.tokens) / self.rate
        await asyncio.sleep(max(0.0, wait))
        async with self._lock:
            self.tokens = 0.0
            self.last = time.monotonic()


def load_jsonl(path):
    out = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            out.append(json.loads(line))
    return out


async def _call_with_retry(provider, prompt, retry, base_delay=1.0):
    last_err = None
    for attempt in range(retry + 1):
        try:
            return await provider.acomplete(prompt), None
        except Exception as e:  # noqa: BLE001
            last_err = "%s: %s" % (type(e).__name__, e)
            if attempt >= retry:
                break
            # Exponential backoff.
            delay = base_delay * (2 ** attempt)
            await asyncio.sleep(delay)
    return None, last_err


async def _one(provider, template, sem, bucket, idx, ex, target_key, retry):
    async with sem:
        await bucket.take(1)
        ctx = {k: v for k, v in ex.items() if k != target_key}
        prompt = template.render(**ctx)
        t0 = time.time()
        resp, err = await _call_with_retry(provider, prompt, retry=retry)
        latency_ms = int((time.time() - t0) * 1000)
        return idx, ex, resp, err, latency_ms


async def run_async(provider, template, examples, store=None, run=None,
                    concurrency=4, rate_per_min=60, target_key="label",
                    retry=3):
    sem = asyncio.Semaphore(concurrency)
    bucket = TokenBucket(rate_per_min)
    tasks = [
        _one(provider, template, sem, bucket, i, ex, target_key, retry)
        for i, ex in enumerate(examples)
    ]
    rows = []
    for fut in asyncio.as_completed(tasks):
        idx, ex, resp, err, latency_ms = await fut
        target = ex.get(target_key)
        out_text = resp.text if resp else None
        row = {
            "idx": idx,
            "input": ex,
            "output": out_text,
            "target": target,
            "latency_ms": latency_ms,
            "error": err,
            "tokens_in": getattr(resp, "tokens_in", None) if resp else None,
            "tokens_out": getattr(resp, "tokens_out", None) if resp else None,
        }
        if store and run:
            store.add_result(
                run_id=run.id, idx=idx,
                input_json=json.dumps(ex, ensure_ascii=False),
                output=out_text,
                target=json.dumps(target) if not isinstance(target, str) and target is not None else target,
                latency_ms=latency_ms, error=err,
                tokens_in=row["tokens_in"], tokens_out=row["tokens_out"],
            )
        rows.append(row)
    rows.sort(key=lambda r: r["idx"])
    return rows


def run(provider, template, examples, **kw):
    """Sync wrapper for `run_async`."""
    return asyncio.run(run_async(provider, template, examples, **kw))
