"""Eval metrics for scoring LLM outputs against targets."""

import importlib
import math
import re
from collections import Counter
from typing import List

import numpy as np


def exact_match(output, target, **_):
    return 1.0 if (output or "").strip().lower() == (target or "").strip().lower() else 0.0


def contains(output, target, case_insensitive=True, **_):
    o = output or ""
    t = target or ""
    if case_insensitive:
        o, t = o.lower(), t.lower()
    return 1.0 if t in o else 0.0


def regex(output, target, pattern=None, **_):
    """Either `pattern` or `target` (treated as a regex) must match."""
    p = pattern or target
    if not p:
        return 0.0
    return 1.0 if re.search(p, output or "") else 0.0


def semantic(output, target, embedder=None, **_):
    """Cosine similarity of embeddings. `embedder(text) -> np.array`."""
    if embedder is None:
        raise ValueError("semantic metric requires an embedder callable")
    a = np.asarray(embedder(output or ""), dtype="float32")
    b = np.asarray(embedder(target or ""), dtype="float32")
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _ngrams(tokens, n):
    return [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]


def bleu(output, target, max_n=4, **_):
    """A small standalone BLEU implementation (corpus-of-one).

    Brevity penalty + clipped n-gram precision up to `max_n`. Matches the
    standard BLEU formula closely enough for prompt comparison.
    """
    hyp = (output or "").split()
    ref = (target or "").split()
    if not hyp or not ref:
        return 0.0
    log_p_sum = 0.0
    weights = 1.0 / max_n
    for n in range(1, max_n + 1):
        h_ngrams = Counter(_ngrams(hyp, n))
        r_ngrams = Counter(_ngrams(ref, n))
        clipped = sum(min(c, r_ngrams[g]) for g, c in h_ngrams.items())
        total = max(sum(h_ngrams.values()), 1)
        if clipped == 0:
            return 0.0
        log_p_sum += weights * math.log(clipped / total)
    bp = 1.0 if len(hyp) > len(ref) else math.exp(1.0 - len(ref) / max(len(hyp), 1))
    return float(bp * math.exp(log_p_sum))


def custom(output, target, fn=None, **kw):
    """Call a python function `module:fn(output, target, **kw) -> float`."""
    if fn is None:
        raise ValueError("custom metric requires fn=<module:fn>")
    if isinstance(fn, str):
        mod_name, _, attr = fn.partition(":")
        mod = importlib.import_module(mod_name)
        fn = getattr(mod, attr)
    return float(fn(output, target, **kw))


METRICS = {
    "exact_match": exact_match,
    "contains": contains,
    "regex": regex,
    "semantic": semantic,
    "bleu": bleu,
    "custom": custom,
}


def openai_embedder(model="text-embedding-ada-002"):
    """Returns a callable `text -> np.array` using OpenAI embeddings."""
    import openai

    def _embed(text):
        r = openai.Embedding.create(model=model, input=text or " ")
        return np.asarray(r["data"][0]["embedding"], dtype="float32")

    return _embed


def score(name, output, target, **kw):
    if name not in METRICS:
        raise KeyError("unknown metric: %s" % name)
    return METRICS[name](output, target, **kw)


def aggregate(scores):
    """Mean + stderr for a list of per-example scores."""
    if not scores:
        return {"n": 0, "mean": 0.0, "stderr": 0.0}
    a = np.asarray(scores, dtype="float32")
    n = len(a)
    mean = float(a.mean())
    if n > 1:
        se = float(a.std(ddof=1) / np.sqrt(n))
    else:
        se = 0.0
    return {"n": n, "mean": mean, "stderr": se}
