"""Eval metrics for scoring LLM outputs against targets."""

import importlib
import re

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
    "custom": custom,
}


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
