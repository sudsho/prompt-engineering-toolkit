"""Eval metrics for scoring LLM outputs against targets."""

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


METRICS = {
    "exact_match": exact_match,
    "contains": contains,
    "regex": regex,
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
