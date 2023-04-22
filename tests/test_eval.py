import math

import numpy as np
import pytest

from src import eval as ev


def test_exact_match():
    assert ev.exact_match("yes", "yes") == 1.0
    assert ev.exact_match("Yes ", " yes") == 1.0
    assert ev.exact_match("no", "yes") == 0.0


def test_contains():
    assert ev.contains("the answer is positive", "positive") == 1.0
    assert ev.contains("nope", "yes") == 0.0
    assert ev.contains("YES", "yes", case_insensitive=True) == 1.0
    assert ev.contains("YES", "yes", case_insensitive=False) == 0.0


def test_regex():
    assert ev.regex("price is $42.10", r"\$\d+\.\d+") == 1.0
    assert ev.regex("price unknown", r"\$\d+\.\d+") == 0.0


def test_semantic_with_fake_embedder():
    def fake(t):
        return np.array([1.0, 0.0]) if "good" in t else np.array([0.0, 1.0])

    s_match = ev.semantic("good thing", "very good", embedder=fake)
    s_off = ev.semantic("good thing", "bad", embedder=fake)
    assert s_match == pytest.approx(1.0)
    assert s_off == pytest.approx(0.0)


def test_bleu_perfect_match():
    out = "the cat sat on the mat"
    ref = "the cat sat on the mat"
    assert ev.bleu(out, ref) == pytest.approx(1.0, abs=1e-6)


def test_bleu_partial():
    out = "the cat sat there"
    ref = "the cat sat on the mat"
    s = ev.bleu(out, ref)
    assert 0.0 < s < 1.0


def test_bleu_no_overlap():
    assert ev.bleu("foo bar", "the cat sat") == 0.0


def test_aggregate():
    a = ev.aggregate([1.0, 0.0, 1.0, 1.0])
    assert a["n"] == 4
    assert a["mean"] == pytest.approx(0.75)
    assert a["stderr"] >= 0.0
    assert ev.aggregate([])["n"] == 0


def test_score_dispatch():
    assert ev.score("contains", "x is positive y", "positive") == 1.0
    with pytest.raises(KeyError):
        ev.score("nope", "a", "b")


def test_custom_metric():
    def my_metric(o, t, **_):
        return 0.5 if o == t else 0.0
    assert ev.custom("a", "a", fn=my_metric) == 0.5
