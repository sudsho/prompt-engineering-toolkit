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
