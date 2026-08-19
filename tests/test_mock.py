"""Tests for the offline MockProvider and the smoke pipeline."""

import json
import os

from src import eval as ev
from src.llm import get_provider
from src.llm.local import MockProvider, classify_sentiment, extract_entities
from src.runner import run as run_sync
from src.template import PromptTemplate

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _prompt(name):
    return os.path.join(_ROOT, "prompts", name)


def test_classify_sentiment_rules():
    assert classify_sentiment("I love it, amazing product") == "positive"
    assert classify_sentiment("total waste of money, broke") == "negative"
    assert classify_sentiment("it does what it says, no more no less") == "neutral"


def test_mock_registered():
    p = get_provider("mock")
    assert isinstance(p, MockProvider)


def test_mock_fewshot_emits_bare_label():
    tpl = PromptTemplate.from_file(_prompt("classify_sentiment_v2.j2"))
    prompt = tpl.render(review="Absolutely love it, best ever.")
    out = MockProvider().complete(prompt).text
    assert out == "positive"


def test_mock_zeroshot_is_verbose():
    tpl = PromptTemplate.from_file(_prompt("classify_sentiment_v1.j2"))
    prompt = tpl.render(review="Absolutely love it, best ever.")
    out = MockProvider().complete(prompt).text
    assert "positive" in out
    # zero-shot answer is a sentence, not the bare label
    assert out != "positive"


def test_mock_entity_json():
    tpl = PromptTemplate.from_file(_prompt("extract_entities_v1.j2"))
    prompt = tpl.render(text="Tim Cook spoke at Apple in Cupertino.")
    out = MockProvider().complete(prompt).text
    parsed = json.loads(out)
    assert set(parsed.keys()) == {"people", "orgs", "locations"}


def test_length_metric():
    assert ev.length("hello") == 1.0
    assert ev.length("") == 0.0
    assert ev.length("hello", max_chars=3) == 0.0
    assert ev.score("length", "abc", None) == 1.0


def test_ab_pipeline_offline_v2_beats_v1_on_exact_match():
    """The whole render -> mock-run -> score -> compare loop, no keys."""
    prov = get_provider("mock")
    examples = [
        {"review": "Absolutely love it, best purchase ever.", "label": "positive"},
        {"review": "Total waste, broke and stopped working.", "label": "negative"},
    ]
    v1 = PromptTemplate.from_file(_prompt("classify_sentiment_v1.j2"))
    v2 = PromptTemplate.from_file(_prompt("classify_sentiment_v2.j2"))
    rows1 = run_sync(prov, v1, examples, concurrency=1, rate_per_min=6000)
    rows2 = run_sync(prov, v2, examples, concurrency=1, rate_per_min=6000)
    em1 = ev.aggregate([ev.score("exact_match", r["output"], r["target"]) for r in rows1])
    em2 = ev.aggregate([ev.score("exact_match", r["output"], r["target"]) for r in rows2])
    assert em2["mean"] > em1["mean"]
    assert em2["mean"] == 1.0
