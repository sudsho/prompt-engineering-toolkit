"""Local providers that need no API key or network.

- EchoProvider: returns the prompt verbatim (used by the unit tests).
- MockProvider: a deterministic, rule-based stand-in for a real LLM. It reads
  the rendered prompt, figures out which task it is (sentiment classification
  or entity extraction), and produces a plausible, canned answer. It is not a
  real model, but it is deterministic and good enough to exercise the whole
  template -> run -> score -> compare pipeline offline.
"""

import json
import re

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


# --- sentiment lexicon (rule-based, deterministic) -----------------------

_POSITIVE = [
    "love", "amazing", "best", "exceeded", "great", "recommend",
    "five stars", "excellent", "awesome", "would buy", "perfect",
    "happy", "fantastic", "wonderful",
]
_NEGATIVE = [
    "waste", "broke", "rude", "unhelpful", "smashed", "returning",
    "stopped working", "don't bother", "dont bother", "terrible", "awful",
    "bad", "disappointed", "poor", "horrible", "useless",
]
_NEUTRAL = [
    "no more no less", "nothing special", "as described", "does what it says",
    "nothing to complain", "met my expectations", "average", "neither",
    "it's fine", "its fine", "okay", " ok ", "fine.", "fine ",
]


def classify_sentiment(review):
    """Return one of positive / negative / neutral by keyword rules."""
    r = " " + review.lower() + " "
    pos = sum(1 for w in _POSITIVE if w in r)
    neg = sum(1 for w in _NEGATIVE if w in r)
    neu = sum(1 for w in _NEUTRAL if w in r)
    if pos == 0 and neg == 0 and neu > 0:
        return "neutral"
    if pos > neg:
        return "positive"
    if neg > pos:
        return "negative"
    return "neutral"


# --- naive entity extraction (best-effort, deterministic) ----------------

_STOP_STARTS = {"The", "A", "An", "In", "On", "At", "It", "This", "That",
                "He", "She", "They", "We", "I"}


def extract_entities(text):
    """Very small heuristic NER: grab capitalized word runs.

    This is deliberately crude (no model), so it is only an approximation.
    It exists to show the extract template rendering and the JSON-shaped
    output flowing through the scorer, not to be an accurate NER system.
    """
    # Runs of Capitalized words, optionally joined by lowercase connectors.
    spans = re.findall(r"[A-Z][a-zA-Z]+(?:\s+(?:of\s+)?[A-Z][a-zA-Z]+)*", text)
    people = []
    for s in spans:
        first = s.split()[0]
        # A single leading capital that only starts the sentence is dropped.
        if len(s.split()) == 1 and first in _STOP_STARTS:
            continue
        people.append(s)
    return {"people": people, "orgs": [], "locations": []}


def _extract_field(prompt, label):
    """Pull the value that follows the last `Label:` line in a prompt."""
    matches = re.findall(r"%s\s*[\"']?(.+)" % re.escape(label), prompt)
    if not matches:
        return None
    return matches[-1].strip().strip('"').strip("'").strip()


def _is_few_shot(prompt):
    """True if the prompt bundles in-context examples."""
    return ("Examples:" in prompt) or (prompt.lower().count("review:") >= 2)


class MockProvider(Provider):
    """Deterministic rule-based LLM stand-in. No keys, no network.

    It inspects the rendered prompt to decide the task:
    - sentiment: returns a label; if the prompt carries few-shot examples the
      answer is the bare label, otherwise a full sentence (mimics how few-shot
      priming makes a model follow a "label only" instruction).
    - entity extraction: returns a best-effort JSON object.
    - fallback: echoes a short canned acknowledgement.
    """
    name = "mock"

    def __init__(self, model="mock-rule-based", **kw):
        super(MockProvider, self).__init__(model, None, **kw)

    def _answer(self, prompt):
        low = prompt.lower()
        if "sentiment" in low and ("positive" in low and "negative" in low):
            review = _extract_field(prompt, "Review:") or ""
            label = classify_sentiment(review)
            if _is_few_shot(prompt):
                return label
            return "The sentiment of the review is %s." % label
        if "named entities" in low or '"people"' in low or "json object" in low:
            text = _extract_field(prompt, "Text:") or ""
            return json.dumps(extract_entities(text))
        # Generic fallback.
        return "acknowledged"

    def complete(self, prompt, **kw):
        text = self._answer(prompt)
        return LLMResponse(
            text=text,
            tokens_in=len(prompt.split()),
            tokens_out=len(text.split()),
        )

    async def acomplete(self, prompt, **kw):
        return self.complete(prompt, **kw)
