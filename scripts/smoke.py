"""Offline end-to-end smoke test for `pet` (no API keys, no network).

This exercises the whole toolkit against the deterministic MockProvider:

  1. render a templated prompt with variables + few-shot examples
  2. run two prompt variants over the bundled sentiment eval set
  3. score the outputs with the local scorers (exact_match, contains)
  4. print a small eval report and an A/B prompt-version comparison
  5. do a second pass on the entity-extraction template using the
     regex and length scorers

Run it with:  python scripts/smoke.py   (or:  make smoke)

Swap `--provider mock` for `openai` / `anthropic` (with a key) to run the
exact same pipeline against a real model.
"""

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.eval import aggregate, score  # noqa: E402
from src.llm import get_provider  # noqa: E402
from src.runner import load_jsonl, run as run_sync  # noqa: E402
from src.template import PromptTemplate  # noqa: E402


def _p(*parts):
    return os.path.join(_ROOT, *parts)


def _rule(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


def _run_variant(provider, template, examples, metric, target_key="label"):
    rows = run_sync(provider, template, examples,
                    concurrency=2, rate_per_min=6000, target_key=target_key)
    scores = []
    for r in rows:
        if r["error"] or r["target"] is None:
            scores.append(0.0)
        else:
            scores.append(score(metric, r["output"], r["target"]))
    return rows, scores


def main():
    prov = get_provider("mock")

    _rule("1. template rendering (variables + few-shot assembly)")
    tpl_v1 = PromptTemplate.from_file(_p("prompts", "classify_sentiment_v1.j2"))
    tpl_v2 = PromptTemplate.from_file(_p("prompts", "classify_sentiment_v2.j2"))
    print("v1 vars: %s   v2 vars: %s" % (tpl_v1.required_vars(),
                                         tpl_v2.required_vars()))
    demo = tpl_v2.render(review="It works, nothing special.")
    print("\n--- rendered v2 (few-shot) prompt ---")
    print(demo.rstrip())
    print("--- end rendered prompt ---")

    examples = load_jsonl(_p("evals", "sentiment_small.jsonl"))
    print("\nloaded %d labeled sentiment examples" % len(examples))

    _rule("2. mock runner + local scoring (per example, v2 few-shot)")
    rows_v2, _ = _run_variant(prov, tpl_v2, examples, "exact_match")
    print("%-52s %-9s %-9s %s" % ("review", "pred", "gold", "hit"))
    print("-" * 78)
    for r in rows_v2:
        review = r["input"]["review"]
        review = (review[:49] + "...") if len(review) > 52 else review
        hit = "OK" if r["output"] == r["target"] else "x"
        print("%-52s %-9s %-9s %s" % (review, r["output"], r["target"], hit))

    _rule("3. prompt-version comparison (A = v1, B = v2)")
    variants = {"v1": tpl_v1, "v2": tpl_v2}
    report = {}
    for metric in ("exact_match", "contains"):
        report[metric] = {}
        for tag, tpl in variants.items():
            _, scores = _run_variant(prov, tpl, examples, metric)
            report[metric][tag] = aggregate(scores)

    print("%-14s %8s %8s %10s %8s" % ("metric", "v1 mean", "v2 mean",
                                      "delta B-A", "winner"))
    print("-" * 54)
    for metric in ("exact_match", "contains"):
        a = report[metric]["v1"]["mean"]
        b = report[metric]["v2"]["mean"]
        delta = b - a
        winner = "v2" if delta > 0 else ("v1" if delta < 0 else "tie")
        print("%-14s %8.3f %8.3f %+10.3f %8s" % (metric, a, b, delta, winner))
    print("\nNote: few-shot v2 emits the bare label, so it wins on exact_match;")
    print("verbose v1 still contains the right word, so 'contains' ties.")

    _rule("4. second task: entity extraction (regex + length scorers)")
    tpl_ner = PromptTemplate.from_file(_p("prompts", "extract_entities_v1.j2"))
    ner_examples = load_jsonl(_p("evals", "ner_small.jsonl"))
    rows_ner = run_sync(prov, tpl_ner, ner_examples,
                        concurrency=2, rate_per_min=6000, target_key="label")
    json_shape = r'\{.*"people".*"orgs".*"locations".*\}'
    well_formed = [score("regex", r["output"], None, pattern=json_shape)
                   for r in rows_ner]
    nonempty = [score("length", r["output"], None, min_chars=2)
                for r in rows_ner]
    print("sample output: %s" % rows_ner[0]["output"])
    print("valid-JSON-shape (regex) mean: %.3f (n=%d)"
          % (aggregate(well_formed)["mean"], aggregate(well_formed)["n"]))
    print("non-empty (length) mean:       %.3f (n=%d)"
          % (aggregate(nonempty)["mean"], aggregate(nonempty)["n"]))
    print("(heuristic extractor is approximate; this pass checks output shape,")
    print(" not entity accuracy - swap in a real provider for that.)")

    _rule("SMOKE OK")
    print("provider=mock (deterministic rule-based, no keys/network)")
    print("template render + few-shot assembly + mock runner + local scorers"
          " + A/B all ran.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
