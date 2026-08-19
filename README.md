# prompt-engineering-toolkit (`pet`)

A small toolkit for managing LLM prompts as templates, running them across a
labeled eval set, and comparing two prompt variants on the same data (A/B).

## Quick start (runs offline, no keys)

The toolkit ships with a deterministic rule-based `mock` provider, so the full
pipeline (template render, few-shot assembly, batch run, local scoring, A/B
compare) runs with no API keys and no network. This is the default provider.

```bash
pip install -r requirements.txt   # jinja2, click, sqlmodel, rich, numpy, pyyaml
python scripts/smoke.py           # or: make smoke
```

Real output:

```
====================================================================
2. mock runner + local scoring (per example, v2 few-shot)
====================================================================
review                                               pred      gold      hit
------------------------------------------------------------------------------
Best purchase I've made all year, exceeded my exp... positive  positive  OK
The package arrived smashed and the item didn't e... negative  negative  OK
It does what it says, no more no less.               neutral   neutral   OK
...
Met my expectations exactly, neither thrilled nor... negative  neutral   x

====================================================================
3. prompt-version comparison (A = v1, B = v2)
====================================================================
metric          v1 mean  v2 mean  delta B-A   winner
------------------------------------------------------
exact_match       0.000    0.917     +0.917       v2
contains          0.917    0.917     +0.000      tie

Note: few-shot v2 emits the bare label, so it wins on exact_match;
verbose v1 still contains the right word, so 'contains' ties.
```

That delta is the point of the toolkit: the few-shot variant (v2) makes the
model follow the "label only" instruction, so it wins on `exact_match`, while
`contains` cannot tell the two apart. The `mock` provider gets 11/12 sentiment
labels right by keyword rules (one negation case, "neither thrilled nor
disappointed", trips it), which is why the mean is 0.917 and not a rigged 1.0.

The same thing from the CLI (also offline, mock is the default provider):

```bash
pet ab prompts/classify_sentiment_v1.j2 prompts/classify_sentiment_v2.j2 \
    evals/sentiment_small.jsonl --metric exact_match
```

```
         A/B compare (exact_match, sentiment_small.jsonl)
| variant | template              | run_id |  n |  mean | stderr |
| A       | classify_sentiment_v1 |      1 | 12 | 0.000 |  0.000 |
| B       | classify_sentiment_v2 |      2 | 12 | 0.917 |  0.083 |
delta (B - A) = +0.917, winner: B
```

### What a real LLM adds

The `mock` provider is a stand-in that keeps the plumbing honest offline; it is
not a language model. Point the exact same templates, eval sets, and scorers at
a real provider to get real quality numbers:

```bash
export OPENAI_API_KEY=sk-...
pet ab prompts/classify_sentiment_v1.j2 prompts/classify_sentiment_v2.j2 \
    evals/sentiment_small.jsonl --provider openai --metric contains
```

A real model brings genuine language understanding (the mock only does keyword
matching and cannot do accurate entity extraction), handles reviews the lexicon
misses, and produces the token-usage / latency numbers the store records. The
`mock` path exists so you can develop templates, wire up eval sets, and verify
the harness before spending a single token.

## Why

Iterating on prompts by hand is messy. You change a few words, paste into the
playground, eyeball some outputs, and forget which version did better next
week. `pet` keeps the templates in version control, runs them in batch over a
JSONL eval set, scores the outputs with a chosen metric, and writes everything
to a sqlite DB so you can rank variants properly.

## Problem

You have:
- a labeled eval set (e.g. 200 reviews -> sentiment label)
- two or more candidate prompts
- access to OpenAI / Anthropic APIs

You want to know: which prompt is best on this dataset, by what margin.

## Approach

- prompts live as Jinja2 `.j2` templates under `prompts/`
- eval sets live as JSONL under `evals/` with one example per line
- the runner takes a template + eval set + provider, makes async calls with a
  concurrency semaphore and a token-bucket rate limiter, and writes raw
  outputs to sqlite
- the eval module scores outputs against `target` using one of: exact match,
  contains substring, or regex match
- A/B compare picks the better prompt on that metric and reports the delta

## Metrics

- `exact_match` - output stripped == target (case-insensitive)
- `contains` - target substring is in output
- `regex` - output matches a pattern
- `length` - output length is within `[min_chars, max_chars]` (well-formedness)

## Providers

- mock (deterministic rule-based, no key/network; the default, powers the offline smoke)
- OpenAI (chat completions)
- Anthropic (`claude-instant`, `claude-1`)
- echo (returns the prompt verbatim; used by the unit tests)

The `openai` and `anthropic` client libraries are imported lazily inside each
adapter, so the toolkit installs and runs without them present.

## CLI

```
pet new <template-name>          # scaffold a new prompt template
pet run <template> <evalset>     # run on an eval set, store results
pet ab <a> <b> <evalset>         # A/B compare two templates
pet ls                           # list runs
pet eval <run-id>                # show metrics for a stored run
pet export <run-id> --csv        # export run to csv
```

## Layout

```
prompts/      # jinja2 templates
evals/        # jsonl eval sets
configs/      # yaml configs
src/          # python source
  template.py
  runner.py
  eval.py
  store.py
  cli.py
  llm/
    openai.py
    anthropic.py
    local.py
tests/
notebooks/
ci/           # CI config example (copy to .github/workflows/)
```

## Setup

```
pip install -r requirements.txt
pip install -e .
cp .env.example .env  # fill in keys
```

## Quickstart

```bash
# 1. write or pick a template
pet new classify_sentiment

# 2. run it on the bundled small eval set
pet run prompts/classify_sentiment_v1.j2 evals/sentiment_small.jsonl \
    --provider openai --metric contains

# 3. add a v2 and A/B
pet ab prompts/classify_sentiment_v1.j2 prompts/classify_sentiment_v2.j2 \
    evals/sentiment_small.jsonl --metric contains

# 4. inspect / export
pet ls
pet export 1 --csv runs/run_1.csv
```

## Tests

```
pytest -q tests/
```

The CI config lives at `ci/test.yml.example`; copy it to
`.github/workflows/test.yml` to run it on GitHub Actions.

## Status

Personal toolkit, small scope. The bundled eval sets are tiny (12 sentiment,
8 NER examples) and only exist to smoke-test the pipeline end to end. The
offline smoke (`python scripts/smoke.py`) and the default `mock` provider let
the whole thing run with no keys; the walkthrough notebook does the same.
