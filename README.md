# prompt-engineering-toolkit (`pet`)

A small toolkit for managing LLM prompts as templates, running them across a
labeled eval set, and comparing two prompt variants on the same data (A/B).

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

You want to know: which prompt is best on this dataset, by what margin?

## Approach

- prompts live as Jinja2 `.j2` templates under `prompts/`
- eval sets live as JSONL under `evals/` with one example per line
- the runner takes a template + eval set + provider, makes async calls with
  rate limiting, and writes raw outputs to sqlite
- the eval module scores outputs against `target` using one of: exact match,
  contains, regex, embedding cosine, BLEU, or a custom python function
- A/B compare picks the better prompt and reports the delta

## Metrics

- `exact_match` - output stripped == target
- `contains` - target substring is in output
- `regex` - output matches a pattern
- `semantic` - embedding cosine similarity (uses OpenAI ada-002)
- `bleu` - small standalone BLEU (corpus-of-one)
- `custom` - point at a `module:fn` for any python callable

## Providers

- OpenAI (chat completions)
- Anthropic (`claude-instant`, `claude-1`)
- HuggingFace inference API (optional)
- echo (for tests / local dry runs)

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
Dockerfile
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

## Docker

```
docker build -t pet .
docker run --rm \
    -e OPENAI_API_KEY=$OPENAI_API_KEY \
    -v "$PWD/runs:/app/runs" \
    pet run prompts/classify_sentiment_v1.j2 evals/sentiment_small.jsonl
```

The image installs `pet` in editable mode and uses `pet` as its entrypoint.

## Tests

```
pytest -q tests/
```

The CI config lives at `ci/test.yml.example`; copy it to
`.github/workflows/test.yml` once your account has the `workflow` token scope.

## Status

Template engine, sqlite store, async runner, A/B compare, and CLI all
working. Tested with OpenAI 0.27 and Anthropic 0.2.10.
