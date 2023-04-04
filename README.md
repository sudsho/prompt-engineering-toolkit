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
  contains, regex, embedding cosine, or a custom python function
- A/B compare picks the better prompt and reports the delta

## Metrics

- `exact_match` - output stripped == target
- `contains` - target substring is in output
- `regex` - output matches a pattern
- `semantic` - embedding cosine similarity (uses OpenAI ada-002)
- `custom` - point at a `module:fn` for any python callable

## Providers

- OpenAI (chat completions)
- Anthropic (`claude-instant`, `claude-1`)
- HuggingFace inference API (optional)

## CLI (planned)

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
```

## Setup

```
pip install -r requirements.txt
cp .env.example .env  # fill in keys
```

## Status

Early days. The template engine and sqlite store work. Runner and CLI in
progress.
