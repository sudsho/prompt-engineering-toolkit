"""`pet` command-line interface."""

import json
import os
import sys

import click
import yaml
from rich.console import Console
from rich.table import Table

from .eval import aggregate, score
from .llm import get_provider
from .runner import load_jsonl, run as run_sync
from .store import Store
from .template import PromptTemplate


CONSOLE = Console()


def _load_config(path):
    if not os.path.isfile(path):
        return {}
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


@click.group()
@click.option("--config", "config_path", default="configs/default.yaml",
              show_default=True, help="path to yaml config")
@click.option("--db", "db_path", default=None, help="sqlite db path override")
@click.pass_context
def cli(ctx, config_path, db_path):
    """pet: prompt-engineering toolkit."""
    cfg = _load_config(config_path)
    db = db_path or cfg.get("db", {}).get("path", "runs.db")
    ctx.obj = {"cfg": cfg, "store": Store(db_path=db)}


@cli.command("new")
@click.argument("name")
@click.option("--dir", "templates_dir", default="prompts",
              show_default=True)
def cmd_new(name, templates_dir):
    """Scaffold a new prompt template under templates_dir/."""
    if not os.path.isdir(templates_dir):
        os.makedirs(templates_dir, exist_ok=True)
    path = os.path.join(templates_dir, name + ".j2")
    if os.path.exists(path):
        click.echo("error: %s already exists" % path, err=True)
        sys.exit(1)
    src = (
        "# new prompt template\n"
        "# variables in scope: {{ input }}\n\n"
        "{{ input }}\n"
    )
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(src)
    click.echo("created %s" % path)


@cli.command("run")
@click.argument("template_path")
@click.argument("evalset_path")
@click.option("--provider", default=None, help="provider name (openai|anthropic|echo)")
@click.option("--model", default=None)
@click.option("--metric", default=None)
@click.option("--target-key", default="label", show_default=True)
@click.option("--concurrency", default=None, type=int)
@click.option("--rate", "rate_per_min", default=None, type=int)
@click.option("--notes", default=None)
@click.pass_context
def cmd_run(ctx, template_path, evalset_path, provider, model, metric,
            target_key, concurrency, rate_per_min, notes):
    """Run a template over an eval set and store results."""
    cfg = ctx.obj["cfg"]
    store = ctx.obj["store"]
    provider = provider or cfg.get("llm", {}).get("default_provider", "openai")
    p_cfg = cfg.get("llm", {}).get(provider, {}) or {}
    model = model or p_cfg.get("model")
    metric = metric or cfg.get("eval", {}).get("default_metric", "exact_match")
    concurrency = concurrency or cfg.get("runner", {}).get("concurrency", 4)
    rate_per_min = rate_per_min or cfg.get("runner", {}).get("rate_limit_per_min", 60)

    tpl = PromptTemplate.from_file(template_path)
    p_kw = dict(p_cfg)
    if model:
        p_kw["model"] = model
    prov = get_provider(provider, **p_kw)
    examples = load_jsonl(evalset_path)
    pr = store.upsert_prompt(tpl.name, tpl.source)
    run_row = store.create_run(
        prompt_id=pr.id, evalset=os.path.basename(evalset_path),
        provider=provider, model=model or "", notes=notes,
    )
    rows = run_sync(
        prov, tpl, examples,
        store=store, run=run_row,
        concurrency=concurrency, rate_per_min=rate_per_min,
        target_key=target_key,
    )
    # Score after the fact so metric choice is decoupled from generation.
    # Also persist the per-row score so `pet export` shows it.
    scores = []
    for r in rows:
        if r["error"]:
            scores.append(0.0)
            store.update_score(run_row.id, r["idx"], 0.0)
            continue
        if r["target"] is None:
            continue
        s = score(metric, r["output"], r["target"])
        scores.append(s)
        store.update_score(run_row.id, r["idx"], s)
    agg = aggregate(scores)
    store.finish_run(run_row.id, status="done")
    CONSOLE.print("[bold green]run %d[/] %s on %s -> %s mean=%.3f (n=%d)" % (
        run_row.id, tpl.name, os.path.basename(evalset_path), metric,
        agg["mean"], agg["n"]))


@cli.command("ab")
@click.argument("a_path")
@click.argument("b_path")
@click.argument("evalset_path")
@click.option("--provider", default=None)
@click.option("--model", default=None)
@click.option("--metric", default=None)
@click.option("--target-key", default="label", show_default=True)
@click.option("--concurrency", default=None, type=int)
@click.option("--rate", "rate_per_min", default=None, type=int)
@click.pass_context
def cmd_ab(ctx, a_path, b_path, evalset_path, provider, model, metric,
           target_key, concurrency, rate_per_min):
    """A/B compare two prompt templates on the same eval set."""
    cfg = ctx.obj["cfg"]
    store = ctx.obj["store"]
    provider = provider or cfg.get("llm", {}).get("default_provider", "openai")
    p_cfg = cfg.get("llm", {}).get(provider, {}) or {}
    model = model or p_cfg.get("model")
    metric = metric or cfg.get("eval", {}).get("default_metric", "exact_match")
    concurrency = concurrency or cfg.get("runner", {}).get("concurrency", 4)
    rate_per_min = rate_per_min or cfg.get("runner", {}).get("rate_limit_per_min", 60)

    tpl_a = PromptTemplate.from_file(a_path)
    tpl_b = PromptTemplate.from_file(b_path)
    examples = load_jsonl(evalset_path)
    p_kw = dict(p_cfg)
    if model:
        p_kw["model"] = model
    results = {}
    for tag, tpl in [("A", tpl_a), ("B", tpl_b)]:
        prov = get_provider(provider, **p_kw)
        pr = store.upsert_prompt(tpl.name, tpl.source)
        run_row = store.create_run(
            prompt_id=pr.id, evalset=os.path.basename(evalset_path),
            provider=provider, model=model or "", notes="ab:%s" % tag,
        )
        rows = run_sync(
            prov, tpl, examples,
            store=store, run=run_row,
            concurrency=concurrency, rate_per_min=rate_per_min,
            target_key=target_key,
        )
        scores = []
        for r in rows:
            if r["error"] or r["target"] is None:
                scores.append(0.0)
                store.update_score(run_row.id, r["idx"], 0.0)
            else:
                s = score(metric, r["output"], r["target"])
                scores.append(s)
                store.update_score(run_row.id, r["idx"], s)
        store.finish_run(run_row.id, status="done")
        results[tag] = {
            "name": tpl.name, "run_id": run_row.id,
            "agg": aggregate(scores),
        }

    table = Table(title="A/B compare (%s, %s)" % (metric, os.path.basename(evalset_path)))
    table.add_column("variant")
    table.add_column("template")
    table.add_column("run_id", justify="right")
    table.add_column("n", justify="right")
    table.add_column("mean", justify="right")
    table.add_column("stderr", justify="right")
    for tag in ("A", "B"):
        r = results[tag]
        table.add_row(tag, r["name"], str(r["run_id"]),
                      str(r["agg"]["n"]),
                      "%.3f" % r["agg"]["mean"],
                      "%.3f" % r["agg"]["stderr"])
    CONSOLE.print(table)
    delta = results["B"]["agg"]["mean"] - results["A"]["agg"]["mean"]
    winner = "B" if delta > 0 else ("A" if delta < 0 else "tie")
    CONSOLE.print("[bold]delta (B - A) = %+.3f, winner: %s[/]" % (delta, winner))


@cli.command("ls")
@click.pass_context
def cmd_ls(ctx):
    """List runs."""
    store = ctx.obj["store"]
    runs = store.list_runs()
    table = Table(title="runs")
    table.add_column("id", justify="right")
    table.add_column("prompt_id", justify="right")
    table.add_column("evalset")
    table.add_column("provider")
    table.add_column("model")
    table.add_column("status")
    table.add_column("created_at")
    for r in runs:
        table.add_row(
            str(r.id), str(r.prompt_id), r.evalset, r.provider, r.model,
            r.status, r.created_at.isoformat(timespec="seconds"),
        )
    CONSOLE.print(table)


@cli.command("eval")
@click.argument("run_id", type=int)
@click.option("--metric", default=None)
@click.pass_context
def cmd_eval(ctx, run_id, metric):
    """Score (or re-score) a stored run with the chosen metric."""
    cfg = ctx.obj["cfg"]
    store = ctx.obj["store"]
    metric = metric or cfg.get("eval", {}).get("default_metric", "exact_match")
    rows = store.results_for(run_id)
    if not rows:
        click.echo("no results for run %d" % run_id, err=True)
        sys.exit(1)
    scores = []
    for row in rows:
        if row.error or row.target is None:
            scores.append(0.0)
            store.update_score(run_id, row.idx, 0.0)
            continue
        s = score(metric, row.output, row.target)
        scores.append(s)
        store.update_score(run_id, row.idx, s)
    agg = aggregate(scores)
    CONSOLE.print("[bold]run %d[/] metric=%s mean=%.3f stderr=%.3f n=%d" % (
        run_id, metric, agg["mean"], agg["stderr"], agg["n"]))


@cli.command("export")
@click.argument("run_id", type=int)
@click.option("--csv", "csv_path", default=None,
              help="output csv path (default: stdout)")
@click.pass_context
def cmd_export(ctx, run_id, csv_path):
    """Export per-example results for a run to CSV."""
    import csv as _csv
    store = ctx.obj["store"]
    rows = store.results_for(run_id)
    headers = ["idx", "input", "output", "target", "score",
               "latency_ms", "tokens_in", "tokens_out", "error"]
    if csv_path:
        fh = open(csv_path, "w", newline="", encoding="utf-8")
    else:
        fh = sys.stdout
    try:
        w = _csv.writer(fh)
        w.writerow(headers)
        for r in rows:
            w.writerow([
                r.idx, r.input_json, r.output, r.target, r.score,
                r.latency_ms, r.tokens_in, r.tokens_out, r.error,
            ])
    finally:
        if csv_path:
            fh.close()
            click.echo("wrote %s" % csv_path)


if __name__ == "__main__":
    cli()
