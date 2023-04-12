"""`pet` command-line interface."""

import json
import os
import sys

import click
import yaml
from rich.console import Console
from rich.table import Table

from .store import Store
from .template import PromptTemplate, load_dir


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


if __name__ == "__main__":
    cli()
