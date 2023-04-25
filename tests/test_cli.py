import os

from click.testing import CliRunner

from src.cli import cli


def test_pet_new_creates_template(tmp_path):
    runner = CliRunner()
    cfg = tmp_path / "configs" / "default.yaml"
    cfg.parent.mkdir(parents=True)
    cfg.write_text("db:\n  path: %s\n" % str(tmp_path / "runs.db"))
    tdir = tmp_path / "prompts"
    res = runner.invoke(
        cli,
        ["--config", str(cfg), "new", "my_prompt", "--dir", str(tdir)],
    )
    assert res.exit_code == 0, res.output
    assert (tdir / "my_prompt.j2").exists()
    assert "{{ input }}" in (tdir / "my_prompt.j2").read_text()


def test_pet_new_refuses_overwrite(tmp_path):
    runner = CliRunner()
    cfg = tmp_path / "configs" / "default.yaml"
    cfg.parent.mkdir(parents=True)
    cfg.write_text("db:\n  path: %s\n" % str(tmp_path / "runs.db"))
    tdir = tmp_path / "prompts"
    tdir.mkdir()
    (tdir / "x.j2").write_text("existing")
    res = runner.invoke(
        cli,
        ["--config", str(cfg), "new", "x", "--dir", str(tdir)],
    )
    assert res.exit_code != 0
    assert "already exists" in (res.output + (res.stderr_bytes or b"").decode("utf-8", "ignore"))


def test_pet_ls_empty(tmp_path):
    runner = CliRunner()
    cfg = tmp_path / "configs" / "default.yaml"
    cfg.parent.mkdir(parents=True)
    cfg.write_text("db:\n  path: %s\n" % str(tmp_path / "runs.db"))
    res = runner.invoke(cli, ["--config", str(cfg), "ls"])
    assert res.exit_code == 0
    # Header row should still print even with no runs.
    assert "runs" in res.output.lower()


def test_pet_run_with_echo_provider(tmp_path):
    runner = CliRunner()
    cfg = tmp_path / "configs" / "default.yaml"
    cfg.parent.mkdir(parents=True)
    cfg.write_text(
        "db:\n  path: %s\n"
        "llm:\n  default_provider: echo\n"
        "  echo:\n    model: echo\n"
        "runner:\n  concurrency: 1\n  rate_limit_per_min: 6000\n"
        "eval:\n  default_metric: contains\n"
        % str(tmp_path / "runs.db")
    )
    tpl = tmp_path / "prompts" / "echo.j2"
    tpl.parent.mkdir(parents=True)
    tpl.write_text("Q: {{ q }}", encoding="utf-8")
    evalset = tmp_path / "evals" / "small.jsonl"
    evalset.parent.mkdir(parents=True)
    evalset.write_text(
        '{"q": "alpha", "label": "alpha"}\n'
        '{"q": "beta",  "label": "beta"}\n',
        encoding="utf-8",
    )
    res = runner.invoke(
        cli,
        ["--config", str(cfg), "run", str(tpl), str(evalset),
         "--provider", "echo", "--metric", "contains"],
    )
    assert res.exit_code == 0, res.output
    assert "mean=" in res.output
