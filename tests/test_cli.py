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
