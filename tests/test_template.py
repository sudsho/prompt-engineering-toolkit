import os
import tempfile

import pytest

from src.template import PromptTemplate, load_dir


def test_render_basic():
    t = PromptTemplate("greet", "Hello {{ name }}!")
    out = t.render(name="world")
    assert out.startswith("Hello world")


def test_required_vars():
    t = PromptTemplate("g", "Hello {{ name }}, your role is {{ role }}.")
    assert sorted(t.required_vars()) == ["name", "role"]


def test_missing_var_raises():
    t = PromptTemplate("g", "Hi {{ name }}")
    with pytest.raises(ValueError):
        t.render()


def test_default_filter():
    t = PromptTemplate("g", "n={{ n | default(5) }}")
    assert "n=5" in t.render()
    assert "n=9" in t.render(n=9)


def test_load_dir(tmp_path):
    (tmp_path / "a.j2").write_text("alpha {{ x }}", encoding="utf-8")
    (tmp_path / "b.j2").write_text("beta {{ y }}", encoding="utf-8")
    loaded = load_dir(str(tmp_path))
    assert set(loaded.keys()) == {"a", "b"}
    assert loaded["a"].required_vars() == ["x"]


def test_from_file(tmp_path):
    p = tmp_path / "ner.j2"
    p.write_text("Extract entities from {{ text }}", encoding="utf-8")
    t = PromptTemplate.from_file(str(p))
    assert t.name == "ner"
    assert "entities" in t.render(text="Apple ...")
