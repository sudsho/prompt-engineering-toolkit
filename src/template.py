"""Jinja2-backed prompt template wrapper."""

import os
import re
from typing import Any, Dict, List, Optional

from jinja2 import Environment, FileSystemLoader, StrictUndefined, meta


_VAR_RE = re.compile(r"\{\{\s*(\w+)")


class PromptTemplate(object):
    """A Jinja2 template with variable validation.

    The template can be loaded from a file under a templates dir, or built
    from a raw string. Calling `.render(**ctx)` returns the formatted prompt.
    """

    def __init__(self, name, source, env=None):
        self.name = name
        self.source = source
        self._env = env or _make_env()
        self._template = self._env.from_string(source)
        self.variables = sorted(meta.find_undeclared_variables(
            self._env.parse(source)))

    @classmethod
    def from_file(cls, path):
        with open(path, "r", encoding="utf-8") as fh:
            src = fh.read()
        name = os.path.splitext(os.path.basename(path))[0]
        return cls(name, src)

    def required_vars(self):
        return list(self.variables)

    def render(self, **ctx):
        missing = [v for v in self.variables if v not in ctx]
        if missing:
            raise ValueError("missing template vars: %s" % missing)
        return self._template.render(**ctx).strip() + "\n"

    def __repr__(self):
        return "PromptTemplate(name=%r, vars=%r)" % (self.name, self.variables)


def _make_env(templates_dir=None):
    if templates_dir and os.path.isdir(templates_dir):
        loader = FileSystemLoader(templates_dir)
    else:
        loader = None
    return Environment(
        loader=loader,
        undefined=StrictUndefined,
        keep_trailing_newline=True,
        autoescape=False,
    )


def load_dir(templates_dir):
    """Load every `*.j2` template in a directory, returning {name: PromptTemplate}."""
    out = {}
    for fn in sorted(os.listdir(templates_dir)):
        if not fn.endswith(".j2"):
            continue
        path = os.path.join(templates_dir, fn)
        t = PromptTemplate.from_file(path)
        out[t.name] = t
    return out
