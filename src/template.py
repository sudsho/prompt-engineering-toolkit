"""Prompt template (placeholder)."""


def render(s, ctx):
    # TODO: switch to jinja2
    out = s
    for k, v in ctx.items():
        out = out.replace("{{" + k + "}}", str(v))
    return out
