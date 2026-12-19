"""Render packaged Markdown. Named sections start with a standalone <!-- name -->."""

import re
from functools import cache
from importlib.resources import files
from string import Template


@cache
def _templates(path: str) -> dict[str, Template]:
    source = files(__package__).joinpath("templates", path + ".md")
    text = source.read_text(encoding="utf-8")
    parts = re.split(r"^<!-- ([a-z_]+) -->\n", text, flags=re.MULTILINE)
    result = {"": Template(parts[0].rstrip("\n"))}
    for key, body in zip(parts[1::2], parts[2::2], strict=True):
        if key in result:
            raise ValueError(f"duplicate section {path}#{key}")
        result[key] = Template(body.rstrip("\n"))
    return result


def _template(name: str) -> Template:
    path, _, section = name.partition("#")
    return _templates(path)[section]


def literal_prefix(name: str) -> str:
    """Read the fixed text before the first field for transcript recognition."""
    template = _template(name)
    match = template.pattern.search(template.template)
    return template.template[: match.start()] if match else template.template


def render(name: str, /, **values: object) -> str:
    """Substitute placeholders once, leaving inserted user text untouched."""
    return _template(name).substitute(values)
