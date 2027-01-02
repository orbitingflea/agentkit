"""Render packaged Markdown. Named sections start with a standalone <!-- name -->."""

import re
from functools import cache
from pathlib import Path
from string import Template


def _templates_dir() -> Path | None:
    module_file = globals().get("__file__")
    if not isinstance(module_file, str) or not module_file:
        return None
    try:
        templates_dir = Path(module_file).resolve().parent / "templates"
        return templates_dir if templates_dir.is_dir() else None
    except OSError:
        return None


@cache
def _templates(path: str) -> dict[str, Template]:
    templates_dir = _templates_dir()
    if templates_dir is not None:
        text = (templates_dir / f"{path}.md").read_text(encoding="utf-8")
    else:
        from importlib.resources import files

        text = (
            files(__package__)
            .joinpath("templates", f"{path}.md")
            .read_text(encoding="utf-8")
        )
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
