"""The fields a prompt template needs, in Python's format syntax or Jinja's, found by parsing only.

A Jinja template is parsed, never rendered, so reading one runs none of its code.
"""

from __future__ import annotations

import string
from collections.abc import Iterator
from pathlib import Path

from jinja2 import Environment, TemplateError, meta

from agentanvil.analyzer.profile import Prompt

TEMPLATE_SUFFIXES = (".j2", ".jinja", ".jinja2")
_JINJA = Environment(autoescape=True)


def template_vars(text: str, *, jinja: bool = False) -> list[str]:
    """The names a template needs, in order of first use; sorted for Jinja, which has no order."""
    if jinja:
        try:
            return sorted(meta.find_undeclared_variables(_JINJA.parse(text)))
        except (TemplateError, RecursionError):
            return []
    try:
        fields = list(_format_fields(text, nested=True))
    except ValueError:
        return []
    names = (f.split(".")[0].split("[")[0] for f in fields)
    return list(dict.fromkeys(n for n in names if n and not n.isdigit()))


def template_file(file: Path, source: str) -> Prompt | None:
    """A Jinja template file as a prompt named after it; ``None`` if it is not UTF-8 text."""
    try:
        text = file.read_bytes().decode("utf-8-sig")
    except (OSError, UnicodeDecodeError):
        return None
    if not text.strip():
        return None
    return Prompt(
        source_file=source,
        source_line=1,
        name=file.stem,
        text=text,
        template_vars=template_vars(text, jinja=True),
    )


def _format_fields(text: str, *, nested: bool) -> Iterator[str]:
    """Each replacement field, and those inside a format spec such as ``{amount:{width}f}``."""
    for _, field, spec, _ in string.Formatter().parse(text):
        if field is not None:
            yield field
        if spec and nested:
            yield from _format_fields(spec, nested=False)
