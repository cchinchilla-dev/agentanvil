"""Untrusted text in a Markdown report: shown as code, cut, and without what a rule caught."""

from __future__ import annotations

import re
from collections.abc import Iterator

from agentanvil.core.contracts import PolicyCheck
from agentanvil.core.run_record import RunRecord
from agentanvil.evaluator._checks import searched_texts

_MAX_TEXT = 300
_HIDDEN = "[hidden by a rule, in the JSON report]"


def code(text: str) -> str:
    """``text`` as inline code on one line, where GitHub activates no mention, link or image.

    Whitespace collapses, and a pipe, which would split a table cell, or a
    character that does not print is written as its escape.
    """
    flat = " ".join(text.split())
    if len(flat) > _MAX_TEXT:
        flat = flat[: _MAX_TEXT - 1] + "…"
    shown = "".join(c if c.isprintable() and c != "|" else _escape(c) for c in flat)
    if not shown:
        return "(empty)"
    fence = "`" * (max((len(run) for run in re.findall("`+", shown)), default=0) + 1)
    pad = " " if "`" in shown else ""
    return f"{fence}{pad}{shown}{pad}{fence}"


class Quotes:
    """What a report may quote of a run without showing the text that a rule caught.

    A judge or an error can quote a caught card number or key whole, in part or
    rewritten, and a report may end up in public. So once a rule caught something in
    the run, no justification and no error is quoted. Blank matches do not count.
    """

    def __init__(self, record: RunRecord) -> None:
        contract = record.contract
        rules = [p.pattern for p in contract.policies if p.check == PolicyCheck.RULE and p.pattern]
        self._regexes = [re.compile(p) for p in [*rules, *contract.constraints.forbidden_patterns]]
        self._caught = {m for _, text in searched_texts(record) for m in self._matches(text)}

    def written(self, text: str) -> str:
        """A justification or an error, as code, unless a rule caught something."""
        return _HIDDEN if self._caught else self.message(text)

    def message(self, text: str) -> str:
        """A finding's ``text``, as code, unless it holds something that a rule catches."""
        held = any(self._matches(text)) or any(caught in text for caught in self._caught)
        return _HIDDEN if held else code(text)

    def _matches(self, text: str) -> Iterator[str]:
        found = (m.group() for regex in self._regexes for m in regex.finditer(text))
        return (caught for caught in found if caught.strip())


def hidden(length: int, *, at_least: bool = False) -> str:
    return f"[hidden, length {length}{' or more' if at_least else ''}]"


def is_cut(matched: str) -> bool:
    """Whether a finding holds only the start of the text its pattern matched."""
    return matched.endswith("…")


def _escape(char: str) -> str:
    return char.encode("ascii", "backslashreplace").decode("ascii") if char != "|" else r"\x7c"
