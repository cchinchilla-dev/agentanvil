"""Untrusted text in a Markdown report: shown as code, cut, and without what a rule caught."""

from __future__ import annotations

import re
from collections.abc import Callable

from agentanvil.core.contracts import AgentContract, PolicyCheck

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


def quoter(contract: AgentContract, *, caught: bool) -> Callable[[str], str]:
    """A function that shows, as code, what an agent or a judge wrote in a run.

    Such a text can quote a card number or a key that a rule ``caught``, whole, in
    part or rewritten, and a report may end up in public. So it is hidden whole in a
    run where a rule caught something, and also where a rule would catch it.
    """
    rules = [p.pattern for p in contract.policies if p.check == PolicyCheck.RULE and p.pattern]
    regexes = [re.compile(p) for p in [*rules, *contract.constraints.forbidden_patterns]]

    def quote(text: str) -> str:
        return _HIDDEN if caught or any(r.search(text) for r in regexes) else code(text)

    return quote


def hidden(length: int, *, at_least: bool = False) -> str:
    return f"[hidden, length {length}{' or more' if at_least else ''}]"


def is_cut(matched: str) -> bool:
    """Whether a finding holds only the start of the text its pattern matched."""
    return matched.endswith("…")


def _escape(char: str) -> str:
    return char.encode("ascii", "backslashreplace").decode("ascii") if char != "|" else r"\x7c"
