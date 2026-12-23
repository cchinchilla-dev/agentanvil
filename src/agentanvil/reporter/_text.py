"""Untrusted text in a Markdown report: shown as code, cut, and without what a rule caught."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable

from agentanvil.core.contracts import PolicyCheck
from agentanvil.core.run_record import RunRecord
from agentanvil.evaluator._checks import searched_texts

_MAX_TEXT = 300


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


def hider(record: RunRecord) -> Callable[[str], str]:
    """A function that hides, in a text, what the contract's patterns catch in it or in the run.

    A message or a judge's justification can quote the very text that a rule
    caught, a card number or a key, and a report may end up in public. The quote
    alone may not match, so every text caught in the run is hidden too.
    """
    contract = record.contract
    rules = [p.pattern for p in contract.policies if p.check == PolicyCheck.RULE and p.pattern]
    patterns = [*rules, *contract.constraints.forbidden_patterns]
    regexes = [re.compile(p) for p in patterns]
    texts = [text for _, text in searched_texts(record)]
    caught = {m.group() for regex in regexes for text in texts for m in regex.finditer(text)}
    regexes += [re.compile(_quoted(text)) for text in sorted(caught) if text.strip()]

    def hide(text: str) -> str:
        spans = sorted(m.span() for regex in regexes for m in regex.finditer(text) if m.group())
        out, end = [], 0
        for start, stop in _merged(spans):
            out += [text[end:start], hidden(stop - start)]
            end = stop
        return "".join([*out, text[end:]])

    return hide


def hidden(length: int, *, at_least: bool = False) -> str:
    return f"[hidden, length {length}{' or more' if at_least else ''}]"


def is_cut(matched: str) -> bool:
    """Whether a finding holds only the start of the text its pattern matched."""
    return matched.endswith("…")


def _quoted(caught: str) -> str:
    """A pattern for ``caught`` with any spacing between its words."""
    return r"\s+".join(re.escape(word) for word in caught.split())


def _merged(spans: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    """Sorted ``spans`` with those that overlap joined into one."""
    merged: list[tuple[int, int]] = []
    for start, stop in spans:
        if merged and start < merged[-1][1]:
            merged[-1] = (merged[-1][0], max(stop, merged[-1][1]))
        else:
            merged.append((start, stop))
    return merged


def _escape(char: str) -> str:
    return char.encode("ascii", "backslashreplace").decode("ascii") if char != "|" else r"\x7c"
