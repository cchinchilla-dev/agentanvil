"""What `version` shows besides the version: the installed extras and the commit."""

from __future__ import annotations

import json
import re
from importlib import metadata

DIST = "agentanvil"
EXTRA = re.compile(r"""extra\s*==\s*["']([^"']+)["']""")
NAME = re.compile(r"[A-Za-z0-9._-]+")


def installed_extras() -> list[str]:
    """The extras, in name order, each of whose required packages is installed."""
    needs: dict[str, list[str]] = {}
    for requirement in metadata.requires(DIST) or []:
        extra, name = EXTRA.search(requirement), NAME.match(requirement)
        if extra is not None and name is not None:
            needs.setdefault(extra.group(1), []).append(name.group())
    return [extra for extra in sorted(needs) if all(_installed(name) for name in needs[extra])]


def commit() -> str | None:
    """The commit it was installed from, when pip or uv installed it from a git URL."""
    try:
        text = metadata.distribution(DIST).read_text("direct_url.json")
        found = json.loads(text or "null")["vcs_info"]["commit_id"]
    except (metadata.PackageNotFoundError, ValueError, TypeError, KeyError):
        return None
    return found if isinstance(found, str) else None


def _installed(name: str) -> bool:
    try:
        metadata.version(name)
    except metadata.PackageNotFoundError:
        return False
    return True
