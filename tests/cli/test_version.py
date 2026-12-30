"""`agentanvil version`: the version, the installed extras and the commit."""

from __future__ import annotations

from importlib import metadata

import pytest
from typer.testing import CliRunner

from agentanvil import __version__
from agentanvil.cli import _version
from agentanvil.cli.main import app

REQUIRES = [
    "pydantic>=2",
    'agentloom>=0.5; extra == "agentloom"',
    "z3-solver>=4.13 ; extra == 'analysis'",
    'agentloom>=0.5; extra == "all"',
    'z3-solver>=4.13; extra == "all"',
]


class Dist:
    def __init__(self, direct_url: str | None) -> None:
        self.direct_url = direct_url

    def read_text(self, name: str) -> str | None:
        return self.direct_url if name == "direct_url.json" else None


def installed(*names: str):  # type: ignore[no-untyped-def]
    def version(name: str) -> str:
        if name not in names:
            raise metadata.PackageNotFoundError(name)
        return "1.0"

    return version


def test_cli_version_prints_installed_extras(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_version, "installed_extras", lambda: ["agentloom", "analysis"])
    monkeypatch.setattr(_version, "commit", lambda: "0123456789abcdef")
    result = CliRunner().invoke(app, ["version"])
    assert result.exit_code == 0
    assert result.stdout.splitlines() == [
        f"agentanvil {__version__}",
        "extras: agentloom, analysis",
        "commit: 0123456789ab",
    ]


def test_without_extras_or_a_git_install_it_says_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_version, "installed_extras", lambda: [])
    monkeypatch.setattr(_version, "commit", lambda: None)
    result = CliRunner().invoke(app, ["version"])
    assert result.stdout.splitlines()[1:] == ["extras: none"]


@pytest.mark.parametrize(
    ("packages", "extras"),
    [
        ((), []),
        (("agentloom",), ["agentloom"]),
        (("agentloom", "z3-solver"), ["agentloom", "all", "analysis"]),
    ],
)
def test_an_extra_counts_when_all_its_packages_are_installed(
    monkeypatch: pytest.MonkeyPatch, packages: tuple[str, ...], extras: list[str]
) -> None:
    monkeypatch.setattr(metadata, "requires", lambda dist: REQUIRES)
    monkeypatch.setattr(metadata, "version", installed(*packages))
    assert _version.installed_extras() == extras


@pytest.mark.parametrize(
    ("direct_url", "found"),
    [
        ('{"url": "https://x", "vcs_info": {"vcs": "git", "commit_id": "abc"}}', "abc"),
        ('{"url": "file:///x", "dir_info": {}}', None),
        (None, None),
        ("not json", None),
        ('{"vcs_info": {"commit_id": 7}}', None),
    ],
    ids=["git", "local", "index", "unreadable", "not-a-string"],
)
def test_the_commit_comes_from_a_git_install_only(
    monkeypatch: pytest.MonkeyPatch, direct_url: str | None, found: str | None
) -> None:
    monkeypatch.setattr(metadata, "distribution", lambda dist: Dist(direct_url))
    assert _version.commit() == found


def test_without_the_package_installed_there_is_no_commit(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(dist: str) -> Dist:
        raise metadata.PackageNotFoundError(dist)

    monkeypatch.setattr(metadata, "distribution", missing)
    assert _version.commit() is None
