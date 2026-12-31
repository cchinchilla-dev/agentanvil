"""Fixtures of the runner tests: a fake docker CLI."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.runner.docker_fakes import FakeDocker, fake_docker


@pytest.fixture
def docker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeDocker:
    """A fake docker CLI with one local image, ``agent:1``."""
    return fake_docker(tmp_path, monkeypatch)
