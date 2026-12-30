"""Fixtures of the runner tests: a fake docker CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.runner.docker_fakes import DOCKER_HOST, IMAGE_ID, FakeDocker

RUNNING = {"containers": {}, "killed": [], "removed": [], "hosts": []}


@pytest.fixture
def docker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeDocker:
    """A fake docker CLI with one local image, ``agent:1``."""
    path = tmp_path / "docker-state.json"
    state = {"images": {"agent:1": IMAGE_ID}, "registry": {}, "build": None, "calls": []}
    path.write_text(json.dumps({**state, **RUNNING}), encoding="utf-8")
    monkeypatch.setenv("FAKE_DOCKER_STATE", str(path))
    monkeypatch.setenv("DOCKER_HOST", DOCKER_HOST)
    return FakeDocker(path)
