"""The fake docker CLI wired for a test: its state, its calls and a runner that uses it."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

from agentanvil.runner import DockerRunner

if TYPE_CHECKING:
    import pytest

FAKE = Path(__file__).resolve().parent.parent / "fixtures" / "fake_docker.py"
AGENTS = Path(__file__).resolve().parent.parent / "fixtures" / "runner_agents"
IMAGE_ID = "sha256:" + "a" * 64
DOCKER_HOST = "unix:///run/fake-docker.sock"
RUNNING = {"containers": {}, "killed": [], "removed": [], "hosts": []}


class FakeDocker:
    """The state file of a fake docker CLI."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def set(self, **fields: Any) -> None:
        state = json.loads(self.path.read_text(encoding="utf-8"))
        self.path.write_text(json.dumps({**state, **fields}), encoding="utf-8")

    @property
    def state(self) -> dict[str, Any]:
        return dict(json.loads(self.path.read_text(encoding="utf-8")))

    def calls(self, command: str) -> list[list[str]]:
        """The arguments of each call whose first word, or two, is ``command``."""
        words = command.split()
        return [c for c in self.state["calls"] if c[: len(words)] == words]

    def runner(self, **options: Any) -> DockerRunner:
        options.setdefault("image", "agent:1")
        return DockerRunner(docker_bin=[sys.executable, str(FAKE)], **options)


def fake_docker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeDocker:
    """A fake docker CLI with one local image, ``agent:1``."""
    path = tmp_path / "docker-state.json"
    state = {"images": {"agent:1": IMAGE_ID}, "registry": {}, "build": None, "calls": []}
    path.write_text(json.dumps({**state, **RUNNING}), encoding="utf-8")
    monkeypatch.setenv("FAKE_DOCKER_STATE", str(path))
    monkeypatch.setenv("DOCKER_HOST", DOCKER_HOST)
    return FakeDocker(path)
