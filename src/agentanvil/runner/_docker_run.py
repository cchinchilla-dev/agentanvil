"""The files of one DockerRunner run: the agent's variables and the container's id."""

from __future__ import annotations

import os
from pathlib import Path

from agentanvil.exceptions import RunnerError

ENV_FILE = "env"  # the agent's variables, read by the docker CLI, never in its arguments
CID_FILE = "cid"  # written by the docker CLI once the container exists
_UNSAFE_VALUE = frozenset("\r\n\0")


def write_env(folder: Path, env: dict[str, str]) -> Path:
    """Write ``env`` as a docker env file only its owner can read, in ``folder``.

    Raises `RunnerError` for a name or value the env file format cannot hold.
    """
    lines = []
    for name, value in env.items():
        if not _kept(name):
            raise RunnerError(f"DockerRunner cannot pass the variable {name!r} to a container")
        if _UNSAFE_VALUE & set(value):
            raise RunnerError(f"DockerRunner cannot pass {name}: its value has a line break")
        lines.append(f"{name}={value}\n")
    path = folder / ENV_FILE
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as file:
        file.writelines(lines)
    return path


def _kept(name: str) -> bool:
    """Whether docker's env file parser reads ``name`` as written: no comment, BOM or blank."""
    if not name or name[0] in "#\ufeff":
        return False
    return not any(char.isspace() or char in "=\0" for char in name)


def created(folder: Path) -> bool:
    """Whether the docker CLI created the container, so its exit code is the agent's."""
    return (folder / CID_FILE).exists()
