"""The runner `run` puts the agent in: a subprocess of this machine, or a Docker container."""

from __future__ import annotations

import os
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path

import typer

from agentanvil.runner import DockerRunner, Runner, SubprocessRunner


def subprocess_runner() -> SubprocessRunner:
    """The agent as a subprocess of the ``python`` in PATH, or else of this one."""
    return SubprocessRunner([shutil.which("python") or sys.executable, "-u"])


def runner_from(
    name: str,
    *,
    image: str | None,
    dockerfile: Path | None,
    network: str | None,
    env: Sequence[str],
    user: str | None,
    record: bool,
) -> tuple[Runner, dict[str, str] | None]:
    """The runner ``run`` asked for, and the environment its agent gets (None: this one's)."""
    docker_options = {
        "--image": image is not None,
        "--dockerfile": dockerfile is not None,
        "--network": network is not None,
        "--env": bool(env),
        "--user": user is not None,
    }
    if name not in ("subprocess", "docker"):
        raise typer.BadParameter(f"{name!r} is not subprocess or docker", param_hint="--runner")
    if name == "subprocess":
        given = [option for option, set_ in docker_options.items() if set_]
        if given:
            raise typer.BadParameter(f"{', '.join(given)} needs --runner docker")
        return subprocess_runner(), None
    if (image is None) == (dockerfile is None):
        raise typer.BadParameter("--runner docker needs --image or --dockerfile, not both")
    if record:
        raise typer.BadParameter(
            "--record needs --runner subprocess: a container cannot reach the recording proxy"
        )
    missing = [variable for variable in env if variable not in os.environ]
    if missing:
        raise typer.BadParameter(
            f"{', '.join(missing)} is not in the environment", param_hint="--env"
        )
    runner = DockerRunner(image=image, dockerfile=dockerfile, network=network or "none", user=user)
    return runner, {variable: os.environ[variable] for variable in env}
