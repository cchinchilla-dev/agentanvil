"""A fake docker CLI for the DockerRunner tests: image inspect, pull, build, run, kill and rm.

Its state is a JSON file named by ``FAKE_DOCKER_STATE``: ``images`` maps each
local reference to its id, ``registry`` the references it can pull, ``build``
the id a build gives (or ``null`` to fail), ``down`` makes every command fail
as a stopped daemon would, and ``kill`` breaks the cleanup: ``"fails"`` both
``docker kill`` and ``docker rm``, ``"stalls"`` them, and ``"not running"``
only ``docker kill``, as for a container created but never started. Each call
appends its arguments to ``calls`` and its ``DOCKER_HOST`` to ``hosts``. ``run``
starts the agent in a process of its own, the container, with ``python``
meaning this interpreter, ``/agent`` the mounted folder and only the env file's
variables; ``containers`` maps each running container to that process, and
``killed`` and ``removed`` list the ones ``kill`` and ``rm`` stopped.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

STATE = Path(os.environ["FAKE_DOCKER_STATE"])
VALUED = {"--name", "--cidfile", "--env-file", "--entrypoint", "--volume"}


def main(args: list[str]) -> int:
    state = load()
    state["calls"].append(args)
    state["hosts"].append(os.environ.get("DOCKER_HOST"))
    save(state)
    if state.get("down"):
        sys.stderr.write("Cannot connect to the Docker daemon\n")
        return 1
    if args[:2] == ["image", "inspect"]:
        found = state["images"].get(args[-1])
        if found is None:
            sys.stderr.write(f"Error: No such image: {args[-1]}\n")
            return 1
        print(found)
        return 0
    if args[0] == "pull":
        found = state["registry"].get(args[-1])
        if found is None:
            sys.stderr.write(f"Error: pull access denied for {args[-1]}\n")
            return 1
        state["images"][args[-1]] = found
        save(state)
        return 0
    if args[0] == "build":
        if state["build"] is None:
            sys.stderr.write("ERROR: failed to solve: process did not complete\n")
            return 1
        Path(args[args.index("--iidfile") + 1]).write_text(state["build"], encoding="utf-8")
        state["images"][state["build"]] = state["build"]
        save(state)
        return 0
    if args[0] in {"kill", "rm"}:
        return kill(state, args)
    return run(state, args)


def kill(state: dict[str, dict[str, int] | list[str]], args: list[str]) -> int:
    """``kill`` stops a running container; ``rm --force`` removes any, as ``--rm`` would."""
    container, mode = args[-1], state.get("kill")
    if mode == "stalls":
        time.sleep(60)
    pid = state["containers"].get(container)
    if pid is None:
        sys.stderr.write(f"Error response from daemon: No such container: {container}\n")
        return 1
    if mode == "fails" or (mode == "not running" and args[0] == "kill"):
        sys.stderr.write(f"Error response from daemon: cannot kill container: {container}\n")
        return 1
    os.kill(pid, signal.SIGKILL)
    state = load()
    state["containers"].pop(container, None)
    state["killed" if args[0] == "kill" else "removed"].append(container)
    save(state)
    return 0


def run(state: dict[str, object], args: list[str]) -> int:
    images = state["images"]
    assert isinstance(images, dict)
    rest, flags, volumes = args[1:], {}, {}
    while rest[0].startswith("-"):
        flag = rest.pop(0)
        if flag in VALUED:
            flags[flag] = rest.pop(0)
        elif flag not in {"--rm", "-i", "--pull=never"}:
            rest.pop(0)
        if flag == "--volume":
            host, inside = flags[flag].split(":")[:2]
            volumes[inside] = host
    if rest[0] not in images.values():
        sys.stderr.write(f"Unable to find image '{rest[0]}' locally\n")
        return 125
    Path(flags["--cidfile"]).write_text(flags["--name"], encoding="utf-8")
    lines = Path(flags["--env-file"]).read_text(encoding="utf-8").splitlines()
    env = dict(line.split("=", 1) for line in lines)
    command = [flags["--entrypoint"], *rest[1:]]
    command = [sys.executable if part == "python" else mounted(part, volumes) for part in command]
    workload = subprocess.Popen(command, env=env, cwd=volumes["/agent"])
    state = load()
    state["containers"][flags["--name"]] = workload.pid
    save(state)
    code = workload.wait()
    state = load()
    state["containers"].pop(flags["--name"], None)
    save(state)
    return code


def mounted(part: str, volumes: dict[str, str]) -> str:
    """``part`` on the host, when it is a path inside the agent's mount."""
    if part == "/agent" or part.startswith("/agent/"):
        return volumes["/agent"] + part[len("/agent") :]
    return part


def load() -> dict[str, dict[str, int] | list[str]]:
    return dict(json.loads(STATE.read_text(encoding="utf-8")))


def save(state: dict[str, object]) -> None:
    written = STATE.with_name(f"{STATE.name}.{os.getpid()}")
    written.write_text(json.dumps(state), encoding="utf-8")
    os.replace(written, STATE)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
