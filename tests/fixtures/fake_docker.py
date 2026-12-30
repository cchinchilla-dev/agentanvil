"""A fake docker CLI for the DockerRunner tests: image inspect, pull, build, run and kill.

Its state is a JSON file named by ``FAKE_DOCKER_STATE``: ``images`` maps each
local reference to its id, ``registry`` the references it can pull, ``build``
the id a build gives (or ``null`` to fail), and ``down`` makes every command
fail as a stopped daemon would. Each call appends its arguments to ``calls``.
``run`` replaces itself with the agent, ``python`` meaning this interpreter and
``/agent`` the mounted folder, so its process is the container's and ``kill``
stops it.
"""

from __future__ import annotations

import json
import os
import signal
import sys
from pathlib import Path

STATE = Path(os.environ["FAKE_DOCKER_STATE"])


def main(args: list[str]) -> int:
    state = json.loads(STATE.read_text(encoding="utf-8"))
    state["calls"].append(args)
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
    if args[0] == "kill":
        pid = state["containers"].pop(args[1], None)
        save(state)
        if pid is not None:
            os.kill(pid, signal.SIGKILL)
        return 0
    return run(state, args)


def run(state: dict[str, object], args: list[str]) -> int:
    images = state["images"]
    assert isinstance(images, dict)
    rest, names, volumes = args[1:], [], {}
    while rest[0].startswith("-"):
        flag = rest.pop(0)
        if flag in {"--rm", "-i", "--pull=never"}:
            continue
        value = rest.pop(0)
        if flag == "--name":
            containers = state["containers"]
            assert isinstance(containers, dict)
            containers[value] = os.getpid()
            save(state)
        elif flag == "--env":
            names.append(value)
        elif flag == "--volume":
            host, inside = value.split(":")[:2]
            volumes[inside] = host
    image, command = rest[0], rest[1:]
    if image not in images.values():
        sys.stderr.write(f"Unable to find image '{image}' locally\n")
        return 125
    command = [sys.executable if part == "python" else mounted(part, volumes) for part in command]
    env = {name: os.environ[name] for name in names if name in os.environ}
    os.chdir(volumes["/agent"])
    os.execve(command[0], command, env)


def mounted(part: str, volumes: dict[str, str]) -> str:
    """``part`` on the host, when it is a path inside the agent's mount."""
    if part == "/agent" or part.startswith("/agent/"):
        return volumes["/agent"] + part[len("/agent") :]
    return part


def save(state: dict[str, object]) -> None:
    STATE.write_text(json.dumps(state), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
