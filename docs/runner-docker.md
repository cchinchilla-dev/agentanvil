# DockerRunner — the agent in a container, on a pinned image

`agentanvil.runner.DockerRunner` runs the agent under test in a Docker
container. It speaks the same [runner protocol](runner-protocol.md) as
`SubprocessRunner`, so the pipeline takes either. What it adds is a fixed
environment: every run uses the same image, named by its image id, and each
`RunnerResult` records that id in `image_digest`.

It drives the `docker` CLI, so it needs Docker (or a compatible CLI, such as
Colima's or Podman's) on the `PATH`, and no Python package beyond AgentAnvil.
`DOCKER_HOST` and the CLI's context work as usual.

```python
from pathlib import Path

from agentanvil.runner import DockerRunner

runner = DockerRunner(image="python:3.12-slim")                  # an existing image
runner = DockerRunner(dockerfile=Path("agent/Dockerfile"))       # or one you build

result = await runner.run(
    agent_path=Path("agent/agent.py"),
    scenario_json='{"scenario_id": "s1", "inputs": {"input": "hi"}}',
    timeout_ms=60_000,
)
print(result.image_digest)  # sha256:…
```

## From the CLI

`agentanvil run --runner docker` runs each scenario in a container, and the
reports record the image id of every run:

```bash
agentanvil run agent.py -c contract.yaml --runner docker --image python:3.12-slim
agentanvil run agent.py -c contract.yaml --runner docker --dockerfile agent/Dockerfile \
    --network bridge --env OPENAI_API_KEY --user "$(id -u):$(id -g)"
```

`--image` or `--dockerfile` picks the image; `--network` (`none` by default),
`--user` and `--env NAME`, once per variable of your environment the agent
needs, set up the container. `--record` needs the default
`--runner subprocess`, and `replay` always runs the agent as a subprocess: the
recording proxy listens on this machine, where a container does not reach it.

## The image

| Option | Meaning |
|---|---|
| `image` | A name (`python:3.12-slim`) or a name with a digest (`name@sha256:…`). Pulled when it is not on the machine. |
| `dockerfile`, `context` | Your `Dockerfile`, built with `docker build`; the context is its folder unless given. AgentAnvil never writes a Dockerfile. |
| `expected_digest` | The image id the runs must use; another one raises `ImageDigestMismatchError`, a `RunnerError`, before any run. |
| `platform` | `linux/amd64`, `linux/arm64`…, for the pull or the build. |

The image is found, pulled or built once per runner, before the first run and
outside its timeout. From then on each run starts the container by the image's
id, with `--pull=never`, so the image cannot change under a suite.
`verify_digest(expected)` checks it again whenever you need to.

The id differs between platforms: an image built on an arm64 Mac and the same
one on an amd64 CI runner have different ids, so pin one per platform. A
rebuild from the same `Dockerfile` is not the same image either: with Docker's
containerd image store each build gets a new id, even from its cache. To repeat
a run, pin `image=<id>` instead of building again.

## The agent

The agent's folder is mounted read-only at `/agent`, which is also the working
directory, and the container runs `command` (`python -u` by default) on
`/agent/<file>`, or on `/agent` for a directory with a `__main__.py`. `command`
replaces the image's `ENTRYPOINT`, so the agent runs even on an image built to
start something else. The image id pins the environment the agent runs in, not
the agent's code.

The container never inherits AgentAnvil's environment, and the pipeline does
not hand it one: it gets the image's variables, the `env` you pass and, when
the pipeline records or replays, the proxy's. `env` goes to the docker CLI in
an env file only the run can read, deleted when it ends, so a key shows in
neither the command line nor the CLI's own environment, and a `DOCKER_HOST` in
it reaches the agent, not the CLI. A value with a line break raises
`RunnerError`, since an env file cannot hold one. Pass only what the agent
needs: a variable such as `PATH` would replace the image's.

## Isolation

| Option | Default | Meaning |
|---|---|---|
| `network` | `"none"` | The container's network. |
| `cpu_limit`, `memory_limit` | none | `--cpus` and `--memory`. |
| `mounts` | none | Host folders to mount, `{"recordings": "/recordings"}`, read-write. |
| `user` | the image's | `UID:GID` the agent runs as, such as the owner of its folder. |

Every container also runs with `--cap-drop ALL` and
`--security-opt no-new-privileges`, and is removed when it ends. With no
capabilities, even the container's root reads and writes a mounted folder only
where its permissions let it: the agent's folder must be readable by the
image's user, or by all (a folder only its owner can open, such as a `0700`
temporary one, fails with "Permission denied"), and a folder the agent writes
to must be writable by it. `user` set to the owner's ids lets the agent read
its folder, which stays read-only, and write to a mounted folder where that
owner can write.

With no network, the agent can reach neither an LLM API nor the transport proxy
on the host. Any live LLM call needs a network: `network="bridge"` for the API
itself, which also lets `RecordingBackend` inside the agent record to a mounted
folder (`mounts={"recordings": "/recordings"}`), or, on Linux,
`network="host"` to reach the proxy on the host. A replay from mounted
recordings, with `MockBackend`, needs no network.

## Errors and timeouts

The agent's own exit code and stderr come back in the `RunnerResult`, as with
`SubprocessRunner`, 125 included. A `RunnerError` means the run could not
happen: no `image` or `dockerfile` (or both), no docker CLI, a daemon it cannot
reach, an image it cannot pull or build, or a container the daemon could not
create (exit 125 before the container has an id).

Each container has a name, and when a run times out or is cancelled AgentAnvil
kills it, not only the docker CLI, which would leave it running; a container it
cannot kill, such as one created but never started, it removes with
`docker rm --force`. It waits up to `kill_timeout_s` (10 s) for both; a cleanup
that fails or takes longer is added to the result's stderr after `timeout`. A
timed-out result has `timed_out=True` and `exit_code=-1`.

## Testing against Docker

The DockerRunner tests in the default suite use a fake docker CLI. The ones
against a real daemon are marked `docker`, left out by default and skipped when
no daemon answers:

```bash
uv run pytest tests/runner/test_docker_daemon.py -m docker -v
```

They build a small image from `tests/fixtures/docker_agents/echo/`, pulling
`python:3.12-slim` the first time, and mount folders from pytest's temporary
directory: with Colima or Docker Desktop on macOS, point `--basetemp` at a folder
the VM mounts writable, such as one under your home. CI runs them in the `Docker`
workflow when the runner changes, every night and on demand.
