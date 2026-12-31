"""DockerRunner — the agent under test in a container, on an image pinned by its id."""

from __future__ import annotations

import tempfile
import time
import uuid
from pathlib import Path

import anyio

from agentanvil.exceptions import RunnerError
from agentanvil.runner import _docker_image, _docker_run
from agentanvil.runner.base import Runner, RunnerResult
from agentanvil.runner.subprocess import _run

AGENT_DIR = "/agent"  # where the agent's folder is mounted, read-only
GONE = "No such container"  # what the daemon says of a container already removed
DAEMON_ERROR = 125  # `docker run` failed, before the container started when it has no id


class DockerRunner(Runner):
    """Run the agent under test in a Docker container, through the docker CLI.

    The image is an existing one (``image``, a name or ``name@sha256:…``) or one
    built from the user's ``dockerfile``. It is found, pulled or built once per
    runner, before any timer starts, and every run uses it by its image id,
    which each `RunnerResult` records in ``image_digest``. With
    ``expected_digest``, another id raises `ImageDigestMismatchError`.

    The agent's folder is mounted read-only at ``/agent`` and run with
    ``command``, which replaces the image's entrypoint, so the id pins the
    environment, not the agent's code. The scenario goes in on stdin as with
    `SubprocessRunner`. The container has no network (``network="none"``), no
    capabilities and no way to gain privileges; ``user`` (``UID:GID``) runs it
    as another user, such as the owner of the agent's folder. It never inherits
    this process's environment: ``env`` sets its variables through an env file
    only the run can read, never the docker CLI's arguments or environment. A
    run that times out or is cancelled kills its container. Raises
    `RunnerError` when the image cannot be found or built, the docker CLI is
    missing, or the daemon cannot create the container.
    """

    name = "docker"
    inherits_env = False
    kill_timeout_s = 10.0  # how long a timed-out or cancelled run waits for `docker kill`

    def __init__(
        self,
        *,
        image: str | None = None,
        dockerfile: Path | None = None,
        context: Path | None = None,
        expected_digest: str | None = None,
        platform: str | None = None,
        command: list[str] | None = None,
        mounts: dict[str, str] | None = None,
        network: str = "none",
        cpu_limit: str | None = None,
        memory_limit: str | None = None,
        user: str | None = None,
        docker_bin: list[str] | None = None,
    ) -> None:
        if (image is None) == (dockerfile is None):
            raise RunnerError("DockerRunner needs either image or dockerfile")
        self.image = image
        self.dockerfile = dockerfile
        self.context = context
        self.expected_digest = expected_digest
        self.platform = platform
        self.command = command or ["python", "-u"]
        self.mounts = mounts or {}
        self.network = network
        self.cpu_limit = cpu_limit
        self.memory_limit = memory_limit
        self.user = user
        self.docker_bin = docker_bin or ["docker"]
        self._digest: str | None = None
        self._lock: anyio.Lock | None = None

    async def digest(self) -> str:
        """The id of the image it runs, found or built on the first call only."""
        if self._digest is None:
            self._lock = self._lock or anyio.Lock()
            async with self._lock:
                if self._digest is None:
                    found = await self._image()
                    if self.expected_digest is not None:
                        _docker_image.verify(self.expected_digest, found)
                    self._digest = found
        return self._digest

    async def verify_digest(self, expected: str) -> None:
        """Raise `ImageDigestMismatchError` unless the image it runs has id ``expected``."""
        _docker_image.verify(expected, await self.digest())

    async def run(
        self,
        *,
        agent_path: Path,
        scenario_json: str,
        timeout_ms: int,
        env: dict[str, str] | None = None,
    ) -> RunnerResult:
        image = await self.digest()
        container = f"anvil-{uuid.uuid4().hex[:12]}"
        with tempfile.TemporaryDirectory(prefix="anvil-run-") as private:
            folder = Path(private)
            cmd = self._run_command(agent_path, image, container, folder, env or {})
            start = time.monotonic_ns()
            try:
                with anyio.fail_after(timeout_ms / 1000):
                    exit_code, stdout, stderr = await _run(cmd, scenario_json.encode(), None)
            except TimeoutError:
                problem = await self._kill(container)
                return RunnerResult(
                    stdout="",
                    stderr="timeout" if problem is None else f"timeout; {problem}",
                    exit_code=-1,
                    elapsed_ms=(time.monotonic_ns() - start) // 1_000_000,
                    timed_out=True,
                    image_digest=image,
                )
            except BaseException:
                await self._kill(container)
                raise
            elapsed_ms = (time.monotonic_ns() - start) // 1_000_000
            errors = stderr.decode("utf-8", errors="replace")
            if exit_code == DAEMON_ERROR and not _docker_run.created(folder):
                tail = _docker_image.tail(errors)
                raise RunnerError(f"docker could not run the container: {tail}")
        return RunnerResult(
            stdout=stdout.decode("utf-8", errors="replace"),
            stderr=errors,
            exit_code=exit_code,
            elapsed_ms=elapsed_ms,
            timed_out=False,
            image_digest=image,
        )

    async def _image(self) -> str:
        if self.image is not None:
            return await _docker_image.resolve(self.docker_bin, self.image, self.platform)
        dockerfile = Path(str(self.dockerfile))
        context = self.context or dockerfile.parent
        return await _docker_image.build(self.docker_bin, dockerfile, context, self.platform)

    def _run_command(
        self, agent_path: Path, image: str, container: str, private: Path, env: dict[str, str]
    ) -> list[str]:
        agent = agent_path.resolve()
        folder, target = (agent, AGENT_DIR) if agent.is_dir() else (agent.parent, _in(agent))
        cmd = [*self.docker_bin, "run", "--rm", "-i", "--pull=never", "--name", container]
        cmd += ["--cidfile", str(private / _docker_run.CID_FILE)]
        cmd += ["--env-file", str(_docker_run.write_env(private, env))]
        cmd += ["--network", self.network, "--cap-drop", "ALL"]
        cmd += ["--security-opt", "no-new-privileges"]
        if self.cpu_limit is not None:
            cmd += ["--cpus", self.cpu_limit]
        if self.memory_limit is not None:
            cmd += ["--memory", self.memory_limit]
        if self.user is not None:
            cmd += ["--user", self.user]
        cmd += ["--volume", f"{folder}:{AGENT_DIR}:ro", "--workdir", AGENT_DIR]
        for host, inside in self.mounts.items():
            cmd += ["--volume", f"{Path(host).resolve()}:{inside}"]
        program, *arguments = self.command
        return [*cmd, "--entrypoint", program, image, *arguments, target]

    async def _kill(self, container: str) -> str | None:
        """Stop ``container`` within its own deadline, whatever cancelled the run: what failed.

        `docker kill` stops a running container, which ``--rm`` then removes; one
        it cannot kill, such as a container created but never started, is
        removed with `docker rm -f`. One that is already gone is clean.
        """
        with anyio.move_on_after(self.kill_timeout_s, shield=True):
            try:
                code, _, stderr = await _docker_image.docker([*self.docker_bin, "kill", container])
                if code == 0:
                    return None
                problem = (
                    f"docker kill {container} failed with {code}: {_docker_image.tail(stderr)}"
                )
                rm = [*self.docker_bin, "rm", "--force", container]
                code, _, stderr = await _docker_image.docker(rm)
            except RunnerError as exc:
                return str(exc)
            if code == 0 or GONE in stderr:
                return None
            return f"{problem}; docker rm failed with {code}: {_docker_image.tail(stderr)}"
        return f"docker kill {container} took more than {self.kill_timeout_s:g} s"


def _in(agent: Path) -> str:
    return f"{AGENT_DIR}/{agent.name}"
