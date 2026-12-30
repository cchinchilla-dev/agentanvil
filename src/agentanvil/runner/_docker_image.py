"""The image a `DockerRunner` runs: found, pulled or built, and named by its image id."""

from __future__ import annotations

import tempfile
from pathlib import Path

import anyio

from agentanvil.exceptions import ImageDigestMismatchError, RunnerError

_TAIL = 2000  # characters of the docker CLI's stderr kept in an error


async def docker(command: list[str]) -> tuple[int, str, str]:
    """Run a docker CLI command to its end: its exit code, stdout and stderr.

    Raises `RunnerError` when the docker binary is not there.
    """
    try:
        done = await anyio.run_process(command, check=False)
    except FileNotFoundError as exc:
        raise RunnerError(f"{command[0]} not found: DockerRunner needs the docker CLI") from exc
    stdout, stderr = (out.decode("utf-8", errors="replace") for out in (done.stdout, done.stderr))
    return done.returncode, stdout, stderr


async def resolve(docker_bin: list[str], image: str, platform: str | None) -> str:
    """The id of ``image``, pulled first when it is not on this machine."""
    found = await _inspect(docker_bin, image)
    if found is not None:
        return found
    pull = [*docker_bin, "pull", *(["--platform", platform] if platform else []), image]
    code, _, stderr = await docker(pull)
    if code == 0 and (found := await _inspect(docker_bin, image)) is not None:
        return found
    raise RunnerError(f"docker could not find or pull {image}: {tail(stderr)}")


async def build(
    docker_bin: list[str], dockerfile: Path, context: Path, platform: str | None
) -> str:
    """The id of the image built from ``dockerfile`` in ``context``."""
    with tempfile.TemporaryDirectory(prefix="anvil-build-") as folder:
        iidfile = Path(folder) / "iid"
        command = [*docker_bin, "build", "--file", str(dockerfile), "--iidfile", str(iidfile)]
        command += [*(["--platform", platform] if platform else []), str(context)]
        code, _, stderr = await docker(command)
        if code != 0:
            raise RunnerError(f"docker build of {dockerfile} failed with {code}: {tail(stderr)}")
        return iidfile.read_text(encoding="utf-8").strip()


def verify(expected: str, actual: str) -> None:
    """Raise `ImageDigestMismatchError` when ``actual`` is not ``expected``."""
    if actual != expected:
        raise ImageDigestMismatchError(expected, actual)


def tail(text: str) -> str:
    """The end of what the docker CLI wrote, where its reason is."""
    text = text.strip()
    return text if len(text) <= _TAIL else "…" + text[-_TAIL:]


async def _inspect(docker_bin: list[str], image: str) -> str | None:
    code, stdout, _ = await docker([*docker_bin, "image", "inspect", "--format", "{{.Id}}", image])
    found = stdout.strip()
    return found if code == 0 and found else None
