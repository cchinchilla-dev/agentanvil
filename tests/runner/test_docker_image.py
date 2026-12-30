"""DockerRunner's image: found, pulled or built once, then pinned and checked by its id."""

from __future__ import annotations

from pathlib import Path

import anyio
import pytest

from agentanvil.exceptions import ImageDigestMismatchError, RunnerError
from agentanvil.runner import DockerRunner
from tests.runner.docker_fakes import AGENTS, IMAGE_ID, FakeDocker

OTHER_ID = "sha256:" + "b" * 64
ECHO = AGENTS / "echo.py"


async def test_docker_runner_uses_prebuilt_image_ref(docker: FakeDocker) -> None:
    runner = docker.runner()
    for _ in range(2):
        result = await runner.run(agent_path=ECHO, scenario_json="{}", timeout_ms=10_000)
        assert result.image_digest == IMAGE_ID
    assert len(docker.calls("image inspect")) == 1
    assert [IMAGE_ID in c for c in docker.calls("run")] == [True, True]


async def test_runs_that_start_together_look_the_image_up_once(docker: FakeDocker) -> None:
    runner = docker.runner()
    found: list[str] = []

    async def look() -> None:
        found.append(await runner.digest())

    async with anyio.create_task_group() as tg:
        for _ in range(3):
            tg.start_soon(look)
    assert found == [IMAGE_ID] * 3
    assert len(docker.calls("image inspect")) == 1


async def test_an_image_that_is_not_here_is_pulled_for_its_platform(docker: FakeDocker) -> None:
    docker.set(registry={"agent:2": OTHER_ID})
    runner = docker.runner(image="agent:2", platform="linux/amd64")
    assert await runner.digest() == OTHER_ID
    assert docker.calls("pull") == [["pull", "--platform", "linux/amd64", "agent:2"]]


async def test_an_image_that_cannot_be_pulled_is_a_runner_error(docker: FakeDocker) -> None:
    with pytest.raises(RunnerError, match="could not find or pull agent:9: .*access denied"):
        await docker.runner(image="agent:9").digest()


async def test_docker_runner_builds_from_dockerfile_and_resolves_digest(
    docker: FakeDocker, tmp_path: Path
) -> None:
    docker.set(build=OTHER_ID)
    dockerfile = tmp_path / "Dockerfile"
    runner = docker.runner(image=None, dockerfile=dockerfile, platform="linux/arm64")
    result = await runner.run(agent_path=ECHO, scenario_json="{}", timeout_ms=10_000)
    await runner.run(agent_path=ECHO, scenario_json="{}", timeout_ms=10_000)
    assert result.image_digest == OTHER_ID
    [build] = docker.calls("build")
    assert build[:3] == ["build", "--file", str(dockerfile)]
    assert build[-3:] == ["--platform", "linux/arm64", str(tmp_path)]


async def test_a_build_that_fails_is_a_runner_error(docker: FakeDocker, tmp_path: Path) -> None:
    runner = docker.runner(image=None, dockerfile=tmp_path / "Dockerfile", context=tmp_path)
    with pytest.raises(RunnerError, match="docker build of .* failed with 1: .*failed to solve"):
        await runner.digest()


async def test_docker_runner_verify_digest_fails_on_drift(docker: FakeDocker) -> None:
    runner = docker.runner()
    await runner.verify_digest(IMAGE_ID)
    with pytest.raises(ImageDigestMismatchError) as caught:
        await runner.verify_digest(OTHER_ID)
    assert (caught.value.expected, caught.value.actual) == (OTHER_ID, IMAGE_ID)


async def test_an_expected_digest_is_checked_before_any_run(docker: FakeDocker) -> None:
    runner = docker.runner(expected_digest=OTHER_ID)
    with pytest.raises(ImageDigestMismatchError, match="expected sha256:b+, got sha256:a+"):
        await runner.run(agent_path=ECHO, scenario_json="{}", timeout_ms=10_000)
    assert docker.calls("run") == []


async def test_a_stopped_daemon_is_a_runner_error(docker: FakeDocker) -> None:
    docker.set(down=True)
    with pytest.raises(RunnerError, match="Cannot connect to the Docker daemon"):
        await docker.runner().digest()


async def test_without_the_docker_cli_it_says_so(tmp_path: Path) -> None:
    runner = DockerRunner(image="agent:1", docker_bin=[str(tmp_path / "docker")])
    with pytest.raises(RunnerError, match="not found: DockerRunner needs the docker CLI"):
        await runner.digest()


@pytest.mark.parametrize("sources", [{}, {"image": "a:1", "dockerfile": Path("Dockerfile")}])
def test_it_needs_an_image_or_a_dockerfile(sources: dict[str, object]) -> None:
    with pytest.raises(RunnerError, match="either image or dockerfile"):
        DockerRunner(**sources)  # type: ignore[arg-type]
