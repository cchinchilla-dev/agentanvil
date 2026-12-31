"""DockerRunner against a real Docker daemon, run with ``pytest -m docker``; skipped without one."""

from __future__ import annotations

import json
import subprocess
from functools import partial
from pathlib import Path

import anyio
import pytest

from agentanvil.exceptions import ImageDigestMismatchError, RunnerError
from agentanvil.runner import DockerRunner

pytestmark = pytest.mark.docker

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"
CONTEXT = FIXTURES / "docker_agents" / "echo"
ECHO = FIXTURES / "runner_agents" / "echo.py"
SLEEP = FIXTURES / "runner_agents" / "sleep.py"
TAG = "agentanvil-test/echo:docker-daemon"


def docker(*args: str, timeout: float = 600) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["docker", *args], capture_output=True, text=True, timeout=timeout, check=False
    )


def containers() -> set[str]:
    """The names of every ``anvil-`` container the daemon has, running or not."""
    listed = docker("ps", "--all", "--filter", "name=anvil-", "--format", "{{.Names}}")
    assert listed.returncode == 0, listed.stderr
    return set(listed.stdout.split())


async def none_left_but(before: set[str]) -> None:
    """Wait for the daemon to remove a killed container, which ``--rm`` does after the kill."""
    with anyio.fail_after(10):
        while not containers() <= before:
            await anyio.sleep(0.2)


def agent(folder: Path, code: str) -> Path:
    """An agent in ``folder``, which a container with no capabilities can read."""
    folder.chmod(0o755)
    path = folder / "agent.py"
    path.write_text(code, encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def image() -> str:
    """The test image's id, built once by a DockerRunner."""
    try:
        up = docker("version", timeout=30).returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        up = False
    if not up:
        pytest.skip("needs a Docker daemon")
    return anyio.run(DockerRunner(dockerfile=CONTEXT / "Dockerfile").digest)


async def test_the_id_of_a_build_is_the_id_its_name_resolves_to(image: str, tmp_path: Path) -> None:
    iidfile = tmp_path / "iid"
    built = docker("build", "--quiet", "--iidfile", str(iidfile), "--tag", TAG, str(CONTEXT))
    assert built.returncode == 0, built.stderr
    tagged = iidfile.read_text(encoding="utf-8").strip()
    assert tagged.startswith("sha256:")
    assert await DockerRunner(image=TAG).digest() == tagged
    assert await DockerRunner(image=tagged).digest() == tagged
    assert await DockerRunner(image=image).digest() == image


async def test_the_agent_runs_instead_of_the_images_entrypoint(image: str) -> None:
    scenario = json.dumps({"scenario_id": "s1", "inputs": {"input": "hi"}})
    result = await DockerRunner(image=image).run(
        agent_path=ECHO, scenario_json=scenario, timeout_ms=60_000
    )
    assert (result.exit_code, result.timed_out, result.image_digest) == (0, False, image)
    assert json.loads(result.stdout)["received"]["scenario_id"] == "s1"


async def test_another_expected_digest_stops_before_any_run(image: str) -> None:
    runner = DockerRunner(image=image, expected_digest="sha256:" + "0" * 64)
    with pytest.raises(ImageDigestMismatchError):
        await runner.run(agent_path=ECHO, scenario_json="{}", timeout_ms=60_000)


async def test_with_no_network_the_agent_reaches_nothing(image: str, tmp_path: Path) -> None:
    probe = agent(
        tmp_path,
        "import socket\n"
        "try:\n"
        "    socket.create_connection(('1.1.1.1', 53), timeout=3)\n"
        "    print('reached')\n"
        "except OSError:\n"
        "    print('blocked')\n",
    )
    result = await DockerRunner(image=image).run(
        agent_path=probe, scenario_json="{}", timeout_ms=60_000
    )
    assert result.stdout == "blocked\n", result.stderr


async def test_env_reaches_the_agent_and_never_the_docker_cli(image: str) -> None:
    env = {"AGENTANVIL_PROBE": "kept", "DOCKER_HOST": "tcp://127.0.0.1:1"}
    result = await DockerRunner(image=image).run(
        agent_path=ECHO, scenario_json="{}", timeout_ms=60_000, env=env
    )
    assert result.exit_code == 0, result.stderr
    assert json.loads(result.stdout)["env_probe"] == "kept"


async def test_a_mounted_folder_gets_what_the_agent_writes(image: str, tmp_path: Path) -> None:
    recordings = tmp_path / "recordings"
    recordings.mkdir(mode=0o777)
    recordings.chmod(0o777)
    writer = agent(tmp_path, "open('/recordings/out.txt', 'w').write('recorded')\n")
    runner = DockerRunner(image=image, mounts={str(recordings): "/recordings"})
    result = await runner.run(agent_path=writer, scenario_json="{}", timeout_ms=60_000)
    assert result.exit_code == 0, result.stderr
    assert (recordings / "out.txt").read_text(encoding="utf-8") == "recorded"


async def test_an_agent_that_exits_with_125_is_its_result(image: str, tmp_path: Path) -> None:
    exits = agent(tmp_path, "raise SystemExit(125)\n")
    result = await DockerRunner(image=image).run(
        agent_path=exits, scenario_json="{}", timeout_ms=60_000
    )
    assert (result.exit_code, result.timed_out) == (125, False)


async def test_a_container_docker_cannot_create_is_a_runner_error(image: str) -> None:
    runner = DockerRunner(image=image, memory_limit="not-a-size")
    with pytest.raises(RunnerError, match="could not run the container"):
        await runner.run(agent_path=ECHO, scenario_json="{}", timeout_ms=60_000)


async def test_a_run_that_times_out_leaves_no_container(image: str) -> None:
    before = containers()
    result = await DockerRunner(image=image).run(
        agent_path=SLEEP, scenario_json="{}", timeout_ms=3000
    )
    assert (result.timed_out, result.stderr) == (True, "timeout")
    await none_left_but(before)


async def test_a_cancelled_run_leaves_no_container(image: str) -> None:
    before = containers()
    run_sleep = partial(
        DockerRunner(image=image).run, agent_path=SLEEP, scenario_json="{}", timeout_ms=60_000
    )
    async with anyio.create_task_group() as tg:
        tg.start_soon(run_sleep)
        with anyio.fail_after(60):
            while containers() <= before:
                await anyio.sleep(0.2)
        tg.cancel_scope.cancel()
    await none_left_but(before)


async def test_a_container_already_gone_is_clean(image: str) -> None:
    assert await DockerRunner(image=image)._kill("anvil-never-created") is None
