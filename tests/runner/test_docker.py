"""DockerRunner's runs: the protocol, the container's isolation, its env, mounts and cleanup."""

from __future__ import annotations

import json
import os
import re
import signal
from collections.abc import Iterator
from functools import partial
from pathlib import Path

import anyio
import pytest

from agentanvil.exceptions import RunnerError
from tests.runner.docker_fakes import AGENTS, DOCKER_HOST, IMAGE_ID, FakeDocker

ECHO = AGENTS / "echo.py"
SLEEP = AGENTS / "sleep.py"


@pytest.fixture
def leftovers(docker: FakeDocker) -> Iterator[None]:
    """Stop what a broken ``docker kill`` leaves running."""
    yield
    for pid in docker.state["containers"].values():
        os.kill(pid, signal.SIGKILL)


def flag(run: list[str], name: str) -> str:
    return run[run.index(name) + 1]


async def test_docker_runner_records_digest_in_result(docker: FakeDocker) -> None:
    scenario = json.dumps({"scenario_id": "s1", "inputs": {"input": "hi"}})
    result = await docker.runner().run(agent_path=ECHO, scenario_json=scenario, timeout_ms=10_000)
    assert (result.exit_code, result.timed_out, result.image_digest) == (0, False, IMAGE_ID)
    assert json.loads(result.stdout)["received"]["scenario_id"] == "s1"


async def test_docker_runner_network_none_by_default(docker: FakeDocker) -> None:
    await docker.runner().run(agent_path=ECHO, scenario_json="{}", timeout_ms=10_000)
    [run] = docker.calls("run")
    assert run[:5] == ["run", "--rm", "-i", "--pull=never", "--name"]
    flags = " ".join(run)
    assert "--network none --cap-drop ALL --security-opt no-new-privileges" in flags
    assert f"--volume {AGENTS}:/agent:ro --workdir /agent" in flags


async def test_the_command_replaces_the_images_entrypoint(docker: FakeDocker) -> None:
    await docker.runner().run(agent_path=ECHO, scenario_json="{}", timeout_ms=10_000)
    [run] = docker.calls("run")
    assert run[-5:] == ["--entrypoint", "python", IMAGE_ID, "-u", "/agent/echo.py"]


async def test_limits_a_user_and_another_network_reach_docker(docker: FakeDocker) -> None:
    runner = docker.runner(network="host", cpu_limit="1.5", memory_limit="512m", user="1000:1000")
    await runner.run(agent_path=ECHO, scenario_json="{}", timeout_ms=10_000)
    flags = " ".join(docker.calls("run")[0])
    assert "--network host" in flags
    assert "--cpus 1.5 --memory 512m --user 1000:1000" in flags


async def test_env_reaches_the_agent_through_a_file_it_deletes(docker: FakeDocker) -> None:
    env = {"AGENTANVIL_PROBE": "secret-value", "DOCKER_HOST": "tcp://elsewhere:2375"}
    result = await docker.runner().run(
        agent_path=ECHO, scenario_json="{}", timeout_ms=10_000, env=env
    )
    assert json.loads(result.stdout)["env_probe"] == "secret-value"
    [run] = docker.calls("run")
    assert not any("secret-value" in part for part in run)
    assert not Path(flag(run, "--env-file")).exists()
    assert docker.state["hosts"] == [DOCKER_HOST] * len(docker.state["calls"])


@pytest.mark.parametrize(
    ("env", "problem"),
    [
        pytest.param({"KEY": "a\nb"}, "cannot pass KEY: its value has a line break", id="value"),
        pytest.param({"A KEY": "x"}, "cannot pass the variable 'A KEY'", id="name"),
        pytest.param({"\u00a0KEY": "x"}, "cannot pass the variable", id="unicode-space"),
        pytest.param({"\ufeffKEY": "x"}, "cannot pass the variable", id="bom"),
        pytest.param({"\v#KEY": "x"}, "cannot pass the variable", id="comment"),
    ],
)
async def test_what_an_env_file_cannot_hold_is_a_runner_error(
    docker: FakeDocker, env: dict[str, str], problem: str
) -> None:
    with pytest.raises(RunnerError, match=problem):
        await docker.runner().run(agent_path=ECHO, scenario_json="{}", timeout_ms=10_000, env=env)
    assert docker.calls("run") == []


async def test_docker_runner_mounts_recordings_directory(
    docker: FakeDocker, tmp_path: Path
) -> None:
    recordings = tmp_path / "recordings"
    runner = docker.runner(mounts={str(recordings): "/recordings"})
    await runner.run(agent_path=ECHO, scenario_json="{}", timeout_ms=10_000)
    assert f"--volume {recordings.resolve()}:/recordings" in " ".join(docker.calls("run")[0])


async def test_a_directory_agent_runs_as_a_package(docker: FakeDocker, tmp_path: Path) -> None:
    (tmp_path / "__main__.py").write_text("print('from main')", encoding="utf-8")
    result = await docker.runner().run(agent_path=tmp_path, scenario_json="{}", timeout_ms=10_000)
    assert result.stdout == "from main\n"
    assert docker.calls("run")[0][-3:] == [IMAGE_ID, "-u", "/agent"]


async def test_the_agents_exit_code_and_stderr_are_kept(docker: FakeDocker) -> None:
    result = await docker.runner().run(
        agent_path=AGENTS / "error.py", scenario_json="{}", timeout_ms=10_000
    )
    assert (result.exit_code, result.stderr) == (1, "boom\n")


async def test_an_agent_that_exits_with_125_is_its_result(
    docker: FakeDocker, tmp_path: Path
) -> None:
    agent = tmp_path / "agent.py"
    agent.write_text("raise SystemExit(125)", encoding="utf-8")
    result = await docker.runner().run(agent_path=agent, scenario_json="{}", timeout_ms=10_000)
    assert (result.exit_code, result.timed_out) == (125, False)


async def test_a_container_docker_cannot_create_is_a_runner_error(docker: FakeDocker) -> None:
    runner = docker.runner()
    await runner.digest()
    docker.set(images={})
    with pytest.raises(RunnerError, match="could not run the container: Unable to find image"):
        await runner.run(agent_path=ECHO, scenario_json="{}", timeout_ms=10_000)


async def test_docker_runner_honours_timeout(docker: FakeDocker) -> None:
    result = await docker.runner().run(agent_path=SLEEP, scenario_json="{}", timeout_ms=1000)
    assert (result.timed_out, result.exit_code, result.image_digest) == (True, -1, IMAGE_ID)
    assert result.stderr == "timeout"
    [run] = docker.calls("run")
    assert docker.state["killed"] == [flag(run, "--name")]


async def test_a_cancelled_run_kills_its_container(docker: FakeDocker) -> None:
    run_sleep = partial(
        docker.runner().run, agent_path=SLEEP, scenario_json="{}", timeout_ms=30_000
    )
    async with anyio.create_task_group() as tg:
        tg.start_soon(run_sleep)
        with anyio.fail_after(10):
            while not docker.state["containers"]:
                await anyio.sleep(0.01)
        tg.cancel_scope.cancel()
    [run] = docker.calls("run")
    assert docker.state["killed"] == [flag(run, "--name")]


async def test_a_container_it_cannot_kill_is_removed(docker: FakeDocker) -> None:
    docker.set(kill="not running")
    result = await docker.runner().run(agent_path=SLEEP, scenario_json="{}", timeout_ms=1000)
    [run] = docker.calls("run")
    assert (result.timed_out, result.stderr) == (True, "timeout")
    assert docker.calls("rm") == [["rm", "--force", flag(run, "--name")]]
    assert docker.state["removed"] == [flag(run, "--name")]


@pytest.mark.usefixtures("leftovers")
@pytest.mark.parametrize(
    ("kill", "problem"),
    [
        ("fails", "failed with 1: .*cannot kill.*; docker rm failed with 1: .*cannot kill"),
        ("stalls", "took more than 0.5 s"),
    ],
)
async def test_a_cleanup_that_fails_is_reported_with_the_timeout(
    docker: FakeDocker, kill: str, problem: str
) -> None:
    docker.set(kill=kill)
    runner = docker.runner()
    runner.kill_timeout_s = 0.5
    result = await runner.run(agent_path=SLEEP, scenario_json="{}", timeout_ms=1000)
    [run] = docker.calls("run")
    assert result.timed_out
    assert result.stderr.startswith(f"timeout; docker kill {flag(run, '--name')} ")
    assert re.search(problem, result.stderr)
    assert docker.state["killed"] == docker.state["removed"] == []
