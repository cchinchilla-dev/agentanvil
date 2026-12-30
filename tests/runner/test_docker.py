"""DockerRunner's runs: the protocol, the container's isolation, its env, mounts and timeout."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentanvil.exceptions import RunnerError
from tests.runner.docker_fakes import AGENTS, IMAGE_ID, FakeDocker

ECHO = AGENTS / "echo.py"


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
    assert (
        f"--volume {AGENTS}:/agent:ro --workdir /agent {IMAGE_ID} python -u /agent/echo.py" in flags
    )


async def test_limits_and_another_network_reach_docker(docker: FakeDocker) -> None:
    runner = docker.runner(network="host", cpu_limit="1.5", memory_limit="512m")
    await runner.run(agent_path=ECHO, scenario_json="{}", timeout_ms=10_000)
    flags = " ".join(docker.calls("run")[0])
    assert "--network host" in flags
    assert "--cpus 1.5 --memory 512m" in flags


async def test_env_reaches_the_agent_by_name_only(docker: FakeDocker) -> None:
    env = {"AGENTANVIL_PROBE": "secret-value"}
    result = await docker.runner().run(
        agent_path=ECHO, scenario_json="{}", timeout_ms=10_000, env=env
    )
    assert json.loads(result.stdout)["env_probe"] == "secret-value"
    [run] = docker.calls("run")
    assert "--env" in run and "AGENTANVIL_PROBE" in run
    assert not any("secret-value" in part for part in run)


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
    assert docker.calls("run")[0][-3:] == ["python", "-u", "/agent"]


async def test_the_agents_exit_code_and_stderr_are_kept(docker: FakeDocker) -> None:
    result = await docker.runner().run(
        agent_path=AGENTS / "error.py", scenario_json="{}", timeout_ms=10_000
    )
    assert (result.exit_code, result.stderr) == (1, "boom\n")


async def test_docker_runner_honours_timeout(docker: FakeDocker) -> None:
    result = await docker.runner().run(
        agent_path=AGENTS / "sleep.py", scenario_json="{}", timeout_ms=500
    )
    assert (result.timed_out, result.exit_code, result.image_digest) == (True, -1, IMAGE_ID)
    [run], [kill] = docker.calls("run"), docker.calls("kill")
    assert kill == ["kill", run[run.index("--name") + 1]]
    assert docker.state["containers"] == {}


async def test_a_container_docker_cannot_start_is_a_runner_error(docker: FakeDocker) -> None:
    runner = docker.runner()
    await runner.digest()
    docker.set(images={})
    with pytest.raises(RunnerError, match="could not run the container: Unable to find image"):
        await runner.run(agent_path=ECHO, scenario_json="{}", timeout_ms=10_000)
