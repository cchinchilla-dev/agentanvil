"""`agentanvil run --runner docker`: the container it runs, its image id and what it refuses."""

from __future__ import annotations

import json
import sys
from functools import partial
from pathlib import Path

import pytest
from typer.testing import CliRunner, Result

from agentanvil.cli import _runner
from agentanvil.cli.main import app
from agentanvil.runner import DockerRunner
from tests.cli.test_run import ANSI, read
from tests.runner.docker_fakes import FAKE, IMAGE_ID, FakeDocker, fake_docker

AGENT = """
import json, os, sys
given = json.load(sys.stdin)
print(json.dumps({"response": given["inputs"]["input"] + os.environ.get("GREETING_END", "?")}))
"""
TASK = {"id": "greet", "description": "Greets.", "oracle": "rule", "inputs": ["hi", "hello"]}


@pytest.fixture
def docker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeDocker:
    """A fake docker CLI behind every `DockerRunner` that `run` makes."""
    fake = fake_docker(tmp_path, monkeypatch)
    monkeypatch.setattr(
        _runner, "DockerRunner", partial(DockerRunner, docker_bin=[sys.executable, str(FAKE)])
    )
    monkeypatch.setenv("GREETING_END", "!")
    return fake


def run(tmp_path: Path, *options: str) -> Result:
    """`run` on an agent that ends its input with ``GREETING_END``, checked by ``h.*!``."""
    agent, path = tmp_path / "agent.py", tmp_path / "contract.yaml"
    agent.write_text(AGENT, encoding="utf-8")
    data = {"name": "greeter", "tasks": [{**TASK, "output_pattern": "h.*!"}]}
    path.write_text(json.dumps(data), encoding="utf-8")
    out = ("--out-dir", str(tmp_path / "out"))
    return CliRunner().invoke(app, ["run", str(agent), "-c", str(path), *out, *options])


def test_run_in_docker_records_the_image_id_of_each_run(tmp_path: Path, docker: FakeDocker) -> None:
    options = ("--runner", "docker", "--image", "agent:1", "--env", "GREETING_END")
    result = run(tmp_path, *options, "--user", "1000:1000")
    assert result.exit_code == 0, result.output
    records = [outcome.record for outcome in read(tmp_path).runs]
    assert {(r.metadata.runner, r.metadata.container_digest) for r in records} == {
        ("docker", IMAGE_ID)
    }
    flags = " ".join(docker.calls("run")[0])
    assert "--network none" in flags
    assert "--user 1000:1000" in flags
    markdown = (tmp_path / "out" / "report.md").read_text(encoding="utf-8")
    assert IMAGE_ID in markdown


def test_the_container_gets_no_variable_without_env_and_the_network_given(
    tmp_path: Path, docker: FakeDocker
) -> None:
    result = run(tmp_path, "--runner", "docker", "--image", "agent:1", "--network", "bridge")
    assert result.exit_code == 1, result.output
    assert "--network bridge" in " ".join(docker.calls("run")[0])


def test_run_builds_the_image_from_a_dockerfile(tmp_path: Path, docker: FakeDocker) -> None:
    context = tmp_path / "image"
    context.mkdir()
    (context / "Dockerfile").write_text("FROM python:3.12-slim\n", encoding="utf-8")
    built = "sha256:" + "b" * 64
    docker.set(build=built)
    options = ("--dockerfile", str(context / "Dockerfile"), "--env", "GREETING_END")
    result = run(tmp_path, "--runner", "docker", *options)
    assert result.exit_code == 0, result.output
    assert docker.calls("build")[0][-1] == str(context)
    assert read(tmp_path).runs[0].record.metadata.container_digest == built


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (("--image", "agent:1"), "--image needs --runner docker"),
        (("--env", "GREETING_END", "--user", "0:0"), "--env, --user needs --runner docker"),
        (("--runner", "docker"), "needs --image or --dockerfile, not both"),
        (("--runner", "podman"), "'podman' is not subprocess or docker"),
        (("--runner", "docker", "--image", "agent:1", "--env", "NOT_SET"), "NOT_SET is not in"),
        (
            ("--runner", "docker", "--image", "agent:1", "--record", "rec"),
            "--record needs --runner subprocess",
        ),
    ],
)
def test_run_refuses_runner_options_that_do_not_go_together(
    tmp_path: Path, docker: FakeDocker, options: tuple[str, ...], message: str
) -> None:
    result = run(tmp_path, *options)
    assert result.exit_code == 2
    assert message in " ".join(ANSI.sub("", result.output).replace("│", " ").split())
    assert not docker.calls("run")


def test_run_exits_with_2_when_docker_cannot_find_the_image(
    tmp_path: Path, docker: FakeDocker
) -> None:
    result = run(tmp_path, "--runner", "docker", "--image", "missing:1")
    assert result.exit_code == 2
    assert "Error:" in result.output
