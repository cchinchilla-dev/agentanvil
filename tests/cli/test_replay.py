"""`agentanvil replay`, on a suite recorded with `agentanvil run --record`."""

from __future__ import annotations

import shutil
from functools import partial
from pathlib import Path

import pytest
from typer.testing import CliRunner, Result

from agentanvil.cli.main import app
from agentanvil.pipeline import ProxyBoundary, SuiteResult, golden_text
from tests.fixtures import toy_llm

CONTRACT = toy_llm.ROOT / "contract.yaml"


def invoke(*args: str | Path) -> Result:
    return CliRunner().invoke(app, [str(arg) for arg in args])


def replay(tmp_path: Path, recording: Path = toy_llm.RECORDING) -> Result:
    out = tmp_path / "replayed"
    return invoke("replay", recording, toy_llm.AGENT, "-c", CONTRACT, "--out-dir", out)


def normalised(out_dir: Path) -> str:
    text = (out_dir / "report.json").read_text(encoding="utf-8")
    return golden_text(SuiteResult.model_validate_json(text).model_dump(mode="json"))


@pytest.fixture(autouse=True)
def _no_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)


def test_a_recorded_run_replays_to_the_same_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    upstream = toy_llm.Upstream()
    monkeypatch.setenv("OPENAI_API_KEY", "PRIVATE-MARKER")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://agent.test/v1")
    monkeypatch.setattr(
        "agentanvil.pipeline.ProxyBoundary", partial(ProxyBoundary, client=upstream.transport())
    )
    recording, out = tmp_path / "recording", tmp_path / "recorded"
    args = ["run", toy_llm.AGENT, "-c", CONTRACT, "--judge", f"openai:{toy_llm.JUDGE_MODEL}"]
    args += ["--scenarios", toy_llm.ROOT / "scenarios.yaml", "--repeats", "2"]
    recorded = invoke(*args, "--record", recording, "--out-dir", out)
    assert recorded.exit_code == 1, recorded.output
    assert "without the agent's LLM calls" not in recorded.stdout
    assert "Warning: agent.test is reached over plain http" in recorded.stderr
    hosts = {url.split("/v1")[0] for url in upstream.urls}
    assert hosts == {"http://agent.test", "https://api.openai.com"}

    monkeypatch.undo()
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    replayed = replay(tmp_path, recording)
    assert replayed.exit_code == 1, replayed.output
    assert normalised(tmp_path / "replayed") == normalised(out)
    assert not [p for p in recording.rglob("*") if p.is_file() and b"PRIVATE" in p.read_bytes()]

    judge = args.index("--judge")
    args[judge : judge + 2] = ["--no-judge"]
    again = invoke(*args, "--record", recording, "--out-dir", out)
    assert again.exit_code == 2
    assert "is not empty" in again.stderr


def test_a_replay_gives_the_golden_report(tmp_path: Path) -> None:
    result = replay(tmp_path)
    assert result.exit_code == 1, result.output
    golden = (toy_llm.ROOT / "expected" / "report.json").read_text(encoding="utf-8")
    assert normalised(tmp_path / "replayed") == golden


def test_a_replay_that_diverges_exits_with_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TOY_CALLS", "2")
    result = replay(tmp_path)
    assert result.exit_code == 2
    assert result.stderr.startswith("Error: ")
    assert not (tmp_path / "replayed" / "report.json").exists()


def test_a_replay_refuses_another_contract_and_a_missing_manifest(tmp_path: Path) -> None:
    other = tmp_path / "other.yaml"
    other.write_text(CONTRACT.read_text(encoding="utf-8").replace("politely", "at once"))
    result = invoke("replay", toy_llm.RECORDING, toy_llm.AGENT, "-c", other, "--out-dir", tmp_path)
    assert result.exit_code == 2
    assert "another contract_hash" in result.stderr

    broken = tmp_path / "broken.yaml"
    tool = "{name: a, description: d, parameters: {}}"
    broken.write_text(f"{CONTRACT.read_text(encoding='utf-8')}\ntools: [{tool}, {tool}]\n")
    result = invoke("replay", toy_llm.RECORDING, toy_llm.AGENT, "-c", broken, "--out-dir", tmp_path)
    assert result.exit_code == 2
    assert "[fatal] duplicate_id: 2 tools share the id 'a'" in result.stderr

    copy = tmp_path / "copy"
    shutil.copytree(toy_llm.RECORDING, copy)
    (copy / "manifest.json").unlink()
    result = replay(tmp_path, copy)
    assert result.exit_code == 2
    assert "cannot read the recording manifest" in result.stderr
