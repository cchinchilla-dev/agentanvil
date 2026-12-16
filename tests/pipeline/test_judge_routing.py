"""Where a recorded suite sends its calls: the judge's upstream, env proxies, step order."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from agentanvil.backends.direct import DirectBackend
from agentanvil.evaluator import SingleJudge
from agentanvil.exceptions import RecordingError
from agentanvil.pipeline import ProxyBoundary, load_scenarios, run_scenarios
from agentanvil.runner import SubprocessRunner
from tests.backends.mock_backend import FakeBackend
from tests.fixtures.toy_llm import (
    AGENT,
    CONFIG,
    JUDGE_MODEL,
    ROOT,
    Upstream,
    contract,
    run_toy_llm,
)

ONE = load_scenarios(ROOT / "scenarios.yaml")[:1]
AGENT_URL = "https://api.openai.com/v1/chat/completions"


async def record_one(directory: Path, judge: SingleJudge, upstream: Upstream, **kw: str) -> None:
    async with ProxyBoundary(directory, mode="record", client=upstream.transport(), **kw) as b:
        runner = SubprocessRunner(interpreter=[sys.executable, "-u"])
        await run_scenarios(contract(), ONE, AGENT, runner=runner, judge=judge, boundary=b)


async def test_a_non_openai_judge_needs_judge_upstream_before_any_run(tmp_path: Path) -> None:
    judge = SingleJudge(FakeBackend(), "claude-haiku-5-5")
    upstream = Upstream()
    with pytest.raises(RecordingError, match=r"needs DirectBackend\('openai'\) or judge_upstream"):
        await record_one(tmp_path / "rec", judge, upstream)
    with pytest.raises(RecordingError, match="'judge.example/v1' is not an http"):
        await record_one(tmp_path / "rec", judge, upstream, judge_upstream="judge.example/v1")
    assert upstream.requests == []
    assert not (tmp_path / "rec").exists()
    await record_one(tmp_path / "rec", judge, upstream, judge_upstream="https://judge.example/v1")
    judged = "https://judge.example/v1/chat/completions"
    assert upstream.urls == [AGENT_URL, judged, judged]
    assert [r["model"] for r in upstream.requests] == ["gpt-4o-mini", *["claude-haiku-5-5"] * 2]


async def test_the_judge_goes_to_its_own_base_url_without_judge_upstream(tmp_path: Path) -> None:
    upstream = Upstream()
    judge = SingleJudge(DirectBackend("openai", "", base_url="https://llm.example/v1"), JUDGE_MODEL)
    await record_one(tmp_path / "rec", judge, upstream)
    judged = "https://llm.example/v1/chat/completions"
    assert upstream.urls == [AGENT_URL, judged, judged]


async def test_env_proxies_do_not_catch_calls_to_the_proxy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy"):
        monkeypatch.setenv(name, "http://127.0.0.1:9")
    upstream = Upstream()
    async with ProxyBoundary(tmp_path / "rec", mode="record", client=upstream.transport()) as b:
        suite = await run_toy_llm(b, env={**os.environ, "TOY_ENV_PROXIES": "1"})
    assert len(upstream.requests) == 12
    assert [r.passed for r in suite.runs] == [True, False, True, False]


async def test_llm_calls_come_before_tool_calls_in_one_sequence(tmp_path: Path) -> None:
    async with ProxyBoundary(tmp_path / "rec", mode="record", client=Upstream().transport()) as b:
        suite = await run_toy_llm(b, env={**os.environ, "TOY_TOOL": "1"})
    steps = suite.runs[0].record.trace.steps
    assert [(s.step_id, s.type, s.timestamp_ns) for s in steps] == [
        ("llm-0", "llm_call", 0),
        ("tool-0", "tool_call", 1),
    ]


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        ({}, "127.0.0.1"),
        ({"NO_PROXY": "a", "no_proxy": " a,b "}, "a,b,127.0.0.1"),
        ({"no_proxy": "*"}, "*"),
    ],
)
async def test_no_proxy_gains_127_0_0_1(
    tmp_path: Path, given: dict[str, str], expected: str
) -> None:
    async with ProxyBoundary(tmp_path / "rec", mode="record") as boundary:
        env = boundary.agent_env("s", given)
    assert env["NO_PROXY"] == env["no_proxy"] == expected


async def test_a_record_waits_for_the_upstream_no_longer_than_the_timeout(tmp_path: Path) -> None:
    async with ProxyBoundary(tmp_path / "rec", mode="record") as boundary:
        boundary.open_suite("h", CONFIG, ONE, None, timeout_ms=1500)
        assert boundary._running().client.timeout.read == 1.5
