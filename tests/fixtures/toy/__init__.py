"""The toy suite: a contract, three scenarios, an agent without LLM and a recorded judge."""

from __future__ import annotations

import sys
from pathlib import Path

from agentanvil.backends.base import LLMBackend
from agentanvil.core.contracts import AgentContract
from agentanvil.evaluator import SingleJudge
from agentanvil.pipeline import PipelineConfig, SuiteResult, load_scenarios, run_scenarios
from agentanvil.runner import SubprocessRunner

ROOT = Path(__file__).resolve().parent
AGENT = ROOT / "agent.py"
JUDGE = ROOT / "judge.json"
JUDGE_MODEL = "toy-judge"
GOLDEN_MARKDOWN = ROOT / "expected" / "report.md"
GOLDEN_HTML = ROOT / "expected" / "report.html"
CONFIG = PipelineConfig(repeats=2, ks=(1, 2))


def contract() -> AgentContract:
    return AgentContract.from_yaml(ROOT / "contract.yaml")


async def run_toy(backend: LLMBackend) -> SuiteResult:
    """The toy suite with the judge on ``backend`` and the agent in a subprocess."""
    return await run_scenarios(
        contract(),
        load_scenarios(ROOT / "scenarios.yaml"),
        AGENT,
        runner=SubprocessRunner(interpreter=[sys.executable, "-u"]),
        judge=SingleJudge(backend, JUDGE_MODEL),
        config=CONFIG,
    )


def pinned(suite: SuiteResult) -> SuiteResult:
    """``suite`` with fixed values for when and where it ran, for the golden readable reports."""
    fixed = {
        "timestamp_iso": "2026-01-01T00:00:00Z",
        "agentanvil_version": "0.0.0",
        "python_version": "3.12.0",
        "platform": "linux-x86_64",
    }
    pinned = suite.model_copy(deep=True)
    for run in pinned.runs:
        run.record.metadata = run.record.metadata.model_copy(update=fixed)
    return pinned
