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
