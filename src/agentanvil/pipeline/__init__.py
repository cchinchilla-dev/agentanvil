"""Evaluation pipeline — runs a scenario set against an agent and gives a verdict per run.

`run_scenarios` takes each scenario and repeat through a `Runner`, the
objective checks and the optional LLM judge to a `RunOutcome`, and summarises
the suite with pass rate, pass^k and flaky scenarios in a `SuiteResult`.
`load_scenarios` and `default_scenarios` provide the scenarios;
`normalise_report` and `golden_text` compare a report with its golden.
`ProxyBoundary` puts the agent's and the judge's LLM calls behind the
transport proxy, to record a suite or replay it offline.
"""

from agentanvil.pipeline.compare import (
    GOLDEN,
    VOLATILE_SUFFIXES,
    golden_text,
    normalise_report,
)
from agentanvil.pipeline.config import (
    PipelineConfig,
    contract_hash,
    default_timeout_ms,
    run_id,
)
from agentanvil.pipeline.llm_boundary import ProxyBoundary
from agentanvil.pipeline.recording import (
    CrossingCost,
    RecordingManifest,
    RunRecording,
    session_id,
)
from agentanvil.pipeline.results import RunOutcome, SuiteResult
from agentanvil.pipeline.run import run_scenarios
from agentanvil.pipeline.scenarios import check_scenarios, default_scenarios, load_scenarios
from agentanvil.pipeline.verdict import verdict

__all__ = [
    "GOLDEN",
    "VOLATILE_SUFFIXES",
    "CrossingCost",
    "PipelineConfig",
    "ProxyBoundary",
    "RecordingManifest",
    "RunRecording",
    "RunOutcome",
    "SuiteResult",
    "check_scenarios",
    "contract_hash",
    "default_scenarios",
    "default_timeout_ms",
    "golden_text",
    "load_scenarios",
    "normalise_report",
    "run_id",
    "run_scenarios",
    "session_id",
    "verdict",
]
