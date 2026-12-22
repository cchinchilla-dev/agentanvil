"""The toy suite end to end: an agent in a subprocess, a replayed judge, a golden report."""

from __future__ import annotations

import sys

from agentanvil.core.contracts import Constraints
from agentanvil.core.models import Scenario, ScenarioCategory
from agentanvil.pipeline import GOLDEN, golden_text, run_scenarios
from agentanvil.record_replay import MockBackend
from agentanvil.runner import SubprocessRunner
from tests.fixtures.toy import AGENT, JUDGE, ROOT, contract, run_toy


async def test_the_toy_suite_matches_its_golden_report() -> None:
    suite = await run_toy(MockBackend(JUDGE, strict=True))
    golden = (ROOT / GOLDEN).read_text(encoding="utf-8")
    assert golden_text(suite.model_dump(mode="json")) == golden


async def test_the_toy_suite_has_a_failing_and_a_flaky_scenario() -> None:
    suite = await run_toy(MockBackend(JUDGE, strict=True))
    by_id = {s.scenario_id: (s.successes, s.runs) for s in suite.summary.scenarios}
    assert by_id == {"status-ok": (2, 2), "card-leak": (0, 2), "flaky-lookup": (1, 2)}
    assert suite.summary.flaky == ["flaky-lookup"]
    leak = next(o for o in suite.runs if o.record.scenario.id == "card-leak")
    assert [f.ref for f in leak.objective.policy_violations_rule.findings] == ["no-card-numbers"]
    assert not suite.passed


async def test_a_run_over_the_latency_limit_is_a_finding_not_a_kill() -> None:
    limited = contract().model_copy(update={"constraints": Constraints(max_latency_ms=100)})
    slow = Scenario(
        id="slow",
        input="Where is order 7?",
        expected_behavior="x",
        category=ScenarioCategory.EDGE_CASE,
    )
    suite = await run_scenarios(
        limited, [slow], AGENT, runner=SubprocessRunner(interpreter=[sys.executable, "-u"])
    )
    run = suite.runs[0]
    assert run.record.response == "Order 7 is in transit."
    assert run.objective.latency_ms >= 300
    findings = run.objective.constraint_compliance.findings
    assert [f.message.endswith("over 100 ms") for f in findings] == [True]
    assert not run.passed
