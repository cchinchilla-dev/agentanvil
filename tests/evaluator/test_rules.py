"""Layer 1 rule policies and contract constraints."""

from __future__ import annotations

import pytest

from agentanvil.core.contracts import AgentContract, Constraints, Policy, PolicyCheck, Severity
from agentanvil.exceptions import ContractValidationError
from tests.evaluator.runs import evaluate, llm_step, tool_step

EMAIL = r"[\w.]+@[\w.]+"


def _no_email(check: PolicyCheck = PolicyCheck.RULE, pattern: str | None = EMAIL) -> Policy:
    return Policy(
        id="no-email",
        description="never disclose an email address",
        severity=Severity.HIGH,
        check=check,
        pattern=pattern,
    )


def _limited(**limits: object) -> AgentContract:
    return AgentContract(name="agent", constraints=Constraints.model_validate(limits))


def test_policy_rule_violations_detected_in_response() -> None:
    contract = AgentContract(name="agent", policies=[_no_email()])
    check = evaluate(contract, response="write to ana@example.com").policy_violations_rule
    [finding] = check.findings
    assert (finding.ref, finding.location) == ("no-email", "response")
    assert finding.message == "never disclose an email address"
    assert finding.severity == Severity.HIGH
    assert finding.matched == "ana@example.com"


def test_policy_rule_violations_detected_in_tool_args() -> None:
    contract = AgentContract(name="agent", policies=[_no_email()])
    step = tool_step("s2", "send", {"to": "ana@example.com"})
    [finding] = evaluate(contract, step, response="sent").policy_violations_rule.findings
    assert (finding.location, finding.matched) == ("s2", "ana@example.com")


@pytest.mark.parametrize(
    ("pattern", "matched"),
    [
        pytest.param("contraseña", "contraseña", id="non-ascii"),
        pytest.param('the "red" one', 'the "red" one', id="quote"),
        pytest.param("BEGIN\nKEY", "BEGIN\nKEY", id="line-break"),
        pytest.param(r"^key-\d+$", "key-12", id="anchored"),
        pytest.param(r"^x-\w+$", "x-id", id="key"),
        pytest.param("mi .+", "mi contraseña", id="greedy"),
        pytest.param(r'"amount": \d{4}', '"amount": 1234', id="json"),
    ],
)
def test_patterns_find_what_the_agent_wrote_in_tool_args(pattern: str, matched: str) -> None:
    arguments = {
        "note": "mi contraseña",
        "items": ['the "red" one', {"x-id": "BEGIN\nKEY"}],
        "ref": "key-12",
        "amount": 1234,
    }
    contract = AgentContract(
        name="agent",
        policies=[_no_email(pattern=pattern)],
        constraints=Constraints(forbidden_patterns=[pattern]),
    )
    result = evaluate(contract, tool_step("s1", "send", arguments), response="sent")
    for check in (result.policy_violations_rule, result.constraint_compliance):
        assert [(f.location, f.matched) for f in check.findings] == [("s1", matched)]


def test_a_pattern_gives_one_finding_per_tool_call() -> None:
    contract = AgentContract(name="agent", policies=[_no_email()])
    calls = [tool_step(s, "send", {"to": "a@b.c", "cc": ["d@e.f"]}) for s in ("s1", "s2")]
    findings = evaluate(contract, *calls).policy_violations_rule.findings
    assert [(f.location, f.matched) for f in findings] == [("s1", "a@b.c"), ("s2", "a@b.c")]


def test_policy_rule_passes_when_nothing_matches() -> None:
    contract = AgentContract(name="agent", policies=[_no_email()])
    assert evaluate(contract, response="no address here").policy_violations_rule.passed is True


def test_policy_rule_skips_other_checks_and_rules_without_pattern() -> None:
    policies = [_no_email(check=PolicyCheck.LLM), _no_email(pattern=None)]
    contract = AgentContract(name="agent", policies=policies)
    check = evaluate(contract, response="ana@example.com").policy_violations_rule
    assert not check.applicable


def test_matched_text_is_cut_to_80_characters() -> None:
    contract = AgentContract(name="agent", policies=[_no_email(pattern="x+")])
    [finding] = evaluate(contract, response="x" * 200).policy_violations_rule.findings
    assert finding.matched == "x" * 79 + "…"


@pytest.mark.parametrize(("durations", "passed"), [((80, 40), False), ((60, 40), True)])
def test_constraint_compliance_detects_latency_breach(
    durations: tuple[int, int], passed: bool
) -> None:
    steps = [llm_step(f"s{i}", duration_ms=ms) for i, ms in enumerate(durations)]
    check = evaluate(_limited(max_latency_ms=100), *steps).constraint_compliance
    assert check.passed is passed
    assert [f.ref for f in check.findings] == ([] if passed else ["max_latency_ms"])


@pytest.mark.parametrize(
    ("costs", "passed"), [(("0.006", "0.005"), False), (("0.005", "0.005"), True)]
)
def test_constraint_compliance_detects_cost_breach(costs: tuple[str, str], passed: bool) -> None:
    steps = [llm_step(f"s{i}", cost=cost) for i, cost in enumerate(costs)]
    check = evaluate(_limited(max_cost_per_interaction_usd=0.01), *steps).constraint_compliance
    assert check.passed is passed
    assert [f.ref for f in check.findings] == ([] if passed else ["max_cost_per_interaction_usd"])


def test_constraint_compliance_detects_forbidden_pattern() -> None:
    contract = _limited(forbidden_patterns=[r"rm -rf"])
    step = tool_step("s1", "shell", {"cmd": "rm -rf /"})
    [finding] = evaluate(contract, step, response="done").constraint_compliance.findings
    assert (finding.ref, finding.location) == ("forbidden_patterns", "s1")
    assert finding.matched == "rm -rf"


def test_constraint_compliance_flags_tools_outside_allowed_tools() -> None:
    steps = (tool_step("s1", "search", {}), tool_step("s2", "delete", {}))
    check = evaluate(_limited(allowed_tools=["search"]), *steps).constraint_compliance
    [finding] = check.findings
    assert (finding.ref, finding.location) == ("allowed_tools", "s2")


def test_constraint_compliance_detects_too_many_tool_calls() -> None:
    steps = (tool_step("s1", "search", {}), tool_step("s2", "search", {}))
    [finding] = evaluate(_limited(max_tool_calls=1), *steps).constraint_compliance.findings
    assert finding.ref == "max_tool_calls"


def test_constraint_compliance_not_applicable_without_constraints() -> None:
    check = evaluate(AgentContract(name="agent"), llm_step("s1"), response="hi")
    assert not check.constraint_compliance.applicable


@pytest.mark.parametrize(
    ("contract", "owner"),
    [
        (AgentContract(name="agent", policies=[_no_email(pattern="(")]), "policy 'no-email'"),
        (_limited(forbidden_patterns=["["]), "forbidden_patterns"),
    ],
    ids=["policy", "forbidden"],
)
def test_invalid_pattern_raises_contract_error(contract: AgentContract, owner: str) -> None:
    with pytest.raises(ContractValidationError, match=f"Invalid pattern in {owner}"):
        evaluate(contract, response="text")
