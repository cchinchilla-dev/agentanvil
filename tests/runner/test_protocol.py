"""Runner protocol codec: pure tests over `Scenario` and `RunnerResult`, no subprocess."""

from __future__ import annotations

import hashlib
import json

import pytest

from agentanvil import __version__
from agentanvil.core.models import Scenario, ScenarioCategory
from agentanvil.runner import RunnerResult, build_input, parse_output


def _scenario(task_id: str | None = "lookup") -> Scenario:
    return Scenario(
        id="s_001",
        input="¿Dónde está mi pedido?",
        expected_behavior="answers with the order status",
        category=ScenarioCategory.HAPPY_PATH,
        task_id=task_id,
    )


def _result(stdout: object = None, **overrides: object) -> RunnerResult:
    fields: dict[str, object] = {
        "stdout": stdout if isinstance(stdout, str) else json.dumps(stdout),
        "stderr": "",
        "exit_code": 0,
        "elapsed_ms": 40,
        "timed_out": False,
    }
    fields.update(overrides)
    return RunnerResult.model_validate(fields)


def _hash(value: object) -> str:
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _nested(depth: int) -> object:
    value: object = 1
    for _ in range(depth):
        value = [value]
    return value


def test_build_input_follows_the_documented_wire_format() -> None:
    wire = json.loads(build_input(_scenario(), run_id="run_abc", seed=42, repeat=2))
    assert wire == {
        "scenario_id": "s_001",
        "inputs": {"input": "¿Dónde está mi pedido?"},
        "context": {
            "agentanvil_version": __version__,
            "run_id": "run_abc",
            "seed": 42,
            "repeat": 2,
            "task_id": "lookup",
        },
    }
    unset = json.loads(build_input(_scenario(task_id=None), run_id="r", seed=None, repeat=0))
    assert unset["context"]["seed"] is None
    assert unset["context"]["task_id"] is None


def test_build_input_is_byte_stable() -> None:
    first = build_input(_scenario(), run_id="run_abc", seed=42, repeat=0)
    assert build_input(_scenario(), run_id="run_abc", seed=42, repeat=0) == first
    assert first == json.dumps(json.loads(first), sort_keys=True)
    assert first.isascii()


def test_string_response_is_kept_verbatim() -> None:
    out = parse_output(_result({"response": "  Tu pedido llega mañana.\n", "tool_calls": None}))
    assert out.response == "  Tu pedido llega mañana.\n"
    assert out.steps == []
    assert out.error is None
    assert parse_output(_result({"response": ""})).response == ""


def test_object_response_becomes_sorted_json() -> None:
    out = parse_output(_result({"response": {"status": "en camino", "eta": 1, "nota": "mañana"}}))
    assert out.response == '{"eta": 1, "nota": "mañana", "status": "en camino"}'


def test_tool_calls_become_steps_with_hashes_and_arguments() -> None:
    arguments = {"q": "pedido 7", "idioma": "español"}
    calls = [
        {"name": "search", "arguments": arguments, "result": ["en camino"], "duration_ms": 12},
        {"name": "notify", "arguments": {}, "success": False},
    ]
    out = parse_output(_result({"response": "ok", "tool_calls": calls}))
    assert [(s.step_id, s.type, s.timestamp_ns, s.duration_ms) for s in out.steps] == [
        ("tool-0", "tool_call", 0, 12),
        ("tool-1", "tool_call", 1, None),
    ]
    search, notify = (s.tool_call for s in out.steps)
    assert search is not None and notify is not None
    assert (search.tool_name, search.arguments, search.success) == ("search", arguments, True)
    assert search.args_hash == _hash(arguments)
    assert search.result_hash == _hash(["en camino"])
    assert (notify.success, notify.result_hash) == (False, None)


def test_non_object_arguments_are_not_kept() -> None:
    calls = [{"name": "search", "arguments": "pedido 7"}, {"name": "ping"}]
    out = parse_output(_result({"response": "ok", "tool_calls": calls}))
    listed, missing = (s.tool_call for s in out.steps)
    assert listed is not None and missing is not None
    assert (listed.arguments, listed.args_hash) == (None, _hash("pedido 7"))
    assert (missing.arguments, missing.args_hash) == (None, _hash(None))


def test_missing_success_defaults_to_true() -> None:
    out = parse_output(_result({"response": "ok", "tool_calls": [{"name": "search"}]}))
    assert out.steps[0].tool_call is not None
    assert out.steps[0].tool_call.success is True


def test_null_in_a_tool_call_reads_as_absent_except_in_its_result() -> None:
    fields = ("arguments", "duration_ms", "success")
    calls = [{"name": "ping"}, {"name": "ping", **dict.fromkeys(fields)}]
    out = parse_output(_result({"response": "ok", "tool_calls": calls}))
    absent, null = out.steps
    assert (null.tool_call, null.duration_ms) == (absent.tool_call, absent.duration_ms)

    out = parse_output(
        _result({"response": "ok", "tool_calls": [{"name": "ping", "result": None}]})
    )
    assert out.steps[0].tool_call is not None
    assert out.steps[0].tool_call.result_hash == _hash(None)


@pytest.mark.parametrize(
    ("metadata", "expected"),
    [
        ({"duration_ms": 850}, 850),
        ({"duration_ms": 0}, 0),
        ({"duration_ms": -1}, None),
        ({"duration_ms": 12.5}, None),
        ({"duration_ms": "850"}, None),
        ({"duration_ms": True}, None),
        ({"duration_ms": 2**63 - 1}, 2**63 - 1),
        ({"duration_ms": 2**63}, None),
        ({}, None),
        (None, None),
    ],
)
def test_metadata_duration_is_read_only_when_it_is_a_non_negative_int(
    metadata: dict[str, object] | None, expected: int | None
) -> None:
    out = parse_output(_result({"response": "ok", "metadata": metadata}))
    assert out.duration_ms == expected
    assert out.metadata == (metadata or {})


def test_tool_call_duration_is_read_only_when_it_is_a_non_negative_int() -> None:
    calls = [{"name": "a", "duration_ms": -3}, {"name": "b", "duration_ms": 1.5}]
    out = parse_output(_result({"response": "ok", "tool_calls": calls}))
    assert [s.duration_ms for s in out.steps] == [None, None]


def test_timeout_becomes_an_error_step() -> None:
    out = parse_output(_result("", stderr="timeout", exit_code=-1, timed_out=True))
    assert out.response is None
    assert [(s.step_id, s.type) for s in out.steps] == [("error", "error")]
    assert out.error is not None
    assert (out.error.kind, out.error.traceback) == ("timeout", "timeout")


def test_nonzero_exit_keeps_the_stderr_tail() -> None:
    stderr = "x" * 5000 + "Traceback: boom"
    out = parse_output(_result({"response": "ignored"}, stderr=stderr, exit_code=3))
    assert out.response is None
    assert out.error is not None
    assert (out.error.kind, out.error.message) == ("exit", "the agent exited with code 3")
    assert out.error.traceback == stderr[-4000:]
    silent = parse_output(_result("", exit_code=1)).error
    assert silent is not None
    assert silent.traceback is None


def test_out_of_range_exit_code_is_reported_without_its_value() -> None:
    out = parse_output(_result("", exit_code=-(10**4300)))
    assert out.error is not None
    assert out.error.message == "the agent exited with an out-of-range code"


@pytest.mark.parametrize(
    ("overrides", "kind"),
    [
        ({"timed_out": True, "exit_code": -1}, "timeout"),
        ({"exit_code": 2}, "exit"),
        ({}, "protocol"),
    ],
)
def test_stderr_with_a_lone_surrogate_is_escaped(overrides: dict[str, object], kind: str) -> None:
    out = parse_output(_result("nope", stderr="boom \ud800 end", **overrides))
    assert out.error is not None
    assert (out.error.kind, out.error.traceback) == (kind, "boom \\ud800 end")
    assert json.loads(out.model_dump_json())["steps"][0]["error"]["kind"] == kind


_NOT_AN_OBJECT = "stdout is not a single JSON object"


@pytest.mark.parametrize(
    "stdout",
    ["", "not json", 'debug line\n{"response": "ok"}', '["ok"]', '"ok"', "NaN"],
)
def test_stdout_that_is_not_a_json_object_is_a_protocol_error(stdout: str) -> None:
    out = parse_output(_result(stdout, stderr="warn"))
    assert out.response is None
    assert out.error is not None
    assert (out.error.kind, out.error.message, out.error.traceback) == (
        "protocol",
        _NOT_AN_OBJECT,
        "warn",
    )


@pytest.mark.parametrize("payload", [{}, {"response": None}, {"response": ["a"]}, {"response": 3}])
def test_missing_or_mistyped_response_is_a_protocol_error(payload: dict[str, object]) -> None:
    out = parse_output(_result(payload))
    assert out.response is None
    assert out.error is not None
    assert (out.error.kind, out.error.message) == (
        "protocol",
        "response is missing or not a string or object",
    )


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ({"response": "ok", "tool_calls": {"name": "x"}}, "tool_calls is not a list"),
        ({"response": "ok", "metadata": []}, "metadata is not an object"),
    ],
)
def test_mistyped_tool_calls_or_metadata_is_a_protocol_error(
    payload: dict[str, object], message: str
) -> None:
    out = parse_output(_result(payload))
    assert out.response is None
    assert out.error is not None
    assert (out.error.kind, out.error.message) == ("protocol", message)


@pytest.mark.parametrize(
    ("stdout", "message"),
    [
        ('{"response": {"score": NaN}}', _NOT_AN_OBJECT),
        ('{"response": "ok", "metadata": {"x": -Infinity}}', _NOT_AN_OBJECT),
        ('{"response": "ok", "metadata": {"x": 1e400}}', _NOT_AN_OBJECT),
        ('{"response": "ok", "metadata": {"x": ' + "9" * 5000 + "}}", _NOT_AN_OBJECT),
        (
            json.dumps({"response": "ok", "metadata": {"x": _nested(64)}}),
            "stdout nests deeper than 64 levels",
        ),
        ('{"response": "a\\ud800b"}', "stdout holds a lone surrogate, which is not valid Unicode"),
        (
            '{"response": "ok", "tool_calls": [{"name": "t", "arguments": {"q": "\\udfff"}}]}',
            "stdout holds a lone surrogate, which is not valid Unicode",
        ),
    ],
)
def test_stdout_that_cannot_be_stored_as_json_is_a_protocol_error(
    stdout: str, message: str
) -> None:
    out = parse_output(_result(stdout))
    assert out.response is None
    assert out.error is not None
    assert (out.error.kind, out.error.message) == ("protocol", message)


def test_nesting_past_the_decoder_limit_is_a_protocol_error() -> None:
    stdout = '{"response": "ok", "metadata": {"x": ' + "[" * 100_000 + "]" * 100_000 + "}}"
    out = parse_output(_result(stdout))
    assert out.error is not None
    assert out.error.kind == "protocol"
    assert out.error.message in {_NOT_AN_OBJECT, "stdout nests deeper than 64 levels"}


def test_accepted_output_always_serialises() -> None:
    deepest = {
        "response": {"a": _nested(62)},
        "tool_calls": [{"name": "t", "arguments": {"a": _nested(60)}}],
    }
    paired = '{"response": "emoji \\ud83d\\ude00", "metadata": {"n": 12345678901234567890}}'
    for stdout in (json.dumps(deepest), paired):
        out = parse_output(_result(stdout))
        assert out.error is None
        assert json.loads(out.model_dump_json())["response"] == out.response
    assert parse_output(_result(paired)).response == "emoji 😀"


def test_malformed_tool_call_is_an_error_step_with_its_own_id() -> None:
    calls = [
        {"name": "search"},
        "search",
        {"arguments": {}},
        {"name": ""},
        {"name": "notify", "success": "yes"},
        {"name": "ping"},
    ]
    out = parse_output(_result({"response": "ok", "tool_calls": calls}))
    assert out.response == "ok"
    assert [(s.step_id, s.type) for s in out.steps] == [
        ("tool-0", "tool_call"),
        ("tool-1", "error"),
        ("tool-2", "error"),
        ("tool-3", "error"),
        ("tool-4", "error"),
        ("tool-5", "tool_call"),
    ]
    errors = [s.error for s in out.steps if s.error is not None]
    assert [(e.kind, e.message) for e in errors] == [
        ("protocol", "tool call 1: not an object"),
        ("protocol", "tool call 2: name is missing or not a non-empty string"),
        ("protocol", "tool call 3: name is missing or not a non-empty string"),
        ("protocol", "tool call 4: success is not a boolean"),
    ]
    assert out.error == errors[0]
