# Runner protocol — stdin/stdout JSON wire format

This document specifies how AgentAnvil communicates with the agent under test
through any concrete `Runner` implementation (`SubprocessRunner` and
`DockerRunner`; a `K8sRunner` is planned). Adopting this protocol is the
contract every agent must honour to be testable by AgentAnvil.

The protocol is deliberately **simple** — JSON in, JSON out, plain text on
stderr — so it can be implemented in any language without an SDK.

## Wire format

### Input — sent on `stdin`

A single JSON object, terminated by EOF:

```json
{
  "context": {
    "agentanvil_version": "0.1.1",
    "repeat": 0,
    "run_id": "run_5dfef1cb7b28eaa7",
    "seed": 42,
    "task_id": "lookup"
  },
  "inputs": {
    "input": "Where is my order?"
  },
  "scenario_id": "s_001"
}
```

Keys are sorted, so the same scenario, run and seed give the same bytes.
`agentanvil.runner.build_input` writes this object.

| Field | Type | Required | Notes |
|---|---|---|---|
| `scenario_id` | string | yes | Scenario identifier from the contract. |
| `inputs` | object | yes | Scenario payload. |
| `inputs.input` | string | yes | The scenario's input text. |
| `context.run_id` | string | yes | `run_` and 16 hex characters, the same for the same contract, scenario, seed and repeat. |
| `context.seed` | integer \| null | yes | Use to seed any RNG inside the agent. |
| `context.repeat` | integer | yes | Which repetition of the scenario this run is, from 0. |
| `context.task_id` | string \| null | yes | The contract task the scenario exercises, if any. |
| `context.agentanvil_version` | string | yes | For compatibility checks. |

Read `context` for bookkeeping only: an agent that copies `run_id` or
`agentanvil_version` into a prompt changes its LLM requests from one release to
the next, and a recorded run no longer replays.

### Output — written to `stdout`

A single JSON object, written before exit:

```json
{
  "response": "Plain text or structured response from the agent.",
  "tool_calls": [
    {"name": "search", "arguments": {"q": "..."}, "result": "...", "duration_ms": 40, "success": true}
  ],
  "metadata": {
    "duration_ms": 123,
    "...": "..."
  }
}
```

| Field | Type | Required | Notes |
|---|---|---|---|
| `response` | string \| object | yes | Final answer. An object is kept as JSON text with sorted keys. |
| `tool_calls` | array | no | Tool invocations, in the order they happened. |
| `tool_calls[].name` | string | yes | Tool name. |
| `tool_calls[].arguments` | object | no | Kept and checked against the tool's schema when it is an object. |
| `tool_calls[].result` | any | no | Hashed, not stored. |
| `tool_calls[].duration_ms` | integer (64-bit) | no | How long the call took. |
| `tool_calls[].success` | boolean | no | `false` if the call failed; `true` when absent. |
| `metadata` | object | no | Free-form telemetry. |
| `metadata.duration_ms` | integer (64-bit) | no | The run's latency, as the agent measured it. Without it, the latency is the runner's wall-clock time for the whole process, start-up included. |

`stdout` carries this object and nothing else: print diagnostics to `stderr`.
A duration that is not a non-negative 64-bit integer is ignored, and `null` in
an optional field reads as if it were absent, except in `tool_calls[].result`,
where it is what the tool returned.

### How AgentAnvil reads the result

`agentanvil.runner.parse_output` decodes a run into its response, one trace
step per tool call (`step_id` `tool-0`, `tool-1`, …) and its duration. It never
raises on a bad run; it records an error step instead:

| What happened | Error step |
|---|---|
| Timeout | `step_id="error"`, kind `timeout`, no response |
| Non-zero exit | `step_id="error"`, kind `exit`, no response; `stdout` is not read |
| `stdout` is not one strict JSON object (`NaN`, `Infinity` and out-of-range numbers are not JSON), nests deeper than 64 levels or holds a lone surrogate; `response` is missing or neither a string nor an object; `tool_calls` is neither an array nor `null`; or `metadata` is neither an object nor `null` | `step_id="error"`, kind `protocol`, no response |
| A tool call that is not an object, has no non-empty string `name` or has a non-boolean `success` | kind `protocol`, with that call's `step_id`; the rest of the output is kept |

Each run-level error step keeps the last 4000 characters of the `stderr` the
runner captured as its `traceback`, with any lone surrogate escaped. `AgentOutput.error` returns the first error
step of the run, whichever kind it is.

### Diagnostics — written to `stderr`

Anything not matching the JSON output schema. Logs, debug prints, exception
tracebacks. AgentAnvil captures stderr for failure analysis but does not parse
it.

## Exit codes

| Code | Meaning |
|---|---|
| `0` | Success. `stdout` contains a valid response object. |
| `> 0` | Agent failed. AgentAnvil records the result as a failure. |
| `-1` | Timeout. AgentAnvil killed the process tree. |

## Timeouts

The runner enforces `timeout_ms`. The pipeline (`run_scenarios`) sets it to twice
`contract.constraints.max_latency_ms`, and never less than 60 s, so a slow run
still finishes and its latency shows up as a constraint finding instead of a
kill; `PipelineConfig.timeout_ms`, or `agentanvil run --timeout` in seconds,
overrides it.
On timeout the process tree is terminated (best effort) and the result is
flagged `timed_out=True` with `exit_code=-1`.

## Environment

The caller controls the agent's environment: `env` replaces it whole, and
without `env` a `SubprocessRunner` agent inherits AgentAnvil's own, API keys
included. Agents should read configuration from environment variables
rather than from arguments — `SubprocessRunner` does not pass CLI arguments
beyond the agent path itself.

A `DockerRunner` agent never inherits AgentAnvil's environment: it sees the
image's plus `env` (and the proxy's variables in the pipeline), and its folder
is mounted read-only at `/agent`; see [runner-docker.md](runner-docker.md).

When the pipeline records or replays the agent's LLM calls
([transport proxy](transport-proxy.md#driven-by-the-pipeline)), the agent also
gets `OPENAI_BASE_URL` and `OPENAI_API_BASE`, the base URL of its proxy
session, and 127.0.0.1 is added to `NO_PROXY` and `no_proxy`. An agent whose
LLM client reads either base URL needs no other change.

## Future extensions

- **Multi-agent inter-agent messaging** (0.3.0): the `inputs.peers` array will
  list available peer agents with their A2A endpoints.
- **Streaming responses** (0.3.0): NDJSON on stdout, one JSON object per line.
- **Stateful runs** (0.3.0): `context.session_id` persists across multiple
  scenario invocations.

These extensions are additive — agents that conform to the 0.1.x protocol
remain compatible.
