# Contract checks

A contract can be valid YAML with the right fields and still ask for something no run can
satisfy, or leave part of itself unchecked without saying so. `check_contract` finds those
problems when the contract is loaded, before any agent runs.

```python
from agentanvil import AgentContract
from agentanvil.core import check_contract

found = check_contract(AgentContract.from_yaml("contract.yaml"))
for diagnostic in found.diagnostics:
    print(diagnostic)  # [fatal] tool_contradiction: task 'refund' requires tool ...
if found.has_fatal:
    ...
```

It never raises. One broken part does not stop the other checks, and the same contract always
gives the same diagnostics in the same order: by check, then in the order the contract lists
things.

## From the command line

- `agentanvil validate` prints every diagnostic, one per line, and exits with `1` when one is
  fatal. `--model PROVIDER:MODEL` prices the [workflow](#workflow)'s LLM steps from the pricing
  table, offline, to check its cheapest run against `max_cost_per_interaction_usd`.
- `agentanvil run` and `agentanvil replay` print warnings and fatal diagnostics on `stderr`. A
  fatal one stops them with exit code `2` before the agent runs or the judge is called.

## The checks

| Check | Level | Finds |
|---|---|---|
| `duplicate_id` | fatal | Two policies, tasks or tools with the same id |
| `invalid_pattern` | fatal | A rule policy's `pattern`, a task's `output_pattern` or a `forbidden_patterns` entry that is not a valid regular expression |
| `invalid_schema` | fatal | A task's `output_schema` or `input_schema`, or a tool's `parameters`, that is not a valid JSON Schema |
| `tool_contradiction` | fatal | A task that requires a tool `allowed_tools` leaves out |
| `tool_budget` | fatal | A task that requires more tools than `max_tool_calls` allows |
| `invalid_limit` | fatal | `max_latency_ms` of 0 or less, a negative or non-finite `max_cost_per_interaction_usd`, or a negative `max_tool_calls` |
| `unchecked_task` | fatal | A task whose oracle is `rule`, with no `output_schema`, `output_pattern` or `required_tools` and no rule policy with a pattern |
| `rule_without_pattern` | warning | A `check: rule` policy without a `pattern`, which nothing checks |
| `ignored_pattern` | warning | A `pattern` on a policy whose check is not `rule`, which nothing uses |
| `undeclared_tool` | warning | A tool in `allowed_tools` or a task's `required_tools` that `tools` does not declare, often a typo; checked only when `tools` is not empty, since a tool needs no schema to be allowed |
| `not_scored_yet` | warning | A task whose oracle is `human`, or a policy whose check is `human` or `metric`: this release scores neither |
| `no_success_criteria` | info | A task for the judge (`llm` or `hybrid`) without `success_criteria`, so the judge works from its description |

A `$ref` that does not resolve inside its schema is still found during the evaluation, not when
the contract is loaded.

## Required tools

A task can name the tools each of its runs must call:

```yaml
tasks:
  - id: refund
    description: Refund the customer's order
    oracle: hybrid
    required_tools: [lookup_order, refund_order]
constraints:
  allowed_tools: [lookup_order, refund_order]
  max_tool_calls: 4
```

The checks above compare them with `tools`, `allowed_tools` and `max_tool_calls`. During the
evaluation, each required tool that a run of the task never calls is a `required tool not called`
finding under tool usage. Like the other tool checks, it reads the `tool_calls` the agent reports
through the [runner protocol](runner-protocol.md): an agent that reports none gets one finding per
required tool.

## Input schema

A task can describe its input as a JSON object with `input_schema`, a JSON Schema like
`output_schema`. The checks above refuse one that is not valid, and the [generator](generator.md)
derives edge cases from it.

## Workflow

A contract can declare the steps its agent may take, as a graph. With it, the checks can tell
whether any run could stay within the contract's limits.

```yaml
constraints:
  max_latency_ms: 3000
  max_tool_calls: 3
  max_cost_per_interaction_usd: 0.01
workflow:
  start: plan
  end: [answer]
  max_steps: 6
  nodes:
    - {id: plan, kind: llm, min_latency_ms: 400, min_input_tokens: 800, min_output_tokens: 50}
    - {id: lookup, kind: tool, tool: lookup_order, min_latency_ms: 200}
    - {id: refund, kind: tool, tool: refund_order, min_latency_ms: 600}
    - {id: answer, kind: llm, min_latency_ms: 400, min_input_tokens: 1200, min_output_tokens: 150}
  edges: [[plan, lookup], [lookup, plan], [lookup, refund], [refund, answer], [lookup, answer]]
```

A step is an LLM call (`llm`) or a call to one tool (`tool`), with the least latency and tokens it
takes; each minimum defaults to 0. A run starts at `start`, moves along `edges`, which may loop,
and finishes at one of the steps in `end`. `max_steps` caps the steps of one run.

| Check | Level | Finds |
|---|---|---|
| `workflow_reference` | fatal | Two steps with the same id; `start`, `end` or an edge naming a step that does not exist; a `tool` step without a tool, or an `llm` step with one. The other workflow checks wait until these are fixed |
| `unreachable_end` | fatal | No step in `end` can be reached from `start` through the allowed steps |
| `required_tool_off_graph` | fatal | A task's required tool that no allowed step on the way to an end calls |
| `infeasible_limit` | fatal | The least a run needs is over `max_latency_ms`, `max_tool_calls`, `max_steps` or `max_cost_per_interaction_usd` |
| `workflow_tool` | warning | A step calls a tool that `tools` does not declare; checked only when `tools` is not empty |
| `forbidden_step` | warning | A step calls a tool that `allowed_tools` leaves out; runs are then checked without it |
| `near_limit` | warning | The least a run needs is 90 % of a limit or more; a limit of 0 that the cheapest run meets exactly gives no warning |
| `cost_not_checked` | info | The contract caps the cost, but its LLM steps have no price |

Each limit is checked on its own, against the cheapest run for that limit, and the diagnostic
names the steps of that run. The cost of an LLM step comes from a function of its input and
output tokens: `check_contract(contract, cost_fn=...)` in Python, or `validate --model` from the
command line. `run` and `replay` check the workflow without prices.

A contract without `workflow` gets none of these checks, and its contract hash stays the same.

### Joint check

The checks above look at each limit on its own, so two limits can each be met by a different run
while no single run meets both. When none of them is fatal, a solver asks whether one run meets
the limits together, and, for each task with `required_tools`, whether one run meets the limits
and calls each of those tools. The limits are `max_latency_ms`, `max_tool_calls`, `max_steps`, and
`max_cost_per_interaction_usd` only when the LLM steps have prices (`cost_fn` or `--model`).
Policies and `success_criteria` are not part of it. It needs the `analysis` extra:

```bash
pip install "agentanvil[analysis]"
```

| Check | Level | Finds |
|---|---|---|
| `joint_infeasible` | fatal | No run meets a set of limits and required tools together; the diagnostic names a minimal set that clashes: without any one of its clauses, some run exists |
| `joint_check_undecided` | warning | The solver gave no answer within 10 seconds, shared by all the checks of the contract |
| `joint_check_skipped` | info | The extra is not installed |

The check runs only when there are at least two clauses to combine, and not after another fatal
diagnostic, which it would only restate. Two tasks with the same clash give one diagnostic. Runs
are followed as far as the shortest run that calls every required tool can need, since no step
takes less than nothing, so a run longer than `max_steps` can still be named as the reason.
