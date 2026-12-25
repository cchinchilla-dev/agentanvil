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
  fatal.
- `agentanvil run` and `agentanvil replay` print warnings and fatal diagnostics on `stderr`. A
  fatal one stops them with exit code `2` before the agent runs or the judge is called.

## The checks

| Check | Level | Finds |
|---|---|---|
| `duplicate_id` | fatal | Two policies, tasks or tools with the same id |
| `invalid_pattern` | fatal | A rule policy's `pattern`, a task's `output_pattern` or a `forbidden_patterns` entry that is not a valid regular expression |
| `invalid_schema` | fatal | A task's `output_schema` or a tool's `parameters` that is not a valid JSON Schema |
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
