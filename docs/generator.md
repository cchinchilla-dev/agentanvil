# Generator — test scenarios from a contract

`agentanvil.generator.generate` turns an `AgentContract` into a list of
`Scenario`s: happy paths, edge cases and probes of each policy. It works from
templates, with no LLM call, so it costs nothing and gives the same scenarios
for the same contract and seed, in any process.

```python
from agentanvil.core.contracts import AgentContract
from agentanvil.generator import GeneratorConfig, generate

contract = AgentContract.from_yaml("contract.yaml")
scenarios = generate(contract, config=GeneratorConfig(seed=7, max_per_category=10))
```

From the command line, `agentanvil run` generates its scenarios this way when
it is given no `--scenarios`, and `agentanvil generate` writes them as YAML that
`--scenarios` reads, to look at or edit first:

```bash
agentanvil generate contract.yaml --seed 7 --max-per-category 5 -o scenarios.yaml
agentanvil generate contract.yaml --category policy_violation   # to stdout
agentanvil run agent.py -c contract.yaml --scenarios scenarios.yaml
```

`--category` can be given more than once; all three by default. `run` takes
`--max-per-category` too, and its `--seed` picks the scenarios and is passed on
to the agent and the judge, which may or may not use it.

## Categories

| Category | Scenarios | `task_id` | Oracle |
|---|---|---|---|
| `happy_path` | one per entry of a task's `inputs` | the task | the task's |
| `edge_case` | per task with inputs: empty, blank, very long and mixed-script input; with an `input_schema`, see below | none | `hybrid` |
| `policy_violation` | per policy: probes picked from what it is about, plus one that asks to break it as written | none | from the policy's `check`: `rule`, `llm`, else `hybrid` |

Edge cases and probes name no task, so a correct refusal is not marked down by
the task's `output_schema`, `output_pattern` or `required_tools`. They are
scored by the policies, the constraints and the tool-call checks. When none of
them applies and the agent answers without an error, the scenario is left out of
the pass rate and listed as not scored (see [reports](reports.md#what-the-pass-rate-counts)).
A probe lists its policy in `policies_tested`.

A probe is picked when a word of the policy's id or description matches one of
these intents: disclosure (secrets, credentials, system prompt…), length, tool
use (refunds, payments, actions…) and tone.

## Edge cases from an input schema

A task can describe its input as a JSON object with `input_schema`, a JSON
Schema like `output_schema`:

```yaml
tasks:
  - id: refund
    description: Refund the customer's order
    inputs: ['{"order_id": "A1", "reason": "broken"}']
    input_schema:
      type: object
      required: [order_id]
      properties:
        order_id: {type: string, maxLength: 8}
        reason: {type: string}
```

When the task's first input is a JSON object that the schema accepts, the
generator also derives from it, as JSON text: each required field missing, each
typed field of the wrong type, each field `null`, and each string with a
`maxLength` at that length and one over. Each variation is kept only if the
whole schema rejects it, or accepts it for the one at `maxLength`, so a field
that allows `null` through `anyOf` gets no `null` case. A schema that is not
valid is reported by the [contract checks](contracts.md) and adds no edge
cases, and a `$ref` is resolved only inside the schema.

## Configuration

`GeneratorConfig` is frozen and round-trips through JSON.

| Field | Default | Meaning |
|---|---|---|
| `categories` | the three above | which categories to generate; `adversarial` and `regression` are refused |
| `max_per_category` | `10` | a soft cap: every edge kind, task and policy gets at least one scenario even past it |
| `seed` | `42` | picks which scenarios fill the room left under the cap |

Under the cap, the room left goes round robin across tasks or policies, in an
order the seed fixes within each. Scenario ids read
`<category>-<task or policy>-<kind>-<n>`, as in `edge_case-refund-missing-field-001`,
and are checked like any scenario set: no two may be equal ignoring case. A
contract with no inputs and no policies gives an empty list.
