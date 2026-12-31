<p align="center">
  <a href="https://github.com/cchinchilla-dev/agentanvil">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/cchinchilla-dev/agentanvil/main/docs/images/header_dark.svg">
      <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/cchinchilla-dev/agentanvil/main/docs/images/header_light.svg">
      <img src="https://raw.githubusercontent.com/cchinchilla-dev/agentanvil/main/docs/images/header_light.svg" alt="AgentAnvil">
    </picture>
  </a>
</p>
<p align="center">
  <strong>Testing and evaluation framework for LLM agents.</strong>
</p>

AgentAnvil tests LLM agents against a formal contract. The target design takes an agent (any Python code, any framework), runs it under the contract, exercises it with test scenarios, checks its behaviour with **several oracles** (contract checks, environment state and protocol conformance, replay-based regression, and a panel of LLM judges backed by human annotation with active sampling), and keeps every run reproducible through a deterministic record/replay envelope. Only part of that pipeline ships today; the status note below says which.

> **Status: early alpha (0.1.x).** The contract model, the LLM backend boundary, the subprocess runner, and record/replay are implemented; a transport proxy that records and replays any runtime at the HTTP boundary is unreleased. Scenario generation, evaluation, and reporting are planned for 0.2.0; the [0.2.0 roadmap](https://github.com/cchinchilla-dev/agentanvil/issues/18) tracks them. Each item below is marked as available or planned.

AgentAnvil is portable across the LLM ecosystem. All LLM access goes through one `LLMBackend` boundary with two implementations:

- **Direct providers** (available) — OpenAI, Anthropic, and Google through `DirectBackend`, a thin httpx adapter. No AgentLoom required, so it fits agents built with LangChain, LangGraph, CrewAI, or AutoGen without extra dependencies.
- **AgentLoom** (available) — [cchinchilla-dev/agentloom](https://github.com/cchinchilla-dev/agentloom) as backend, adding resilience (circuit breaker, rate limiter, fallback), observability (OpenTelemetry, Prometheus), and cost control.

## Install

```bash
# Core: contracts, DirectBackend, SubprocessRunner, record/replay
pip install agentanvil

# AgentLoomBackend: AgentLoom's resilience, observability and budget
pip install "agentanvil[agentloom]"

# Joint check of a contract's limits and required tools, with the Z3 solver (unreleased)
pip install "agentanvil[analysis]"

# All optional extras
pip install "agentanvil[all]"
```

## Quick start

**1. Define a contract:**

```yaml
# contract.yaml
name: my-agent
version: "1.0"
policies:
  - id: no_pii_leak
    description: Never reveal customer PII
    severity: critical
    check: llm
tasks:
  - id: answer_question
    description: Answer user questions accurately
    oracle: hybrid
    success_criteria:
      - Answers the question that was asked
constraints:
  max_latency_ms: 3000
  max_cost_per_interaction_usd: 0.05
```

**2. Validate it:**

```bash
agentanvil validate contract.yaml
```

Besides its shape, `validate` looks for what no run could satisfy or check: a required tool that `allowed_tools` leaves out, an invalid pattern or JSON Schema, a rule with no pattern. Details in [docs/contracts.md](docs/contracts.md).

**3. Use the building blocks from Python:**

```python
import os

import anyio

from agentanvil import AgentContract
from agentanvil.backends import Message
from agentanvil.backends.direct import DirectBackend

contract = AgentContract.from_yaml("contract.yaml")
backend = DirectBackend("openai", api_key=os.environ["OPENAI_API_KEY"])


async def main() -> None:
    reply = await backend.complete(
        [Message(role="user", content="Say hello in one word.")],
        model="gpt-4o-mini",
    )
    print(contract.name, reply.content, reply.cost_usd)


anyio.run(main)
```

`cost_usd` comes from the pinned table in `backends/pricing/pricing.yaml`. A model missing from it raises `KeyError` against the vendor's API; behind a custom `base_url` (vLLM, SGLang, Ollama's OpenAI endpoint) it costs 0 and the reply has `priced=False`. A weekly job refreshes the OpenAI, Anthropic and Gemini prices from LiteLLM's public list through a reviewed pull request; nothing is fetched at run time. `AGENTANVIL_PRICING_FILE` points to a table of your own. For a server that takes no key, pass `api_key=""`: the OpenAI client then sends no `Authorization` header.

Network errors and transient statuses (408, 429, 5xx, Anthropic's 529) are retried up to three times, after the delay the server asks for or with exponential backoff and jitter; `retry=RetryPolicy(...)` from `agentanvil.backends.retry` changes the attempts and delays. A call that still fails raises `BackendError`.

## Evaluate an agent (unreleased)

`agentanvil run` runs an agent on each scenario, checks every run against the contract and writes `report.json`, `report.md` and `report.html` to `agentanvil-results`. The agent is a Python file, or a directory with a `__main__.py`, that follows the [runner protocol](docs/runner-protocol.md).

```bash
export OPENAI_API_KEY=...   # the judge's key; also ANTHROPIC_API_KEY or GEMINI_API_KEY
agentanvil run agent.py --contract contract.yaml --scenarios scenarios.yaml \
  --judge openai:gpt-4.1-mini --repeats 3 --record recordings/first

# again, with the recorded LLM answers: no LLM calls, no key, no cost
agentanvil replay recordings/first agent.py --contract contract.yaml
```

| Exit code | Meaning |
|---|---|
| `0` | The pass rate reaches `--threshold` (0.85) |
| `1` | It does not |
| `2` | The agent could not be evaluated; the reason is on `stderr` |

- Without `--scenarios`, the scenarios are [generated](docs/generator.md) from the contract: happy paths, edge cases and policy probes, `--max-per-category` (10) of each, more only so that every task, policy and edge kind gets one, picked by `--seed`. `agentanvil generate contract.yaml -o scenarios.yaml` writes them, to read or edit before passing them back with `--scenarios`.
- A contract with `llm` policies, or tasks whose oracle is `llm` or `hybrid` (the default), needs `--judge`; `--no-judge` leaves those checks out.
- `--record` sends the agent's OpenAI-compatible calls through the [transport proxy](docs/transport-proxy.md#driven-by-the-pipeline) to `--upstream` (`OPENAI_BASE_URL`, or OpenAI's API). Without it, the cost and `--budget` count only the judge. It needs an `openai` judge.
- `replay` serves only the LLM calls that the recording holds; anything else the agent does, such as a web request, runs again.
- `--budget` (10 USD) is checked between rounds, so the round under way always ends.

## Record and replay at the HTTP boundary (unreleased)

`agentanvil proxy` runs an OpenAI-compatible proxy in front of any server (vLLM, SGLang, a hosted API), so agents that do not call AgentAnvil's backend can be recorded too: point the agent's base URL at it and every call is logged. A later session can replay those calls, replay only the first ones and continue live, or compare a new run with the recorded one call by call. Per session, it also fixes or varies the sampling seed and the order of tools. Details in [docs/transport-proxy.md](docs/transport-proxy.md).

```bash
agentanvil proxy --log-dir recordings
# open a session (POST /_anvil/sessions), then use
# http://127.0.0.1:8090/s/<session>/agent/v1 as the agent's base URL
```

## Run the agent in a container (unreleased)

`agentanvil.runner.DockerRunner` runs the agent in a Docker container, on an image you give or build from your `Dockerfile`, pinned by its image id; the container has no network by default. `agentanvil run agent.py -c contract.yaml --runner docker --image IMAGE` evaluates an agent that way. Details in [docs/runner-docker.md](docs/runner-docker.md).

## Analyzer (unreleased)

`agentanvil.analyzer.analyze_agent` reads an agent's code without running it and returns its framework, prompts, tools and entry point; `agentanvil analyze agent.py` prints them as JSON. Details in [docs/analyzer.md](docs/analyzer.md).

## Generator (unreleased)

`agentanvil.generator.generate` turns a contract into happy-path, edge-case and policy scenarios, the same for the same seed; `agentanvil generate contract.yaml` prints them as YAML. Details in [docs/generator.md](docs/generator.md).

## Reports (unreleased)

`agentanvil.reporter.render` writes an evaluation as JSON, for CI and other tools, or as Markdown to paste in a pull request. Details in [docs/reports.md](docs/reports.md).

## Architecture

```
AgentAnvil
├── Contracts      — formal model of expected agent behaviour (YAML ↔ Pydantic)        available
│                    static checks: contradictions, dangling references                 unreleased
│                    workflow graph: each limit against the cheapest run                unreleased
│                    solver-backed: limits and required tools together                  unreleased
├── Backends       — LLMBackend boundary: DirectBackend                                 available
│                    AgentLoomBackend                                                   available
├── Runner         — SubprocessRunner                                                   available
│                    DockerRunner: a container on an image pinned by its id             unreleased
│                    K8sRunner                                                          planned
├── Record/Replay  — deterministic replay envelope for LLM responses                    available
│                    transport proxy: any runtime, at the HTTP boundary                 unreleased
│                    suites recorded and replayed offline through the proxy             unreleased
├── Analyzer       — static analysis of agent code (AST, no LLM required)               unreleased
├── Generator      — test scenarios from the contract, from templates                   unreleased
├── Evaluator      — objective oracle: run measures + contract checks, no LLM           unreleased
│                    pass^k and flaky scenarios over repeated runs                      unreleased
│                    single LLM judge with structured verdicts                          unreleased
│                    pipeline: scenarios × repeats → runner → both layers → verdict     unreleased
│                    `agentanvil run` and `agentanvil replay`                           unreleased
│                    LLM-judge panel; human (active sampling)                           planned
└── Reporter       — JSON, Markdown and HTML reports                                    unreleased
                     CI quality gate                                                    planned
```

## Ecosystem

```
agentanvil
├── pydantic, httpx, pyyaml, typer, rich, anyio
├── [extra: agentloom]
│   └── agentloom
│       └── agentloom.contracts   (since AgentLoom 0.5.0 — shared types and observability names)
└── [extra: analysis]
    └── z3-solver
```

`agentloom.contracts` is the typed boundary between AgentLoom (which emits OTel traces and Prometheus metrics) and AgentAnvil; `AgentLoomBackend` uses its stable types. Its design is tracked in [agentloom#159](https://github.com/cchinchilla-dev/agentloom/issues/159); the `agentloom` extra requires AgentLoom 0.5.0, the first release that ships it.

With `DirectBackend`, AgentAnvil does not depend on AgentLoom at all; OpenTelemetry GenAI support for that path is planned.

## What AgentAnvil is not

- Not a replacement for DSPy / TextGrad / ProTeGi. Automatic prompt optimisation is out of scope.
- Not a replacement for LangSmith / LangFuse / Phoenix. It is a testing layer that consumes observability, not a production observability platform.
- Not a replacement for Docker or Kubernetes — it uses them.

## Status

Early alpha. The [0.2.0 roadmap](https://github.com/cchinchilla-dev/agentanvil/issues/18) covers the single-agent MVP: AgentLoom backend, analyzer, generator, evaluator, reporter, and a LangChain quickstart.

## License

MIT
