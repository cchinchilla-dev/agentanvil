# AgentAnvil

Project rules for contributors and AI coding assistants. Any assistant that reads `AGENTS.md` (Claude Code, Codex, Copilot, Cursor, …) picks these up; Claude Code reads them through `CLAUDE.md`.

## Build & test
- `uv sync --group dev` — install (core only, no AgentLoom)
- `uv sync --group dev --extra agentloom` — install with AgentLoom, for `AgentLoomBackend`
- `uv sync --group dev --extra all` — install with every optional extra
- `make check` — every CI gate in one go, check-only (no auto-fix)
- `uv run pytest` — tests
- `uv run pytest tests/runner/test_docker_daemon.py -m docker` — `DockerRunner` against a real daemon, left out by default
- `uv run ruff check src/ tests/` — lint
- `uv run ruff format src/ tests/` — format
- `uv run mypy src/` — strict type check
- `uv run agentanvil validate path/to/contract.yaml` — validate a contract
- `uv run agentanvil run agent.py -c contract.yaml --judge openai:gpt-4.1-mini` — evaluate an agent; `agentanvil replay` repeats a recorded evaluation offline
- `uv run agentanvil generate contract.yaml` — the scenarios `run` would generate, as YAML; `agentanvil analyze agent.py` prints what an agent's code declares
- `uv run agentanvil proxy --log-dir recordings` — run the transport proxy ([docs/transport-proxy.md](docs/transport-proxy.md))

## Rules

**Async**: always `anyio`, never raw `asyncio`.

**Models**: Pydantic v2 everywhere. No `Any` in public signatures. `from __future__ import annotations` at the top of every module that uses type hints.

**LLM calls**: always go through the `LLMBackend` boundary in `src/agentanvil/backends/base.py`. Never import provider SDKs or call LLM HTTP endpoints directly from business logic. The one exception is the transport proxy (`record_replay/proxy.py`), which forwards OpenAI-compatible JSON with `httpx` because the payload on the wire is what it records. `DirectBackend` (httpx-only, no AgentLoom) and `AgentLoomBackend` (optional extra; pulls resilience, observability and budget enforcement from AgentLoom) are implemented.

**Contracts**: the source of truth for what to test. Every module, current and planned (Generator, Evaluator, Reporter), derives its behaviour from the `AgentContract`.

**Portability**: AgentAnvil must remain operable without AgentLoom. CI runs the test matrix without extras and the whole suite once more with the `agentloom` and `analysis` extras. A LangChain quickstart using `DirectBackend` must complete in under 10 minutes for a new user. Do not introduce hard dependencies on AgentLoom in core modules.

**Errors**: domain errors subclass `AgentAnvilError` (`BackendError`, `RunnerError`, `RecordingError`, `ContractValidationError`, `AnalyzerError`). No bare `ValueError` / `KeyError` for framework-level failures.

**Commits**: Conventional-Commits with scope (`feat(backends): …`, `fix(runner): …`, `test(core): …`). Imperative, lowercase after the colon, single-line subject. The PR title becomes the squash-merge commit on `main`, so the same rule applies to PR titles. Release commits are the one exception: exactly `bump version to X.Y.Z`, with no type or scope, because `auto-tag.yml` only tags commits that start with that prefix. Squash merge only.

**Versions**: when bumping the version, update `pyproject.toml`, `CHANGELOG.md` and `__version__` in `src/agentanvil/__init__.py` in the same commit. The `version-linearity` CI job fails when they disagree.

## Architecture (read these first)

Implemented (0.1.x):
- `core/contracts.py` — `AgentContract`, `Policy`, `Task`, `Constraints` — YAML ↔ Pydantic
- `core/contract_checks.py` — `check_contract`: static diagnostics of a contract (contradictions, dangling references, what nothing checks); models in `diagnostics.py`; see [docs/contracts.md](docs/contracts.md)
- `core/workflow.py` — `Workflow`: the optional graph of steps a run may take; `_workflow_checks.py` checks it and each limit against its cheapest run; `_joint_check.py` checks them together with Z3 (`analysis` extra)
- `core/models.py` — shared types: `Scenario`, `EvalResult`, `ScoreBreakdown`
- `core/traces.py` — `Trace` and typed `Step` records of an agent run
- `core/run_record.py`, `core/report.py` — run metadata and report models
- `backends/base.py` — `LLMBackend` ABC (the portability boundary)
- `backends/direct.py` — httpx-only backend for OpenAI, Anthropic, Google
- `backends/agentloom.py` — `AgentLoomBackend` over AgentLoom's provider gateway (`agentloom` extra); `_agentloom_adapter.py` translates the types
- `record_replay/` — `RecordingBackend` and `MockBackend` for deterministic replay; transport proxy (`proxy.py`, `proxy_session.py`, `proxy_layers.py`, `proxy_log.py`, `normalize.py`; faults in `proxy_faults.py` and `perturb*.py`) for any runtime at the HTTP boundary
- `runner/` — `Runner` ABC and `SubprocessRunner`; `DockerRunner` (`docker.py`, its image in `_docker_image.py`, each run's env file and container id in `_docker_run.py`) runs the agent in a container through the docker CLI, on an image pinned by its id; see [docs/runner-docker.md](docs/runner-docker.md)
- `runner/protocol.py` — the runner protocol in code: `build_input` writes a scenario as the agent's stdin; `parse_output` reads its stdout into an `AgentOutput` (response, tool-call steps, duration) or an error step
- `evaluator/` — objective layer: `evaluate_objective` measures a `RunRecord` and checks it against the contract (`_checks.py`); result models in `results.py`; LLM-judge layer: `SingleJudge` (`llm_judge.py`, rubrics in `_rubrics.py`, verdict models in `judge_types.py`); `repeated.py` summarises repeated runs (pass rate, pass^k, flaky scenarios)
- `pipeline/` — `run_scenarios` takes each scenario and repeat through a `Runner`, both evaluation layers and `verdict` (`verdict.py`) to a `RunOutcome`, with pass^k over the suite in a `SuiteResult` (`results.py`); settings, contract hash and run ids in `config.py`; scenario sets in `scenarios.py`; golden-report normalisation in `compare.py`; `ProxyBoundary` (`llm_boundary.py`, judge sessions in `judge_sessions.py`, the proxy and its sessions in `proxy_sessions.py`, manifest and costs in `recording.py`) records or replays the agent's and the judge's LLM calls through the transport proxy
- `reporter/` — `render` writes a `SuiteResult` as JSON (`json_reporter.py`), Markdown (`markdown_reporter.py`) or HTML (`html_reporter.py`, Jinja2 template in `templates/`); what the readable two share, untrusted text included, is in `_text.py`; see [docs/reports.md](docs/reports.md)
- `analyzer/` — `analyze_agent` reads an agent's code with `ast`, never importing it, into an `AgentProfile` (`profile.py`): framework (`framework.py`), prompts and entry point (`ast_walker.py`), template fields and Jinja files (`_templates.py`), tools (`_tools.py`); see [docs/analyzer.md](docs/analyzer.md)
- `generator/` — `generate` turns an `AgentContract` into scenarios, capped per category (`generate.py`): happy paths (`happy_path.py`), edge cases, from `input_schema` too (`edge_case.py`), and policy probes (`policy.py`); see [docs/generator.md](docs/generator.md)
- `exceptions.py` — `AgentAnvilError` hierarchy
- `cli/main.py` — Typer CLI (`version`, `validate`, `run`, `replay`, `proxy`, and `generate` and `analyze` from `cli/_inspect.py`); what they share is in `cli/_helpers.py`, the runner `run` picks in `cli/_runner.py`; the extras and commit `version` shows come from `cli/_version.py`

Planned (after 0.2.0, roadmap #18): `K8sRunner`.

## Observability contract

Shared types and observability names come from `agentloom.contracts`, a submodule of AgentLoom that ships with AgentLoom 0.5.0 (design in [agentloom#159](https://github.com/cchinchilla-dev/agentloom/issues/159); span and metric names stay experimental while the OpenTelemetry GenAI conventions are unstable). Import them when using the AgentLoom backend and never hardcode span attribute strings, so a rename on the AgentLoom side fails CI here instead of drifting silently.

With `DirectBackend`, AgentAnvil does not depend on AgentLoom; OpenTelemetry GenAI support for that path is planned.

## Review guidelines

Reviews (local assistant passes during development, and automated PR review) check, in order:

1. **Async safety** — any `asyncio.` import or raw asyncio primitive.
2. **Types** — `Any` in public signatures; data structures that are not Pydantic models.
3. **Backend boundary** — provider SDK imports or LLM HTTP calls outside `LLMBackend` implementations and the transport proxy.
4. **Portability** — any import of `agentloom` outside the optional AgentLoom backend; it must stay guarded so `pip install agentanvil` works without extras.
5. **Contract as source of truth** — hardcoded policies or criteria that should come from the `AgentContract`.
6. **Observability names** — span attribute or metric strings hardcoded instead of imported from `agentloom.contracts`.
7. **Errors** — framework-level failures raised as bare `ValueError` / `KeyError` instead of an `AgentAnvilError` subclass.
8. **Tests** — real API calls (mock with `httpx.MockTransport`), sleeps used for synchronisation, record/replay tests that are not byte-for-byte deterministic.
9. **Versions** — public API changes without a `CHANGELOG.md` entry; version bumps that skip one of `pyproject.toml` / `CHANGELOG.md` / `__version__`.

Do not flag style or lint issues: ruff and `mypy --strict` run in CI.

## Skills

Reusable task prompts (check, review, commit, pr, release, …) live in `.agents/skills/`. Claude Code loads them through the `.claude/skills` symlink; other assistants can read the `SKILL.md` files directly.
