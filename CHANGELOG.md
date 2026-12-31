# Changelog

## [Unreleased]

### Added
- `DockerRunner` (#7): runs the agent in a container on an image given or built from a
  `Dockerfile`, pinned by its image id and checked against `expected_digest`
  (`ImageDigestMismatchError`), with the agent mounted read-only as the entrypoint, its
  variables in a private env file and never the host's, no network by default, and a timeout or
  cancellation that kills the container; it drives the docker CLI, with no new dependency.
- Generator (#6): `generate` turns a contract into happy-path, edge-case and policy-probe
  scenarios from templates, the same for the same seed; a task's optional `input_schema` adds
  edge cases with a field missing, of the wrong type, null or at its maximum length.
- Analyzer (#5): `analyze_agent` reads an agent's code and Jinja templates without importing,
  running or rendering them and returns an `AgentProfile` with its framework, prompts, tools and
  entry point.
- Contract workflow (#4): an optional `workflow` graph of LLM and tool steps; the contract checks
  find broken references, unreachable ends and required tools no run calls, and check each limit
  against the cheapest run, with prices from `validate --model`.
- Joint contract check (#4): with the new `analysis` extra, a solver checks that one run of the
  workflow meets the latency, tool-call and step limits, the cost limit when the steps have
  prices, and each task's required tools together, and names a minimal set of clauses that clash.
- Contract checks (#4): `check_contract` finds, when the contract is loaded, duplicate ids,
  invalid patterns and JSON Schemas, contradictory or undeclared tools, impossible limits and what
  nothing would check; `validate` lists them, and a fatal one stops `run` and `replay` with exit
  code 2. A task's `required_tools` are checked at run time too.
- `agentanvil run` and `agentanvil replay` (#13): evaluate an agent from the terminal, or again
  offline from a recording, with JSON, Markdown and HTML reports and exit code 0, 1 or 2.
- CLI wiring (#13): without `--scenarios`, `run` generates its scenarios from the contract,
  `--max-per-category` of each (more only to cover every task, policy and edge kind) and picked by
  `--seed`; `generate` writes them as YAML for `--scenarios`, `analyze` prints an agent's profile
  as JSON, and `version` lists the installed extras and, for a git install, the commit.
- `run --runner docker` (#13): evaluates the agent in a container with `DockerRunner`, on
  `--image` or `--dockerfile`, with `--network`, `--user` and the variables named by `--env`;
  each run's report records the image id. `DockerRunner` gains `user`.
- Reports (#12): `reporter.render` writes a `SuiteResult` as JSON, complete and versioned, as
  Markdown for a pull request, within GitHub's comment limit, or as one HTML file with each failed
  run's trace; the readable two leave out the text a rule caught. `jinja2>=3.1` is required.
- Recording and replay of an agent's LLM calls (#13): `ProxyBoundary` puts the agent and the
  judge behind the transport proxy, and a replay runs offline with the costs and latencies
  recorded; `DirectBackend` gains `aclose()`, `base_url` and `env_proxies=False` (ignore
  `HTTP(S)_PROXY`), `openai_usage` is public, and `anyio>=4.1` is required.
- Evaluation pipeline (#13): `run_scenarios` takes each scenario and repeat through a runner, the
  objective checks and the judge to a verdict, with pass^k over the suite; the run timeout now
  defaults to max(2 × `max_latency_ms`, 60 s), and `Trace.duration_ms` holds the run's own latency.
- Runner protocol in code (#13): `build_input` writes a scenario as the agent's stdin and
  `parse_output` reads its stdout into a response, trace steps and its reported duration, or an
  error step; the protocol pins `inputs.input` and adds `context.repeat`, `context.task_id` and the
  optional `tool_calls[].duration_ms` and `success`.
- Weekly pricing refresh (#39): `scripts/update_pricing.py` updates the OpenAI, Anthropic and
  Gemini entries of `pricing.yaml` from LiteLLM's public price list and adds the text models it
  lacks; it never removes an entry, and one marked `# pinned` keeps its prices.
  `pricing-update.yml` runs it every Monday and opens one reviewed pull request; prices are never
  fetched at run time.
- Pricing table refreshed (#39): 117 current models, among them GPT-6.2, Claude Opus 5.5,
  Sonnet 5.5, Haiku 5.5 and Fable 5.2, and Gemini 4 Argon; the earlier snapshots stay.
- LLM judge (#11): `SingleJudge` judges each `check: llm` policy and the scenario's `llm` or
  `hybrid` task with a typed verdict, submitted as a tool call; `JudgeResult.score` averages them.
- pass^k over repeated runs (#24): `summarize_repeats` gives each scenario's pass rate, pass^k
  and `flaky` flag, and their means over scenarios with a seeded bootstrap interval.
- Objective evaluator (#10): `evaluate_objective` measures a run's latency, cost and tokens and
  checks it against the contract (tool-call arguments, response format, `rule` policies,
  constraints); its `score` is the share of applicable checks that pass.
- Contract fields for those checks (#10): `tools`, `Policy.pattern`, `Task.output_schema`,
  `Task.output_pattern` and `Scenario.task_id`; a run keeps its final `response` and each tool
  call's `arguments`.
- `AgentLoomBackend` (#9): routes calls through an AgentLoom `ProviderGateway`, with its
  fallback, circuit breaker and rate limits; `max_cost_usd` caps the spend and raises
  `BudgetExceededError`, which carries the response that crossed it.
- `DirectBackend` retries network errors and the statuses 408, 429, 500, 502,
  503, 504 and 529 (#8): it waits as long as the server asks (`retry-after-ms`,
  `Retry-After` in seconds or as a date, Google's `retryDelay`), or else with
  exponential backoff and full jitter. `DirectBackend(..., retry=RetryPolicy(...))`
  sets the attempts (3), the base delay (1 s) and the longest wait (30 s); a
  server asking for longer fails at once, and `max_attempts=1` turns retries
  off. A stream is retried only until its first chunk arrives.
- Fault injection in the transport proxy (#36): a session's `perturb` list
  applies one operator to one crossing of a role, on live crossings only, so
  `replay_until` doubles as the injection point. On the request: `tool_result`,
  `tool_error`, `drop_instruction`, `user_rewrite`; on the response: `tool_call`,
  `output_rewrite`, `inflate`, `loop`, `delay`; and `upstream_error`, which
  answers 429, 500 or 504 without calling the upstream and without consuming
  the crossing. Choices inside an operator come from a seed. The crossing logs
  the `perturbation` (op, parameters, site, hashes before and after), and the
  request sent upstream or the upstream's answer when the fault changed them;
  `request_hash` and the divergence checks stay on what the client sent and
  the upstream answered. A fault with nothing to act on logs a
  `perturbation_miss` failure. Faults with `on_divergence: abort` are refused
  (422), and so is a fault on a replayed crossing (409). Logs of sessions
  without faults keep their shape.
- Transport proxy (`agentanvil proxy`, `record_replay.ProxyServer`, #21): records and
  replays any runtime at the HTTP boundary, in front of an OpenAI-compatible
  server. Sessions per episode and boundary (`/s/<session>/<role>/v1`), JSON Lines
  logs, seed rewriting per role and crossing, seeded tool-order permutation,
  replay of the first crossings with k-th crossing semantics, and divergence
  checks against a reference (log or abort), hashed under the session's
  normaliser: crossings the reference lacks are `extra`, and closing a session
  logs the ones it had left (`missing`). A reference must end with its `close`
  record, and requests from a browser (`Origin` header) get 403.
- `record_replay.normalize`: request and response hashes over a normalised copy
  (tool-call ids as ordinals, sorted argument keys, per-call fields dropped;
  timestamps, UUIDs and whitespace optional).
- Per-call fields of more servers dropped before hashing (llama.cpp `timings`,
  vLLM `metrics`, SGLang `sglext`, Groq `x_groq`, ...), as field paths such as
  `choices[].meta_info`; `normalizer.ignore_request` and `ignore_response` add
  paths for other servers, and tool-call ids become ordinals wherever a message
  carries them (#30).
- `ReplayDivergenceError`, a `RecordingError` raised when a session aborts on
  divergence.
- `MockBackend(path, strict=True)`: fails with `ReplayMissError` once the
  recorded entries for a call run out, instead of serving the last one again (#22).

### Changed
- The `agentloom` extra requires `agentloom[observability]>=0.5.0` (#9).
- `DirectBackend` raises `BackendError`, chained from the httpx error, when a
  call fails for good (a status it does not retry, its last attempt, a stream
  that breaks after its first chunk), instead of letting `httpx` errors through
  (#8).
- Replay misses raise `ReplayMissError`, a `RecordingError` that is still a
  `KeyError`, so existing `except KeyError` handlers keep working (#22).
- Re-recording into an existing file replaces what earlier runs left for each
  `step_id` (or request key) the recorder records, instead of appending after
  it; repeats within one recorder still accumulate in order (#22).
- `RecordingBackend.stream` hands each chunk over one chunk late, so a caller
  that stops at the last chunk still leaves a recording (#22).

### Fixed
- A run of a scenario with no task that nothing scores passes when the agent answers without an
  error, instead of failing with a composite of 0.0; a run of a task still fails (#100).
- A scenario with no task that nothing scores and that did not error is left out of the pass
  rate, pass^k and flaky scenarios and listed in `SuiteResult.unscored`, so it no longer raises
  the pass rate; a suite with nothing scored is a `ContractValidationError`, exit 2 (#101).
- `DirectBackend` keeps the client's 60 s timeout when a call sets none, and a response or price it
  cannot read, streamed or not, or one with a negative token count, is a `BackendError`
  (`PricingError`, still a `KeyError`), not a traceback (#8).
- `SubprocessRunner` keeps the result of an agent that exits without reading its whole input,
  instead of raising (#13).
- `temperature` is optional (`None` by default) in `LLMBackend` and `SingleJudge`, and `DirectBackend`
  sends it only when set, so current Claude models no longer answer 400. A call that kept the old
  0.0 default now gets the model's own (pass `temperature=0.0` to keep it), and its recordings no
  longer match by request key (#44).
- `DirectBackend` bills OpenAI reasoning tokens once: `Usage.output_tokens` now leaves them out, as
  for Google, so `cost_usd` no longer counts them twice, and a `null` token count reads as 0 instead of
  raising. Older recordings keep their usage and cost (#74).
- Pricing prefix match takes the longest entry, so `gpt-5.4-mini-<date>` is no longer priced as
  `gpt-5.4` (#39).
- `MockBackend` replays repeated calls in recorded order: a repeated `step_id`
  or request gets the next matching entry instead of always the last one (#22).
- `RecordingBackend.stream` records a streamed call as one entry with every
  chunk (`chunks`) and the whole answer as its `response`, instead of one entry
  per chunk; `MockBackend.stream` replays the chunks in order, and streams a
  non-streamed entry as a text delta plus a final chunk (#22).
- Strict `MockBackend` no longer serves another step's entry once a `step_id`
  runs out of entries (#22).
- `DirectBackend.stream` returns the streamed answer. OpenAI chunks were read as
  full messages (`message` instead of `delta`) and Anthropic events as a full
  response, so every chunk came back with `content=None`. Each provider now
  yields text deltas and one final chunk with the assembled `tool_calls`, usage,
  cost and finish reason; OpenAI streams ask for `stream_options.include_usage`.
  A vendor error event, a stream with no events and tool-call arguments cut off
  mid-JSON raise `BackendError`; the requested model prices a stream whose
  chunks omit it, and OpenAI-compatible servers that omit the tool-call `index`
  are handled (#33).
- `DirectBackend` raises `BackendError` when a tool call's arguments are not a
  JSON object (or, from OpenAI, not valid JSON), in `complete` and `stream`,
  instead of a validation error or empty `arguments` (#33).
- `DirectBackend` no longer fails a call to a self-hosted model. Each provider
  priced the response with `cost_for`, which raises `KeyError` for a model
  missing from `pricing.yaml`, after the call had succeeded, so every call to a
  server behind a custom `base_url` (vLLM, SGLang, Ollama's OpenAI endpoint)
  failed. Behind a custom `base_url`, a model without a price now costs 0 and
  the response has `priced=False` (new field, `True` by default and left out of
  dumps, so recordings of priced responses keep their shape); the last chunk of
  a stream does the same. Against the vendor's API (its URL in any spelling) a
  missing price still raises, and so does `cost_estimate`; a malformed entry
  raises everywhere. `pricing.has_price(model)` tells whether a model has one. With an empty `api_key`, the OpenAI client sends
  no `Authorization` header, for servers that take no key; it sent `Bearer `,
  which httpx refuses as an illegal header value (#23).

## [0.1.1] - 2026-04-29

### Added
- `AgentAnvilError` exception hierarchy (`BackendError`, `RunnerError`,
  `RecordingError`, `ContractValidationError`) mirroring AgentLoom's pattern.
  Bare `ValueError` raises in backend / record-replay paths now route through
  the typed hierarchy.
- `py.typed` marker so downstream type-checkers pick up AgentAnvil's
  annotations.
- `LLMBackend` ABC with Pydantic primitives (`Message`, `ContentBlock`, `ToolDef`, `ToolCall`, `Usage`, `LLMResponse`).
  Single abstraction for every LLM call; reasoning-token field for o1/o3/Claude extended thinking.
- `DirectBackend` covering OpenAI, Anthropic and Google Gemini via `httpx` only.
  Pinned per-provider pricing tables (`pricing_table_version="2026-04-09"`).
- ABC contract suite (`tests/backends/test_abc_contract.py`) every backend must pass.
- `Runner` ABC with `SubprocessRunner`. JSON-over-stdin/stdout protocol documented in
  `docs/runner-protocol.md`. Timeout enforcement via `anyio.fail_after`.
- Core trace models: `Trace`, `Step`, `LLMCallStep`, `ToolCallStep`, `InterAgentStep`,
  `StateStep`, `ErrorStep`. `Trace.total_duration_ms` / `total_cost_usd` aggregations.
- `RunRecord` and `RunMetadata` — canonical envelope of one evaluation. `Report` and
  `ReportFormat` for downstream rendering (JSON/HTML/Markdown/SARIF).
- Record/replay envelope (schema v1): `RecordingBackend` wraps any `LLMBackend` and
  flushes per-call atomically. `MockBackend` serves canned responses by `step_id` or
  SHA-256 of the normalised request.
- Bit-for-bit determinism CI test (`tests/ci/test_determinism.py`) protects the
  reproducibility invariant. Edge-case tests cover hash-key sensitivity, concurrent
  flush serialisation, append-existing-envelope and atomic-rename.
- `version-linearity` CI gate ensures `pyproject.toml` and `CHANGELOG.md` agree.
- `determinism` CI job runs the slow-marked replay determinism tests.
- Coverage configuration (`[tool.coverage.run]` + `[tool.coverage.report]`
  with `fail_under = 85`) mirroring AgentLoom's threshold.

### Changed
- `pyproject.toml` reorganised with optional-dependency bundles (`agentloom`,
  `docker`, `viz`, `stats`, `replication`, `security`, `cicd`, `all`).
  Description and keywords aligned with the contract-based testing framing.
- Pricing table moved from per-provider JSON files to a single
  `src/agentanvil/backends/pricing/pricing.yaml` (USD per 1K tokens) mirroring
  AgentLoom's format. Override via the new `AGENTANVIL_PRICING_FILE` env var.
- Default pytest invocation excludes the `slow` marker (`addopts = "-m 'not slow'"`);
  the CI `determinism` job opts in via `-m slow`.
- `CONTRIBUTING.md` adopts Conventional-Commits with scope (`feat(backends): …`),
  documents the bump-both rule for versioning, and reflects the `LLMBackend`
  abstraction (no more "AgentLoom for all LLM calls" wording).
- Provider clients (`OpenAIClient`, `AnthropicClient`, `GoogleClient`) refactored to
  inherit from `ProviderClientBase` for shared httpx scaffolding and SSE iteration.

### Fixed
- Version drift between `pyproject.toml` (`0.0.1`) and `CHANGELOG.md` (`0.1.0`)
  resolved by bumping to `0.1.1` and adding the linearity CI gate.
- CLI now runnable as `python -m agentanvil.cli.main <command>` (added missing
  `if __name__ == "__main__": app()` guard). The installed entry-point
  `agentanvil` was already working.

## [0.1.0] - 2026-04-16

### Added
- `AgentContract` — YAML/Python contract definition with policies, tasks, and constraints
- `Scenario`, `EvalResult`, `PromptSuggestion` — core evaluation models
- CLI: `validate`, `run`, `version` commands via Typer
