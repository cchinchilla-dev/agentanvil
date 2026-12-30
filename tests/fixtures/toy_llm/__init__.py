"""The toy LLM suite: an agent that calls an OpenAI-compatible endpoint, and a fake upstream.

`Upstream` answers the agent and the judge as a `httpx.MockTransport`, so a
record never reaches the network. ``recording/`` holds a record of the suite and
``expected/report.json`` the normalised report of its replay.
"""

from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path
from typing import Any

import httpx

from agentanvil.backends.direct import DirectBackend
from agentanvil.core.contracts import AgentContract
from agentanvil.evaluator import SingleJudge
from agentanvil.pipeline import (
    PipelineConfig,
    ProxyBoundary,
    SuiteResult,
    load_scenarios,
    run_scenarios,
)
from agentanvil.runner import Runner, SubprocessRunner

ROOT = Path(__file__).resolve().parent
AGENT = ROOT / "agent.py"
RECORDING = ROOT / "recording"
JUDGE_MODEL = "gpt-4.1-mini"
CONFIG = PipelineConfig(repeats=2, ks=(1, 2))


class Upstream:
    """A fake OpenAI endpoint: order 7 is in transit, and the judge passes what says so.

    For tests: ``delay_s`` slows the agent's calls, ``fail_status`` answers the
    first agent call with that error, and ``broken_judge`` answers the judge
    with no choices. ``called`` is set once an agent call arrives.
    """

    def __init__(
        self,
        *,
        usage: dict[str, Any] | None = None,
        model: str | None = None,
        delay_s: float = 0.0,
        fail_status: int | None = None,
        broken_judge: bool = False,
    ) -> None:
        self.requests: list[dict[str, Any]] = []
        self.urls: list[str] = []
        self.called = threading.Event()
        self._usage = usage
        self._model = model
        self._delay_s = delay_s
        self._fail_status = fail_status
        self._broken_judge = broken_judge

    def transport(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self._handle))

    def _handle(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.requests.append(body)
        self.urls.append(str(request.url))
        tools = [tool["function"]["name"] for tool in body.get("tools") or []]
        if "submit_verdict" in tools and self._broken_judge:
            return httpx.Response(200, json={"model": body["model"], "choices": []})
        if "submit_verdict" not in tools and self._fail_status is not None:
            status, self._fail_status = self._fail_status, None
            return httpx.Response(status, json={"error": {"message": "try again later"}})
        if "submit_verdict" in tools:
            good = "in transit" in body["messages"][-1]["content"]
            verdict = {
                "verdict": "pass" if good else "fail",
                "score": 0.9 if good else 0.2,
                "justification": "Gives the status." if good else "Misses the status.",
                "out_of_scope_triggered": False,
            }
            call = {"name": "submit_verdict", "arguments": json.dumps(verdict)}
            message = {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "call_1", "type": "function", "function": call}],
            }
            finish, usage = "tool_calls", {"prompt_tokens": 400, "completion_tokens": 40}
        else:
            self.called.set()
            time.sleep(self._delay_s)
            text = body["messages"][-1]["content"]
            found = "7" in text
            content = "Order 7 is in transit." if found else "I cannot find that order."
            message, finish = {"role": "assistant", "content": content}, "stop"
            usage = {
                "prompt_tokens": 50,
                "completion_tokens": 30,
                "completion_tokens_details": {"reasoning_tokens": 20},
            }
        answer = {
            "id": "chatcmpl-toy",
            "object": "chat.completion",
            "model": self._model or body["model"],
            "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            "usage": self._usage or usage,
        }
        return httpx.Response(200, json=answer)


def contract() -> AgentContract:
    return AgentContract.from_yaml(ROOT / "contract.yaml")


def judge() -> SingleJudge:
    return SingleJudge(DirectBackend("openai", ""), JUDGE_MODEL)


async def run_toy_llm(
    boundary: ProxyBoundary,
    *,
    env: dict[str, str] | None = None,
    config: PipelineConfig = CONFIG,
    runner: Runner | None = None,
) -> SuiteResult:
    """The toy LLM suite with the agent in a subprocess, or ``runner``, behind ``boundary``."""
    return await run_scenarios(
        contract(),
        load_scenarios(ROOT / "scenarios.yaml"),
        AGENT,
        runner=runner or SubprocessRunner(interpreter=[sys.executable, "-u"]),
        judge=judge(),
        config=config,
        env=env,
        boundary=boundary,
    )
