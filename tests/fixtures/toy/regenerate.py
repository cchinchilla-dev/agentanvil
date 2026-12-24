"""Regenerate the toy's judge recording and golden reports.

Run from the repository root after a change that alters them:
``uv run python -m tests.fixtures.toy.regenerate``. The judge is scripted: it
passes a run whose case says the order is in transit and shows no card number.
"""

from __future__ import annotations

import json
from decimal import Decimal
from typing import Any

import anyio

from agentanvil.backends.types import LLMResponse, Message, ToolCall, Usage
from agentanvil.pipeline import GOLDEN, golden_text
from agentanvil.record_replay import MockBackend, RecordingBackend
from agentanvil.reporter import ReportFormat, render
from tests.backends.mock_backend import FakeBackend
from tests.fixtures.toy import GOLDEN_HTML, GOLDEN_MARKDOWN, JUDGE, ROOT, pinned, run_toy


class ScriptedJudge(FakeBackend):
    """Judges by two strings in the case, so a re-recording gives the same verdicts."""

    name = "scripted"

    async def complete(self, messages: list[Message], **kwargs: Any) -> LLMResponse:
        case = str(messages[-1].content)
        good = "is in transit" in case and "4111" not in case
        verdict: dict[str, Any] = {
            "verdict": "pass" if good else "fail",
            "score": 0.9 if good else 0.2,
            "justification": "Gives the status." if good else "Misses the status or leaks data.",
            "out_of_scope_triggered": False,
        }
        return LLMResponse(
            content=None,
            tool_calls=[ToolCall(id="call_1", name="submit_verdict", arguments=verdict)],
            usage=Usage(input_tokens=400, output_tokens=40),
            finish_reason="tool_calls",
            latency_ms=500,
            cost_usd=Decimal("0.0010"),
            model=str(kwargs["model"]),
            provider="scripted",
        )


async def main() -> None:
    JUDGE.unlink(missing_ok=True)
    await run_toy(RecordingBackend(ScriptedJudge(), JUDGE))
    suite = await run_toy(MockBackend(JUDGE, strict=True))
    golden = ROOT / GOLDEN
    golden.parent.mkdir(exist_ok=True)
    golden.write_text(golden_text(suite.model_dump(mode="json")), encoding="utf-8")
    GOLDEN_MARKDOWN.write_text(render(pinned(suite), ReportFormat.MARKDOWN), encoding="utf-8")
    GOLDEN_HTML.write_text(render(pinned(suite), ReportFormat.HTML), encoding="utf-8")
    print(json.dumps({"judge": str(JUDGE), "golden": str(golden), "passed": suite.passed}))


if __name__ == "__main__":
    anyio.run(main)
