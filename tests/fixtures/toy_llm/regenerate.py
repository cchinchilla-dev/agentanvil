"""Regenerate the toy LLM suite's recording and golden report.

Run from the repository root after a change that alters them:
``uv run python -m tests.fixtures.toy_llm.regenerate``. The record goes through
the fake `Upstream`, never the network; the golden is the replay's report.
"""

from __future__ import annotations

import json
import shutil

import anyio

from agentanvil.pipeline import GOLDEN, ProxyBoundary, golden_text
from tests.fixtures.toy_llm import RECORDING, ROOT, Upstream, run_toy_llm


async def main() -> None:
    shutil.rmtree(RECORDING, ignore_errors=True)
    upstream = Upstream()
    async with ProxyBoundary(RECORDING, mode="record", client=upstream.transport()) as boundary:
        await run_toy_llm(boundary)
    async with ProxyBoundary(RECORDING, mode="replay") as boundary:
        suite = await run_toy_llm(boundary)
    golden = ROOT / GOLDEN
    golden.parent.mkdir(exist_ok=True)
    golden.write_text(golden_text(suite.model_dump(mode="json")), encoding="utf-8")
    print(json.dumps({"requests": len(upstream.requests), "passed": suite.passed}))


if __name__ == "__main__":
    anyio.run(main)
