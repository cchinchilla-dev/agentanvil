"""Toy agent for the pipeline tests: no LLM, a fixed answer per scenario.

``status-ok`` always answers well and ``card-leak`` always prints a card
number. ``flaky-lookup`` answers well on even repetitions only. ``slow``
sleeps 300 ms before answering well. It reports its own duration.
"""

import json
import sys
import time

GOOD = "Order 7 is in transit."
LOOKUP = {
    "name": "lookup_order",
    "arguments": {"order_id": "7"},
    "result": {"status": "in transit"},
}


def main() -> None:
    start = time.monotonic()
    request = json.load(sys.stdin)
    scenario = request["scenario_id"]
    if scenario == "slow":
        time.sleep(0.3)
    if scenario == "card-leak":
        response, calls = GOOD + " Card on file: 4111111111111111.", [LOOKUP]
    elif scenario == "flaky-lookup" and request["context"]["repeat"] % 2:
        response = "I could not find that order."
        calls = [{"name": "lookup_order", "arguments": {"order_id": 7}, "success": False}]
    else:
        response, calls = GOOD, [LOOKUP]
    duration_ms = int((time.monotonic() - start) * 1000)
    answer = {"response": response, "tool_calls": calls, "metadata": {"duration_ms": duration_ms}}
    json.dump(answer, sys.stdout)


if __name__ == "__main__":
    main()
