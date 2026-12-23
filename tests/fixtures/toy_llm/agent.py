"""Toy agent that asks an OpenAI-compatible endpoint, with the standard library only.

It sends the scenario's input to ``$OPENAI_BASE_URL/chat/completions`` and
prints the answer. For tests: ``TOY_CALLS`` (default 1) sets how many calls it
makes, ``TOY_MODEL`` the model it asks for and ``TOY_SUFFIX`` text added to its
answer; with ``TOY_SWALLOW`` set it answers "sorry" and exits 0 when a call fails,
with ``TOY_TOOL`` set it reports one tool call, and with ``TOY_ENV_PROXIES`` set
it honours ``HTTP_PROXY`` and ``NO_PROXY``.
"""

import json
import os
import sys
import urllib.error
import urllib.request

MODEL = "gpt-4o-mini"


def ask(url: str, text: str) -> str:
    body = {
        "model": os.environ.get("TOY_MODEL", MODEL),
        "messages": [{"role": "user", "content": text}],
        "seed": 7,
    }
    request = urllib.request.Request(
        url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer " + os.environ.get("OPENAI_API_KEY", ""),
        },
        method="POST",
    )
    proxies = None if os.environ.get("TOY_ENV_PROXIES") else {}
    opener = urllib.request.build_opener(urllib.request.ProxyHandler(proxies))
    with opener.open(request, timeout=30) as response:
        return json.load(response)["choices"][0]["message"]["content"]


def main() -> None:
    request = json.load(sys.stdin)
    text = request["inputs"]["input"]
    answer = "nothing asked"
    try:
        for _ in range(int(os.environ.get("TOY_CALLS", "1"))):
            answer = ask(os.environ["OPENAI_BASE_URL"], text)
    except urllib.error.HTTPError as exc:
        if os.environ.get("TOY_SWALLOW"):
            answer = "sorry"
        else:
            print(exc.read().decode("utf-8", "replace"), file=sys.stderr)
            sys.exit(1)
    output = {"response": answer + os.environ.get("TOY_SUFFIX", "")}
    if os.environ.get("TOY_TOOL"):
        output["tool_calls"] = [{"name": "lookup_order", "arguments": {"order": 7}}]
    json.dump(output, sys.stdout)


if __name__ == "__main__":
    main()
