"""An agent on the provider's SDK alone. The analyzer tests read it; nothing runs it."""

import json
import sys

from openai import OpenAI

INSTRUCTIONS = "Classify the ticket as billing, shipping or other. Reply with one word."
greeting_prompt = f"Hello from {sys.platform}"  # built at run time, so not a prompt it can read

TOOLS = [
    {
        "name": "open_ticket",
        "description": "Open a ticket in the help desk.",
        "parameters": {"type": "object", "properties": {"title": {"type": "string"}}},
    }
]


def classify(ticket: str) -> str:
    client = OpenAI()
    reply = client.responses.create(model="gpt-4.1-mini", instructions=INSTRUCTIONS, input=ticket)
    return json.dumps({"label": reply.output_text, "greeting": greeting_prompt})
