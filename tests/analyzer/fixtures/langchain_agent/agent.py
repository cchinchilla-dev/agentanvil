"""A small LangChain support agent. The analyzer tests read it; nothing imports or runs it."""

from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.tools import StructuredTool, Tool, tool

SYSTEM_PROMPT = """You are a support agent for an online shop.
Answer in {language} and never share internal notes."""

summary_template = PromptTemplate.from_template("Summarise order {order_id} for {customer}.")
answer = ChatPromptTemplate.from_template("Answer the question: {question}")


@tool
def lookup_order(order_id: str, include_items: bool = False) -> dict:
    """Look an order up by its id."""
    return {"id": order_id, "items": [] if include_items else None}


@tool("refund_order")
def refund(order_id: str, amount: float) -> str:
    """Refund part or all of an order."""
    return f"refunded {amount} on {order_id}"


def _escalate(reason: str) -> str:
    return reason


def _notify(customer: str) -> str:
    return customer


escalate = Tool(name="escalate", func=_escalate, description="Hand the case to a person.")
notify = StructuredTool.from_function(func=_notify, description="Send the customer a message.")


def main() -> None:
    print(SYSTEM_PROMPT, summary_template, answer, lookup_order, refund, escalate, notify)


if __name__ == "__main__":
    main()
