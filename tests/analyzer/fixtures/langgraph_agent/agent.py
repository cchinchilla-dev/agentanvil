"""A LangGraph agent, which also imports LangChain. The analyzer tests read it; nothing runs it."""

from langchain_core.messages import SystemMessage
from langgraph.graph import END, StateGraph

WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "The weather in a city.",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
    },
}


class Planner:
    system_prompt = "Plan the steps to answer {question}, one per line."

    def run(self, graph: StateGraph) -> None:
        graph.add_node("plan", lambda state: SystemMessage(self.system_prompt))
        graph.add_edge("plan", END)
