# Analyzer — what an agent's code declares

`agentanvil.analyzer.analyze_agent` reads an agent's Python files and returns an
`AgentProfile`: the framework it is built with, its prompts, its tools and its
entry point. It parses the code with `ast` and never imports or runs it, so it is
safe on code you do not trust and needs none of the agent's dependencies.

```python
from agentanvil.analyzer import analyze_agent

profile = analyze_agent("path/to/agent")  # a directory or a single .py file
print(profile.framework, [p.name for p in profile.prompts], [t.name for t in profile.tools])
```

## Framework

From the packages the code imports, anywhere in a file. When several match, the
first in this table wins, so an agent built on LangGraph, which imports LangChain
too, is LangGraph.

| `framework` | Packages |
|---|---|
| `dspy` | `dspy` |
| `autogen` | `autogen`, `pyautogen`, `autogen_agentchat`, `autogen_core` |
| `crewai` | `crewai` |
| `langgraph` | `langgraph` |
| `langchain` | `langchain`, `langchain_core`, `langchain_community`, `langchain_openai` |
| `raw` | none of the above |

## Prompts

- `PromptTemplate(...)`, `PromptTemplate.from_template(...)` and
  `ChatPromptTemplate.from_template(...)` with a literal template.
- Text constants named `*_prompt`, `*_template` or `*_instructions`, in any case,
  and attributes named `system_prompt`, `instruction` or `instructions`.

Each prompt has its file, line and name, and the `{fields}` of the template in
`template_vars`. An f-string is built when the code runs, so it is left out.

## Tools

- Functions decorated with `@tool` or `@tool("name")`. The docstring is the
  description, and `parameters` is a JSON Schema from the argument annotations:
  `str`, `int`, `float`, `bool`, `list` and `dict` get a type, other annotations
  an empty schema, and arguments without a default are required.
- `Tool(name=..., func=..., description=...)` and
  `StructuredTool.from_function(...)`, without parameters.
- Function-calling schemas written as dicts, either
  `{"type": "function", "function": {...}}` or `{"name": ..., "parameters": ...}`.

## Entry point

`file.py:main` for the first file, in path order, that defines `main` and runs it
under `if __name__ == "__main__":`.

## What it skips

- Folders that hold dependencies or caches: hidden ones such as `.venv`, and
  `venv`, `site-packages`, `node_modules` and `__pycache__`.
- Symbolic links, so the walk stays inside the agent's folder.
- Files that are not valid UTF-8 Python.

File paths in the profile are relative to the analyzed folder, with `/`, so the
same agent gives the same profile on any machine. A path that does not exist
raises `AnalyzerError`.
