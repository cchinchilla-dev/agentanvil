# Analyzer — what an agent's code declares

`agentanvil.analyzer.analyze_agent` reads an agent's Python files and Jinja
templates and returns an `AgentProfile`: the framework it is built with, its
prompts, its tools and its entry point. It parses the code with `ast` and the
templates with Jinja's parser, and never imports, runs or renders them, so it is
safe on code you do not trust and needs none of the agent's dependencies.

```python
from agentanvil.analyzer import analyze_agent

profile = analyze_agent("path/to/agent")  # a directory, a .py file or a template
print(profile.framework, [p.name for p in profile.prompts], [t.name for t in profile.tools])
```

From the command line, `agentanvil analyze path/to/agent` prints the profile as
JSON.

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
  and attributes named `system_prompt`, `instruction` or `instructions`. In a
  chained assignment such as `alias = system_prompt = "..."`, the name that
  qualifies is kept.
- Jinja template files, `*.j2`, `*.jinja` and `*.jinja2`, each a prompt named
  after the file.

Each prompt has its file, line and name, and in `template_vars` the fields the
template needs: `{fields}` in Python's format syntax, those nested in a format
spec such as `{amount:{width}f}` included, or, for template files and
`template_format="jinja2"`, the variables Jinja finds undeclared, sorted. An
f-string is built when the code runs, so it is left out.

## Tools

- Functions decorated with `@tool` or `@tool("name")`. The docstring is the
  description, and `parameters` is a JSON Schema from the argument annotations:
  `str`, `int`, `float`, `bool`, `list` and `dict` get a type, other annotations
  an empty schema, and arguments without a default are required. A method's
  first argument, the instance or the class, is left out; a function outside a
  class or a static method keeps all of its arguments.
- `Tool(...)` and `StructuredTool.from_function(...)`, with their arguments read
  by keyword or by position as each signature orders them, and without
  parameters. With no name, the tool is named after its function or coroutine.
- Function-calling schemas written as dicts, either
  `{"type": "function", "function": {...}}` or `{"name": ..., "parameters": ...}`.
  Parameters that are not a JSON object with text keys are dropped, and the tool
  is kept without them.

## Entry point

`file.py:main` for the first file, by relative path, that defines `main`, as a
function or a coroutine, and uses it under `if __name__ == "__main__":`, written
either way round.

## What it skips

- Folders that hold dependencies or caches: hidden ones such as `.venv`, and
  `venv`, `site-packages`, `node_modules` and `__pycache__`.
- Symbolic links, so the walk stays inside the agent's folder.
- Files that are not valid UTF-8, with or without a byte-order mark, and Python
  files that do not parse. A template that does not parse is kept as a prompt
  with no `template_vars`.

`source_file` in each prompt and tool is relative to the analyzed folder, with
`/`, so it is the same on any machine; `agent_path` is the path as given. A path
that does not exist, or that is itself a symbolic link, raises `AnalyzerError`.
