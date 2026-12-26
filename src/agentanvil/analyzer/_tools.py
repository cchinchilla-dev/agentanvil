"""The tools an agent's code declares: ``@tool`` functions, ``Tool(...)`` and schemas as dicts."""

from __future__ import annotations

import ast
from typing import Any

from agentanvil.analyzer.profile import Tool

JSON_TYPES = {"str": "string", "int": "integer", "float": "number", "bool": "boolean"}
JSON_TYPES |= {"list": "array", "dict": "object"}


def extract_tools(tree: ast.AST, source: str) -> list[Tool]:
    """``@tool`` functions, ``Tool(...)`` objects and function-calling schemas written as dicts."""
    found: list[Tool] = []
    nested: set[int] = set()  # the "function" dict inside a schema already counted
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            for decorator in node.decorator_list:
                if _called(decorator) == "tool":
                    found.append(_function_tool(node, decorator, source))
        elif isinstance(node, ast.Call) and _tool_call(node):
            if tool := _call_tool(node, source):
                found.append(tool)
        elif isinstance(node, ast.Dict) and id(node) not in nested:
            if tool := _schema_tool(node, source, nested):
                found.append(tool)
    return sorted(found, key=lambda t: t.source_line)


def _called(node: ast.expr) -> str | None:
    """The last name ``node`` calls or names: ``tool`` for ``@tool`` and ``@x.tool(...)``."""
    target = node.func if isinstance(node, ast.Call) else node
    if isinstance(target, ast.Name):
        return target.id
    return target.attr if isinstance(target, ast.Attribute) else None


def _function_tool(
    func: ast.FunctionDef | ast.AsyncFunctionDef, decorator: ast.expr, source: str
) -> Tool:
    named = (
        text_of(decorator.args[0]) if isinstance(decorator, ast.Call) and decorator.args else None
    )
    return Tool(
        source_file=source,
        source_line=func.lineno,
        name=named or func.name,
        description=ast.get_docstring(func),
        parameters=_schema(func.args),
    )


def _schema(args: ast.arguments) -> dict[str, Any]:
    positional = [*args.posonlyargs, *args.args]
    defaults = [None] * (len(positional) - len(args.defaults)) + list(args.defaults)
    pairs = list(zip(positional, defaults, strict=True)) + list(
        zip(args.kwonlyargs, args.kw_defaults, strict=True)
    )
    properties: dict[str, Any] = {}
    required: list[str] = []
    for arg, default in pairs:
        if arg.arg in {"self", "cls"}:
            continue
        annotation = arg.annotation
        base = annotation.value if isinstance(annotation, ast.Subscript) else annotation
        kind = JSON_TYPES.get(base.id) if isinstance(base, ast.Name) else None
        properties[arg.arg] = {"type": kind} if kind else {}
        if default is None:
            required.append(arg.arg)
    return {"type": "object", "properties": properties, "required": required}


def _tool_call(call: ast.Call) -> bool:
    func = call.func
    if isinstance(func, ast.Attribute) and func.attr == "from_function":
        return isinstance(func.value, ast.Name) and func.value.id == "StructuredTool"
    return _called(call) == "Tool"


def _call_tool(call: ast.Call, source: str) -> Tool | None:
    keywords = {k.arg: k.value for k in call.keywords if k.arg}
    name = text_of(keywords.get("name")) or (text_of(call.args[0]) if call.args else None)
    func = keywords.get("func") or (call.args[0] if _called(call) == "from_function" else None)
    if name is None and isinstance(func, ast.Name):
        name = func.id
    positional = call.args[2] if _called(call) == "Tool" and len(call.args) > 2 else None
    description = text_of(keywords.get("description")) or text_of(positional)
    if name is None:
        return None
    return Tool(source_file=source, source_line=call.lineno, name=name, description=description)


def _schema_tool(node: ast.Dict, source: str, nested: set[int]) -> Tool | None:
    try:
        value = ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError, RecursionError, MemoryError):
        return None
    spec = value.get("function") if value.get("type") == "function" else value
    if not isinstance(spec, dict) or not isinstance(spec.get("name"), str):
        return None
    if "parameters" not in spec and spec is value:
        return None
    if spec is not value:
        nested.update(
            id(v) for k, v in zip(node.keys, node.values, strict=True) if text_of(k) == "function"
        )
    parameters = spec.get("parameters")
    return Tool(
        source_file=source,
        source_line=node.lineno,
        name=spec["name"],
        description=spec.get("description") if isinstance(spec.get("description"), str) else None,
        parameters=parameters if isinstance(parameters, dict) else None,
    )


def text_of(node: ast.expr | None) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.strip():
        return node.value
    return None
