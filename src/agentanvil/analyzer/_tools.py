"""The tools an agent's code declares: ``@tool`` functions, ``Tool(...)`` and schemas as dicts."""

from __future__ import annotations

import ast
from typing import Any

from pydantic import ValidationError

from agentanvil.analyzer.profile import Tool

JSON_TYPES = {"str": "string", "int": "integer", "float": "number", "bool": "boolean"}
JSON_TYPES |= {"list": "array", "dict": "object"}
# Positional parameters of the calls that declare a tool, as their signatures list them.
LAYOUTS = {
    "Tool": ("name", "func", "description"),
    "from_function": ("func", "coroutine", "name", "description"),
}


def extract_tools(tree: ast.AST, source: str) -> list[Tool]:
    """``@tool`` functions, ``Tool(...)`` objects and function-calling schemas written as dicts."""
    found: list[Tool | None] = []
    nested: set[int] = set()  # the "function" dict inside a schema already counted
    methods = _methods(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            for decorator in node.decorator_list:
                if _called(decorator) == "tool":
                    found.append(_function_tool(node, decorator, source, id(node) in methods))
        elif isinstance(node, ast.Call) and (layout := _layout(node)):
            found.append(_call_tool(node, layout, source))
        elif isinstance(node, ast.Dict) and id(node) not in nested:
            found.append(_schema_tool(node, source, nested))
    return sorted((t for t in found if t is not None), key=lambda t: t.source_line)


def _methods(tree: ast.AST) -> set[int]:
    """The functions defined in a class body that take the instance or class first."""
    return {
        id(f)
        for c in ast.walk(tree)
        if isinstance(c, ast.ClassDef)
        for f in c.body
        if isinstance(f, ast.FunctionDef | ast.AsyncFunctionDef)
        and "staticmethod" not in {_called(d) for d in f.decorator_list}
    }


def _tool(**fields: Any) -> Tool:
    """A `Tool`, without ``parameters`` if they are not a JSON Schema it can hold."""
    try:
        return Tool(**fields)
    except ValidationError:
        fields["parameters"] = None
        return Tool(**fields)


def _called(node: ast.expr) -> str | None:
    """The last name ``node`` calls or names: ``tool`` for ``@tool`` and ``@x.tool(...)``."""
    target = node.func if isinstance(node, ast.Call) else node
    if isinstance(target, ast.Name):
        return target.id
    return target.attr if isinstance(target, ast.Attribute) else None


def _function_tool(
    func: ast.FunctionDef | ast.AsyncFunctionDef, decorator: ast.expr, source: str, method: bool
) -> Tool | None:
    named = (
        text_of(decorator.args[0]) if isinstance(decorator, ast.Call) and decorator.args else None
    )
    return _tool(
        source_file=source,
        source_line=func.lineno,
        name=named or func.name,
        description=ast.get_docstring(func),
        parameters=_schema(func.args, method),
    )


def _schema(args: ast.arguments, method: bool) -> dict[str, Any]:
    positional = [*args.posonlyargs, *args.args]
    defaults = [None] * (len(positional) - len(args.defaults)) + list(args.defaults)
    pairs = list(zip(positional, defaults, strict=True)) + list(
        zip(args.kwonlyargs, args.kw_defaults, strict=True)
    )
    properties: dict[str, Any] = {}
    required: list[str] = []
    for arg, default in pairs[1:] if method and positional else pairs:
        annotation = arg.annotation
        base = annotation.value if isinstance(annotation, ast.Subscript) else annotation
        kind = JSON_TYPES.get(base.id) if isinstance(base, ast.Name) else None
        properties[arg.arg] = {"type": kind} if kind else {}
        if default is None:
            required.append(arg.arg)
    return {"type": "object", "properties": properties, "required": required}


def _layout(call: ast.Call) -> tuple[str, ...] | None:
    func = call.func
    if isinstance(func, ast.Attribute) and func.attr == "from_function":
        factory = isinstance(func.value, ast.Name) and func.value.id == "StructuredTool"
        return LAYOUTS["from_function"] if factory else None
    return LAYOUTS["Tool"] if _called(call) == "Tool" else None


def _call_tool(call: ast.Call, layout: tuple[str, ...], source: str) -> Tool | None:
    bound = dict(zip(layout, call.args, strict=False))
    bound |= {k.arg: k.value for k in call.keywords if k.arg in layout}
    runs = [bound.get("func"), bound.get("coroutine")]
    func = next((f for f in runs if isinstance(f, ast.Name | ast.Attribute)), None)
    name = text_of(bound.get("name")) or (_called(func) if func is not None else None)
    if name is None:
        return None
    description = text_of(bound.get("description"))
    return _tool(source_file=source, source_line=call.lineno, name=name, description=description)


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
    return _tool(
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
