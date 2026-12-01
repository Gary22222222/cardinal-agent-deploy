"""Text framing for Anthropic-style tool names and JSON inputs."""

import json

from cs329z_hw1.types import ParsedResponse, ToolCall


_OPEN = "[[CALL]]"
_CLOSE = "[[/CALL]]"
_DECODER = json.JSONDecoder()


def render_tools(schemas: list[dict]) -> str:
    """Describe the available tools and the framing for a single call."""
    tools = [
        {
            "name": schema["name"],
            "description": schema["description"],
            "input_schema": schema["parameters"],
        }
        for schema in schemas
    ]
    return (
        "Available tools (JSON Schema):\n"
        + json.dumps(tools, ensure_ascii=False, indent=2)
        + "\n\nIf a tool is needed, emit exactly one call using these literal delimiters:\n"
        + _OPEN
        + '\n{"name":"tool_name","input":{"parameter":"value"}}\n'
        + _CLOSE
        + "\nUse exactly two top-level keys: name and input. Put every tool parameter "
        "inside input, alongside the other parameters. "
        "Use the exact tool and parameter names above, and match the JSON types. "
        "Use an empty input object for a tool with no arguments. "
        "Keep numbers and booleans as JSON numbers and booleans. "
        "For a tool turn, output only the call. Do not use Markdown fences or XML tags. "
        "Wait for the tool result before making another call. "
        "If you can answer without a tool, reply in plain text."
    )


def format_tool_call(text: str, call: ToolCall) -> str:
    """Serialize the call without modifying its input."""
    payload = json.dumps({"name": call.name, "input": call.args}, ensure_ascii=False)
    block = f"{_OPEN}\n{payload}\n{_CLOSE}"
    return f"{text.strip()}\n{block}" if text.strip() else block


def parse_response(text: str, *, allow_flat: bool = True) -> ParsedResponse:
    """Decode the JSON object before interpreting its closing marker."""
    before, marker, remainder = text.partition(_OPEN)
    if not marker:
        return ParsedResponse(text=text.strip())

    remainder = remainder.lstrip()
    try:
        payload, end = _DECODER.raw_decode(remainder)
    except (ValueError, RecursionError):
        return ParsedResponse(text=before.strip(), error="Tool call contains incomplete or invalid JSON.")

    after = remainder[end:].lstrip()
    # A complete JSON object at end of reply has an unambiguous boundary.
    if after:
        if not after.startswith(_CLOSE):
            return ParsedResponse(text=before.strip(), error="Tool call is missing its closing marker.")
        after = after[len(_CLOSE):]
    if _OPEN in after:
        return ParsedResponse(text=before.strip(), error="Only one tool call is allowed per reply.")

    prose = (before.rstrip() + "\n" + after.lstrip()).strip()
    if not isinstance(payload, dict):
        return ParsedResponse(text=prose, error="Tool call must be a JSON object.")
    name = payload.get("name")
    if not isinstance(name, str) or not name.strip():
        return ParsedResponse(text=prose, error="Tool name must be a non-empty string.")
    if "input" in payload:
        inputs = payload["input"]
        if set(payload) != {"name", "input"} or not isinstance(inputs, dict):
            return ParsedResponse(
                text=prose, error='Put all parameters inside the "input" object.'
            )
    else:
        if not allow_flat:
            return ParsedResponse(text=prose, error='Put all parameters inside the "input" object.')
        inputs = {key: value for key, value in payload.items() if key != "name"}
    return ParsedResponse(text=prose, tool_call=ToolCall(name, inputs))
