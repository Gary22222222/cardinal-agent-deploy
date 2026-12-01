"""Register tools and validate arguments before execution."""

from copy import deepcopy

import jsonschema

from cs329z_hw1.types import ToolResult, ToolSpec


class ToolRegistry:
    def __init__(self, tools: list[ToolSpec]) -> None:
        self._ordered_tools = tuple(tools)
        self._tools = {tool.name: tool for tool in self._ordered_tools}

    def schemas(self) -> list[dict]:
        """Expose the model-facing schemas in registration order."""
        return [
            {
                "name": tool.name,
                "description": tool.description,
                "parameters": deepcopy(tool.parameters),
            }
            for tool in self._ordered_tools
        ]

    def validate(self, name: str, args: dict) -> ToolResult | None:
        """Report an invalid call without invoking the registered function."""
        tool = self._tools.get(name) if isinstance(name, str) else None
        if tool is None:
            return ToolResult("unknown_tool", f"Unknown tool: {name!r}")
        if not isinstance(args, dict) or any(not isinstance(key, str) for key in args):
            return ToolResult("invalid_args", "Tool arguments must be an object with string keys.")

        try:
            jsonschema.validate(instance=args, schema=tool.parameters)
        except jsonschema.ValidationError as exc:
            return ToolResult("invalid_args", f"Invalid arguments for {name!r}: {exc.message}")
        except Exception as exc:
            return ToolResult("invalid_args", f"Could not validate arguments for {name!r}: {exc}")
        return None

    def execute(self, name: str, args: dict) -> ToolResult:
        """Validate and run a tool once, returning a status and string content."""
        rejection = self.validate(name, args)
        if rejection is not None:
            return rejection

        try:
            content = str(self._tools[name].fn(**args))
        except Exception as exc:
            return ToolResult("tool_error", f"{type(exc).__name__}: {exc}")
        return ToolResult("ok", content)

    def requires_approval(self, name: str) -> bool:
        return not self._tools[name].read_only
