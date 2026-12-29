"""Typed tools: each one describes its arguments with a pydantic model."""

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel

from research_agent.llm import ToolCall, ToolSpec


@dataclass(frozen=True)
class Tool[ArgsT: BaseModel]:
    """A function the model may call, with the argument model that guards it."""

    name: str
    description: str
    args_model: type[ArgsT]
    func: Callable[[ArgsT], str]

    @property
    def input_schema(self) -> dict[str, Any]:
        """JSON Schema of the arguments, in the form LLM providers expect."""
        return self.args_model.model_json_schema()

    def run(self, arguments: Mapping[str, Any]) -> str:
        """Validate the model's raw arguments, then call the function with the typed result."""
        # The ValidationError is not caught here: the agent loop decides how to report it.
        return self.func(self.args_model.model_validate(dict(arguments)))


class UnknownToolError(LookupError):
    """The model asked for a tool that is not registered."""


class ToolRegistry:
    """The set of tools offered to the model, looked up by their unique names."""

    def __init__(self, tools: Iterable[Tool[Any]] = ()) -> None:
        self._tools: dict[str, Tool[Any]] = {}
        for tool in tools:
            self.register(tool)

    @property
    def tools(self) -> tuple[Tool[Any], ...]:
        """All tools in registration order, so prompts built from them are stable."""
        return tuple(self._tools.values())

    @property
    def specs(self) -> tuple[ToolSpec, ...]:
        """Descriptions of all tools, ready to pass to an LLM client."""
        return tuple(ToolSpec(t.name, t.description, t.input_schema) for t in self.tools)

    def register(self, tool: Tool[Any]) -> None:
        # Replacing a tool silently would change what the agent does, so refuse instead.
        if tool.name in self._tools:
            raise ValueError(f"a tool named {tool.name!r} is already registered")
        self._tools[tool.name] = tool

    def run(self, call: ToolCall) -> str:
        """Run the tool named by the model's call with the call's arguments."""
        tool = self._tools.get(call.name)
        if tool is None:
            known = ", ".join(self._tools) or "none"
            raise UnknownToolError(f"unknown tool {call.name!r}; available tools: {known}")
        return tool.run(call.arguments)
