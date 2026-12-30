"""Provider-agnostic LLM client interface, with a scripted mock for tests and CI."""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol


@dataclass(frozen=True)
class ToolCall:
    """A model's request to run a tool; the arguments are not validated yet."""

    id: str  # Set by the model's provider; the result must repeat it.
    name: str
    arguments: Mapping[str, Any]


@dataclass(frozen=True)
class Message:
    """One entry in the conversation; a "tool" message holds the result of one tool call."""

    role: Literal["system", "user", "assistant", "tool"]
    content: str
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: str | None = None

    def __post_init__(self) -> None:
        # Providers reject such histories too, but only after a request and less clearly.
        if self.tool_calls and self.role != "assistant":
            raise ValueError(f"a {self.role} message cannot contain tool calls")
        if (self.role == "tool") != bool(self.tool_call_id):
            raise ValueError("tool messages, and only they, need a tool_call_id")


@dataclass(frozen=True)
class ToolSpec:
    """What the model is told about a tool: enough to call it, but not how it runs."""

    name: str
    description: str
    input_schema: Mapping[str, Any]


@dataclass(frozen=True)
class LLMResponse:
    """One model turn: text, tool calls, or both."""

    text: str = ""
    tool_calls: tuple[ToolCall, ...] = ()


class LLMClient(Protocol):
    def complete(
        self, messages: Sequence[Message], tools: Sequence[ToolSpec] = ()
    ) -> LLMResponse: ...


@dataclass
class MockLLMClient:
    """Returns scripted responses in order and records what every call was given."""

    responses: Iterable[LLMResponse]
    calls: list[tuple[Message, ...]] = field(default_factory=list, init=False)
    offered_tools: list[tuple[ToolSpec, ...]] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        self._remaining = iter(self.responses)

    def complete(self, messages: Sequence[Message], tools: Sequence[ToolSpec] = ()) -> LLMResponse:
        # Copy the messages, because the caller may keep appending to the same list.
        self.calls.append(tuple(messages))
        self.offered_tools.append(tuple(tools))
        try:
            return next(self._remaining)
        except StopIteration:
            raise RuntimeError("MockLLMClient has no scripted responses left") from None
