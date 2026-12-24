"""Provider-agnostic LLM client interface, with a scripted mock for tests and CI."""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol


@dataclass(frozen=True)
class Message:
    role: Literal["system", "user", "assistant"]
    content: str


@dataclass(frozen=True)
class ToolCall:
    """A model's request to run a tool; the arguments are not validated yet."""

    name: str
    arguments: Mapping[str, Any]


@dataclass(frozen=True)
class LLMResponse:
    """One model turn: text, tool calls, or both."""

    text: str = ""
    tool_calls: tuple[ToolCall, ...] = ()


class LLMClient(Protocol):
    def complete(self, messages: Sequence[Message]) -> LLMResponse: ...


@dataclass
class MockLLMClient:
    """Returns scripted responses in order and records the messages of every call."""

    responses: Iterable[LLMResponse]
    calls: list[tuple[Message, ...]] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        self._remaining = iter(self.responses)

    def complete(self, messages: Sequence[Message]) -> LLMResponse:
        # Copy the messages, because the caller may keep appending to the same list.
        self.calls.append(tuple(messages))
        try:
            return next(self._remaining)
        except StopIteration:
            raise RuntimeError("MockLLMClient has no scripted responses left") from None
