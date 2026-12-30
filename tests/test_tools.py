from typing import Any

import pytest
from pydantic import BaseModel, Field, ValidationError

from research_agent.llm import LLMResponse, Message, MockLLMClient, ToolCall, ToolSpec
from research_agent.tools import Tool, ToolRegistry, UnknownToolError


class RepeatArgs(BaseModel):
    text: str = Field(description="Text to repeat")
    times: int = Field(default=2, ge=1)


REPEAT = Tool("repeat", "Repeat a text.", RepeatArgs, lambda args: args.text * args.times)


def test_input_schema_describes_the_arguments() -> None:
    schema = REPEAT.input_schema
    assert schema["type"] == "object"
    assert schema["required"] == ["text"]
    assert schema["properties"]["text"]["description"] == "Text to repeat"


def test_run_passes_validated_arguments_to_the_function() -> None:
    assert REPEAT.run({"text": "ab"}) == "abab"
    assert REPEAT.run({"text": "ab", "times": 3}) == "ababab"


@pytest.mark.parametrize("arguments", [{}, {"text": "ab", "times": 0}, {"text": ["ab"]}])
def test_invalid_arguments_never_reach_the_function(arguments: dict[str, Any]) -> None:
    calls: list[RepeatArgs] = []
    tool = Tool("spy", "Record calls.", RepeatArgs, lambda args: calls.append(args) or "")

    with pytest.raises(ValidationError):
        tool.run(arguments)
    assert calls == []


def test_registry_runs_the_tool_named_in_the_call() -> None:
    shout = Tool("shout", "Upper-case a text.", RepeatArgs, lambda args: args.text.upper())
    registry = ToolRegistry([REPEAT, shout])

    assert registry.tools == (REPEAT, shout)
    assert registry.run(ToolCall("call_1", "shout", {"text": "ab"})) == "AB"


def test_registry_specs_can_be_offered_to_an_llm_client() -> None:
    registry = ToolRegistry([REPEAT])
    client = MockLLMClient([LLMResponse(text="ok"), LLMResponse(text="ok")])
    messages = [Message("user", "Repeat ab")]

    client.complete(messages, registry.specs)
    client.complete(messages)

    expected = ToolSpec("repeat", "Repeat a text.", REPEAT.input_schema)
    assert client.offered_tools == [(expected,), ()]


def test_registry_rejects_duplicate_names() -> None:
    registry = ToolRegistry([REPEAT])
    with pytest.raises(ValueError, match="'repeat' is already registered"):
        registry.register(REPEAT)


def test_unknown_tool_error_lists_the_available_tools() -> None:
    with pytest.raises(UnknownToolError, match="'search'; available tools: repeat"):
        ToolRegistry([REPEAT]).run(ToolCall("call_1", "search", {}))
