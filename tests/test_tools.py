from typing import Any

import pytest
from pydantic import BaseModel, Field, ValidationError

from research_agent.tools import Tool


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
