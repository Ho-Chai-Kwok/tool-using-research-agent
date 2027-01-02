import pytest

from research_agent.agent import run_agent
from research_agent.calculator import CALCULATOR, CalculatorArgs
from research_agent.llm import LLMResponse, Message, MockLLMClient, ToolCall
from research_agent.tools import Tool, ToolRegistry

REGISTRY = ToolRegistry([CALCULATOR])
SUM = ToolCall("call_1", "calculator", {"expression": "2 + 3"})
PRODUCT = ToolCall("call_2", "calculator", {"expression": "2 * 3"})


def test_tool_results_reach_the_model_before_it_answers() -> None:
    client = MockLLMClient(
        [LLMResponse("Let me check.", tool_calls=(SUM, PRODUCT)), LLMResponse("5 and 6")]
    )

    run = run_agent("Sum and product of 2 and 3?", client, REGISTRY)

    assert run.answer == "5 and 6"
    assert client.calls[1] == (
        Message("user", "Sum and product of 2 and 3?"),
        Message("assistant", "Let me check.", tool_calls=(SUM, PRODUCT)),
        Message("tool", "5", tool_call_id="call_1"),
        Message("tool", "6", tool_call_id="call_2"),
    )
    assert run.messages == (*client.calls[1], Message("assistant", "5 and 6"))
    assert client.offered_tools == [REGISTRY.specs, REGISTRY.specs]


def test_stops_without_an_answer_at_the_step_limit() -> None:
    client = MockLLMClient([LLMResponse(tool_calls=(SUM,))] * 3)

    run = run_agent("Loop forever", client, REGISTRY, max_steps=2)

    assert run.answer is None
    assert len(client.calls) == 2


def test_step_limit_must_allow_one_model_call() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        run_agent("Hi", MockLLMClient([]), REGISTRY, max_steps=0)


@pytest.mark.parametrize(
    ("name", "arguments", "expected"),
    [
        ("search", {}, "Error: unknown tool 'search'; available tools: calculator"),
        (
            "calculator",
            {},
            "Error: invalid arguments for calculator: expression: Field required",
        ),
        ("calculator", {"expression": "1 / 0"}, "Error: division by zero"),
    ],
)
def test_tool_errors_go_back_to_the_model(
    name: str, arguments: dict[str, str], expected: str
) -> None:
    bad_call = ToolCall("call_0", name, arguments)
    client = MockLLMClient([LLMResponse(tool_calls=(bad_call, SUM)), LLMResponse("5")])

    run = run_agent("What is 2 + 3?", client, REGISTRY)

    assert run.answer == "5"
    # The valid call in the same turn still runs.
    assert client.calls[1][-2:] == (
        Message("tool", expected, tool_call_id="call_0"),
        Message("tool", "5", tool_call_id="call_1"),
    )


def test_a_bug_in_a_tool_ends_the_run() -> None:
    def broken(_: CalculatorArgs) -> str:
        raise TypeError("bug")

    registry = ToolRegistry([Tool("broken", "Always fails.", CalculatorArgs, broken)])
    call = ToolCall("call_1", "broken", {"expression": "1"})
    client = MockLLMClient([LLMResponse(tool_calls=(call,))])

    with pytest.raises(TypeError, match="bug"):
        run_agent("Hi", client, registry)
