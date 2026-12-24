import pytest

from research_agent.llm import LLMClient, LLMResponse, Message, MockLLMClient, ToolCall


def test_mock_returns_responses_in_order_and_records_messages() -> None:
    lookup = LLMResponse(tool_calls=(ToolCall("calculator", {"expression": "6 * 7"}),))
    answer = LLMResponse(text="42")
    mock = MockLLMClient([lookup, answer])
    client: LLMClient = mock
    messages = [Message("user", "What is 6 times 7?")]

    assert client.complete(messages) == lookup
    messages.append(Message("assistant", "Using the calculator."))
    assert client.complete(messages) == answer
    assert [len(call) for call in mock.calls] == [1, 2]


def test_mock_fails_clearly_when_script_runs_out() -> None:
    with pytest.raises(RuntimeError, match="no scripted responses left"):
        MockLLMClient([]).complete([])
