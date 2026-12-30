import pytest

from research_agent.llm import LLMClient, LLMResponse, Message, MockLLMClient, ToolCall


def test_mock_returns_responses_in_order_and_records_messages() -> None:
    lookup = LLMResponse(tool_calls=(ToolCall("call_1", "calculator", {"expression": "6 * 7"}),))
    answer = LLMResponse(text="42")
    mock = MockLLMClient([lookup, answer])
    client: LLMClient = mock
    messages = [Message("user", "What is 6 times 7?")]

    assert client.complete(messages) == lookup
    messages.append(Message("assistant", "", tool_calls=lookup.tool_calls))
    messages.append(Message("tool", "42", tool_call_id=lookup.tool_calls[0].id))
    assert client.complete(messages) == answer
    assert [len(call) for call in mock.calls] == [1, 3]


def test_only_assistant_messages_can_contain_tool_calls() -> None:
    with pytest.raises(ValueError, match="user message cannot contain tool calls"):
        Message("user", "Hi", tool_calls=(ToolCall("call_1", "calculator", {}),))


def test_tool_call_id_belongs_to_tool_messages_only() -> None:
    with pytest.raises(ValueError, match="need a tool_call_id"):
        Message("tool", "42")
    with pytest.raises(ValueError, match="need a tool_call_id"):
        Message("user", "42", tool_call_id="call_1")


def test_mock_fails_clearly_when_script_runs_out() -> None:
    with pytest.raises(RuntimeError, match="no scripted responses left"):
        MockLLMClient([]).complete([])
