import json
from collections.abc import Sequence
from typing import Any

import anthropic
import httpx2
import pytest

from research_agent.anthropic_client import AnthropicClient
from research_agent.llm import LLMClient, LLMResponse, Message, ToolCall, ToolSpec

TEXT_REPLY = ({"type": "text", "text": "Paris"},)


def make_client(
    stop_reason: str,
    requests: list[dict[str, Any]],
    content: Sequence[dict[str, Any]] = TEXT_REPLY,
) -> LLMClient:
    """Use the real SDK, but answer its HTTP requests locally with a canned reply."""

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(json.loads(request.content))
        reply = {"type": "message", "content": list(content), "stop_reason": stop_reason}
        return httpx2.Response(200, json=reply)

    http_client = anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handler))
    sdk = anthropic.Anthropic(api_key="test", http_client=http_client)
    return AnthropicClient(sdk, model="test-model")


def test_system_prompt_is_sent_separately_and_text_is_returned() -> None:
    requests: list[dict[str, Any]] = []
    messages = [Message("system", "Be brief."), Message("user", "Capital of France?")]

    assert make_client("end_turn", requests).complete(messages) == LLMResponse(text="Paris")
    assert requests[0]["model"] == "test-model"
    assert requests[0]["system"] == "Be brief."
    assert "tools" not in requests[0]
    assert requests[0]["messages"] == [{"role": "user", "content": "Capital of France?"}]


@pytest.mark.parametrize("stop_reason", ["max_tokens", "refusal"])
def test_incomplete_replies_are_rejected(stop_reason: str) -> None:
    with pytest.raises(RuntimeError, match=stop_reason):
        make_client(stop_reason, []).complete([Message("user", "Hi")])


def test_tools_are_offered_and_tool_calls_are_read() -> None:
    requests: list[dict[str, Any]] = []
    schema = {"type": "object", "properties": {"expression": {"type": "string"}}}
    arguments = {"expression": "6 * 7"}
    content = [
        {"type": "text", "text": "Let me work that out."},
        {"type": "tool_use", "id": "call_1", "name": "calculator", "input": arguments},
    ]

    client = make_client("tool_use", requests, content)
    response = client.complete(
        [Message("user", "What is 6 * 7?")], [ToolSpec("calculator", "Do arithmetic.", schema)]
    )

    assert requests[0]["tools"] == [
        {"name": "calculator", "description": "Do arithmetic.", "input_schema": schema}
    ]
    assert response == LLMResponse(
        "Let me work that out.", (ToolCall("call_1", "calculator", arguments),)
    )


@pytest.mark.parametrize(
    "message",
    [
        Message("assistant", "", tool_calls=(ToolCall("call_1", "calculator", {}),)),
        Message("tool", "42", tool_call_id="call_1"),
    ],
)
def test_tool_history_fails_before_any_request_is_sent(message: Message) -> None:
    requests: list[dict[str, Any]] = []

    with pytest.raises(NotImplementedError, match="cannot send tool history yet"):
        make_client("end_turn", requests).complete([Message("user", "Hi"), message])
    assert requests == []
