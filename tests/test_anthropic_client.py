import json
from typing import Any

import anthropic
import httpx2
import pytest

from research_agent.anthropic_client import AnthropicClient
from research_agent.llm import LLMClient, LLMResponse, Message, ToolCall, ToolSpec


def make_client(stop_reason: str, requests: list[dict[str, Any]]) -> LLMClient:
    """Use the real SDK, but answer its HTTP requests locally with a canned reply."""

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(json.loads(request.content))
        content = [{"type": "text", "text": "Paris"}]
        reply = {"type": "message", "content": content, "stop_reason": stop_reason}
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
    assert requests[0]["messages"] == [{"role": "user", "content": "Capital of France?"}]


@pytest.mark.parametrize("stop_reason", ["max_tokens", "refusal"])
def test_incomplete_replies_are_rejected(stop_reason: str) -> None:
    with pytest.raises(RuntimeError, match=stop_reason):
        make_client(stop_reason, []).complete([Message("user", "Hi")])


def test_offering_tools_fails_before_any_request_is_sent() -> None:
    requests: list[dict[str, Any]] = []
    tool = ToolSpec("calculator", "Do arithmetic.", {"type": "object"})

    with pytest.raises(NotImplementedError, match="does not support tools yet"):
        make_client("end_turn", requests).complete([Message("user", "Hi")], [tool])
    assert requests == []


@pytest.mark.parametrize(
    "message",
    [
        Message("assistant", "", tool_calls=(ToolCall("call_1", "calculator", {}),)),
        Message("tool", "42", tool_call_id="call_1"),
    ],
)
def test_tool_history_fails_before_any_request_is_sent(message: Message) -> None:
    requests: list[dict[str, Any]] = []

    with pytest.raises(NotImplementedError, match="does not support tools yet"):
        make_client("end_turn", requests).complete([Message("user", "Hi"), message])
    assert requests == []
