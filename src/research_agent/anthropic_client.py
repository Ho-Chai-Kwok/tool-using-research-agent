"""LLMClient backed by the Anthropic Messages API (needs the "anthropic" extra)."""

from collections.abc import Sequence
from typing import cast

import anthropic
from anthropic.types import MessageParam, ToolParam

from research_agent.llm import LLMResponse, Message, ToolCall, ToolSpec


class AnthropicClient:
    """Offers tools and reads tool calls, but cannot send tool results back yet."""

    def __init__(self, client: anthropic.Anthropic, model: str) -> None:
        self._client = client
        self._model = model

    def complete(self, messages: Sequence[Message], tools: Sequence[ToolSpec] = ()) -> LLMResponse:
        # Dropping tool calls or results silently would leave the model guessing.
        if any(m.tool_calls or m.role == "tool" for m in messages):
            raise NotImplementedError("AnthropicClient cannot send tool history yet")
        # The system prompt is a separate parameter in this API, not a message.
        system = "\n\n".join(m.content for m in messages if m.role == "system")
        turns = [{"role": m.role, "content": m.content} for m in messages if m.role != "system"]
        tool_params = [
            ToolParam(name=t.name, description=t.description, input_schema=dict(t.input_schema))
            for t in tools
        ]
        reply = self._client.messages.create(
            model=self._model,
            max_tokens=16000,
            system=system or anthropic.omit,
            messages=cast(list[MessageParam], turns),
            tools=tool_params or anthropic.omit,
        )
        # A refusal or a cut-off reply still arrives as HTTP 200, so check for it here.
        if reply.stop_reason not in ("end_turn", "tool_use"):
            raise RuntimeError(f"Anthropic reply is incomplete: {reply.stop_reason}")
        return LLMResponse(
            text="".join(b.text for b in reply.content if b.type == "text"),
            tool_calls=tuple(
                ToolCall(b.id, b.name, b.input) for b in reply.content if b.type == "tool_use"
            ),
        )
