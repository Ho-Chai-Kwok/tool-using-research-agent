"""LLMClient backed by the Anthropic Messages API (needs the "anthropic" extra)."""

from collections.abc import Sequence
from typing import cast

import anthropic
from anthropic.types import MessageParam

from research_agent.llm import LLMResponse, Message, ToolSpec


class AnthropicClient:
    """Text only for now: offering tools is an error until tool calls are supported."""

    def __init__(self, client: anthropic.Anthropic, model: str) -> None:
        self._client = client
        self._model = model

    def complete(self, messages: Sequence[Message], tools: Sequence[ToolSpec] = ()) -> LLMResponse:
        # Dropping tools or their results silently would leave the model guessing.
        if tools or any(m.tool_calls or m.role == "tool" for m in messages):
            raise NotImplementedError("AnthropicClient does not support tools yet")
        # The system prompt is a separate parameter in this API, not a message.
        system = "\n\n".join(m.content for m in messages if m.role == "system")
        turns = [{"role": m.role, "content": m.content} for m in messages if m.role != "system"]
        reply = self._client.messages.create(
            model=self._model,
            max_tokens=16000,
            system=system or anthropic.omit,
            messages=cast(list[MessageParam], turns),
        )
        # A refusal or a cut-off reply still arrives as HTTP 200, so check for it here.
        if reply.stop_reason != "end_turn":
            raise RuntimeError(f"Anthropic reply is incomplete: {reply.stop_reason}")
        return LLMResponse(text="".join(b.text for b in reply.content if b.type == "text"))
