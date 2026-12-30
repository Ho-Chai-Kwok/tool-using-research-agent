"""The agent loop: ask the model, run the tools it requests, and repeat until it answers."""

from dataclasses import dataclass

from research_agent.llm import LLMClient, Message
from research_agent.tools import ToolRegistry


@dataclass(frozen=True)
class AgentRun:
    """The outcome of one question, with the full history that led to it."""

    answer: str | None  # None when the step limit was reached first.
    messages: tuple[Message, ...]


def run_agent(
    question: str, client: LLMClient, registry: ToolRegistry, max_steps: int = 5
) -> AgentRun:
    """Answer the question in at most `max_steps` model calls."""
    if max_steps < 1:
        raise ValueError("max_steps must be at least 1")
    messages = [Message("user", question)]
    for _ in range(max_steps):
        response = client.complete(messages, registry.specs)
        messages.append(Message("assistant", response.text, tool_calls=response.tool_calls))
        # Text next to tool calls is the model thinking aloud, not its answer.
        if not response.tool_calls:
            return AgentRun(response.text, tuple(messages))
        for call in response.tool_calls:
            messages.append(Message("tool", registry.run(call), tool_call_id=call.id))
    return AgentRun(None, tuple(messages))
