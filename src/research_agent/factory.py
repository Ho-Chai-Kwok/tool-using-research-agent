"""Builds the LLM client that the settings ask for."""

from itertools import repeat

from research_agent.config import LLMSettings
from research_agent.llm import LLMClient, LLMResponse, MockLLMClient

MOCK_REPLY = "Mock reply: set an API key and LLM_MODEL to use a real model."


def create_llm_client(settings: LLMSettings) -> LLMClient:
    if settings.provider == "mock":
        return MockLLMClient(repeat(LLMResponse(text=MOCK_REPLY)))
    if settings.provider == "anthropic" and settings.model:
        # Imported here because the SDK is an optional extra that the mock does not need.
        import anthropic

        from research_agent.anthropic_client import AnthropicClient

        return AnthropicClient(anthropic.Anthropic(api_key=settings.api_key), settings.model)
    raise ValueError(f"No client for provider {settings.provider!r}, model {settings.model!r}")
