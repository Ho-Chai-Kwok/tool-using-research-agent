import pytest

from research_agent.config import LLMSettings
from research_agent.factory import MOCK_REPLY, create_llm_client
from research_agent.llm import LLMResponse, Message


def test_mock_client_answers_every_call() -> None:
    client = create_llm_client(LLMSettings("mock"))
    for _ in range(3):
        assert client.complete([Message("user", "Hi")]) == LLMResponse(text=MOCK_REPLY)


def test_anthropic_client_gets_the_key_and_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "research_agent.anthropic_client.AnthropicClient", lambda sdk, model: (sdk.api_key, model)
    )
    assert create_llm_client(LLMSettings("anthropic", "a", "m")) == ("a", "m")


def test_openai_is_rejected_until_its_client_exists() -> None:
    with pytest.raises(ValueError, match="No client for provider 'openai'"):
        create_llm_client(LLMSettings("openai", "o", "m"))
