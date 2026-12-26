import pytest

from research_agent.config import LLMSettings, load_llm_settings


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({}, LLMSettings("mock")),
        ({"LLM_PROVIDER": "", "OPENAI_API_KEY": ""}, LLMSettings("mock")),
        ({"ANTHROPIC_API_KEY": "a", "LLM_MODEL": "m"}, LLMSettings("anthropic", "a", "m")),
        ({"LLM_PROVIDER": "mock", "OPENAI_API_KEY": "o"}, LLMSettings("mock")),
        (
            {
                "LLM_PROVIDER": "openai",
                "LLM_MODEL": "m",
                "OPENAI_API_KEY": "o",
                "ANTHROPIC_API_KEY": "a",
            },
            LLMSettings("openai", "o", "m"),
        ),
    ],
)
def test_provider_selection(env: dict[str, str], expected: LLMSettings) -> None:
    assert load_llm_settings(env) == expected


@pytest.mark.parametrize(
    ("env", "message"),
    [
        ({"OPENAI_API_KEY": "o", "ANTHROPIC_API_KEY": "a"}, "Several API keys"),
        ({"LLM_PROVIDER": "other"}, "Unknown LLM_PROVIDER"),
        ({"LLM_PROVIDER": "openai"}, "OPENAI_API_KEY is not set"),
        ({"OPENAI_API_KEY": "o"}, "Set LLM_MODEL"),
    ],
)
def test_invalid_settings_are_rejected(env: dict[str, str], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        load_llm_settings(env)


def test_repr_hides_the_api_key() -> None:
    assert "secret" not in repr(LLMSettings("openai", "secret"))
