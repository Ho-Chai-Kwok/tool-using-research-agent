"""Chooses the LLM provider from environment variables, using the mock when no key is set."""

from collections.abc import Mapping
from dataclasses import dataclass, field

API_KEY_VARS = {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}


@dataclass(frozen=True)
class LLMSettings:
    provider: str
    # Left out of the repr so that logging the settings cannot leak the key.
    api_key: str | None = field(default=None, repr=False)
    model: str | None = None


def load_llm_settings(env: Mapping[str, str]) -> LLMSettings:
    """Use LLM_PROVIDER if set, otherwise the one provider that has an API key."""
    keys = {name: env[var] for name, var in API_KEY_VARS.items() if env.get(var)}
    provider = env.get("LLM_PROVIDER")
    if not provider:
        if len(keys) > 1:
            raise ValueError("Several API keys are set; choose one with LLM_PROVIDER")
        provider = next(iter(keys), "mock")

    if provider == "mock":
        return LLMSettings("mock")
    if provider not in API_KEY_VARS:
        raise ValueError(f"Unknown LLM_PROVIDER {provider!r}; use mock, openai or anthropic")
    if provider not in keys:
        raise ValueError(f"LLM_PROVIDER is {provider} but {API_KEY_VARS[provider]} is not set")
    # No default model: names change often and differ in price, so the choice stays explicit.
    model = env.get("LLM_MODEL")
    if not model:
        raise ValueError(f"Set LLM_MODEL to the {provider} model to use")
    return LLMSettings(provider, keys[provider], model)
