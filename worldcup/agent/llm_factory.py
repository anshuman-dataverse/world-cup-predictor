"""Single source of truth for LLM construction.

Default provider is OpenAI per design. If only ANTHROPIC_API_KEY is present we
silently use Anthropic. If neither is present we raise — callers should check
``has_any_llm_key()`` first if they need to handle the no-key case gracefully.
"""
from __future__ import annotations

from langchain_core.language_models import BaseChatModel

from worldcup.agent.cache import install_llm_cache
from worldcup.config import (
    ANTHROPIC_MODEL,
    LLM_PROVIDER,
    LLM_TEMPERATURE,
    OPENAI_MODEL,
    has_anthropic_key,
    has_openai_key,
)


class NoLLMKeyError(RuntimeError):
    """Raised when no API key is configured for any supported provider."""


def has_any_llm_key() -> bool:
    return has_openai_key() or has_anthropic_key()


def resolve_provider() -> str:
    """Pick a provider given env state. Prefers the configured default if its key exists."""
    if LLM_PROVIDER == "openai" and has_openai_key():
        return "openai"
    if LLM_PROVIDER == "anthropic" and has_anthropic_key():
        return "anthropic"
    # Fall back to whichever key is present.
    if has_openai_key():
        return "openai"
    if has_anthropic_key():
        return "anthropic"
    raise NoLLMKeyError(
        "No LLM key found. Set OPENAI_API_KEY or ANTHROPIC_API_KEY in your environment."
    )


def make_llm(*, temperature: float | None = None, model: str | None = None) -> BaseChatModel:
    """Construct a LangChain chat model with caching wired up."""
    install_llm_cache()
    provider = resolve_provider()
    t = LLM_TEMPERATURE if temperature is None else temperature

    if provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=model or OPENAI_MODEL, temperature=t)

    from langchain_anthropic import ChatAnthropic
    return ChatAnthropic(model=model or ANTHROPIC_MODEL, temperature=t)


__all__ = ["make_llm", "has_any_llm_key", "resolve_provider", "NoLLMKeyError"]
