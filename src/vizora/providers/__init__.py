"""LLM provider registry and factory for Vizora."""

from __future__ import annotations

from vizora.config import VizoraConfig
from vizora.exceptions import ConfigurationError
from vizora.providers.base import BaseLLMProvider
from vizora.providers.google import GoogleGeminiProvider

PROVIDER_REGISTRY: dict[str, type[BaseLLMProvider]] = {
    "google": GoogleGeminiProvider,
}


def create_provider(config: VizoraConfig) -> BaseLLMProvider:
    """Instantiate the configured LLM provider adapter."""
    provider_cls = PROVIDER_REGISTRY.get(config.provider)
    if provider_cls is None:
        supported = ", ".join(sorted(PROVIDER_REGISTRY))
        raise ConfigurationError(
            f"Unsupported provider '{config.provider}'. Supported providers: {supported}."
        )
    return provider_cls(model=config.model, api_key=config.api_key)


__all__ = [
    "BaseLLMProvider",
    "GoogleGeminiProvider",
    "PROVIDER_REGISTRY",
    "create_provider",
]
