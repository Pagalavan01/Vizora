"""Core Vizora client interface."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from vizora.config import DEFAULT_PROVIDER, VizoraConfig
from vizora.providers import BaseLLMProvider, create_provider


class Vizora:
    """Primary user-facing entry point for Vizora."""

    def __init__(
        self,
        provider: str = DEFAULT_PROVIDER,
        model: str | None = None,
        api_key: str | None = None,
        env_path: str | Path | None = None,
    ) -> None:
        """Initialize a Vizora client with explicit or environment configuration."""
        self._config = VizoraConfig.from_env(
            provider=provider,
            model=model,
            api_key=api_key,
            env_path=env_path,
        )
        self._provider: BaseLLMProvider = create_provider(self._config)

    @classmethod
    def from_env(
        cls,
        provider: str | None = None,
        model: str | None = None,
        env_path: str | Path | None = None,
    ) -> Vizora:
        """Initialize a Vizora client from `.env` and OS environment variables."""
        config = VizoraConfig.from_env(
            provider=provider,
            model=model,
            env_path=env_path,
        )
        instance = cls.__new__(cls)
        instance._config = config
        instance._provider = create_provider(config)
        return instance

    @property
    def provider_name(self) -> str:
        """Return the active LLM provider identifier."""
        return self._config.provider

    @property
    def model(self) -> str:
        """Return the configured model identifier."""
        return self._config.model

    def generate_text(self, prompt: str, **kwargs: Any) -> str:
        """Send a text prompt to the configured LLM provider and return clean text."""
        return self._provider.generate_text(prompt, **kwargs)

    def validate_connection(self) -> bool:
        """Verify connectivity and authentication with the active provider."""
        return self._provider.validate_connection()

    def __repr__(self) -> str:
        return f"Vizora(provider={self.provider_name!r}, model={self.model!r})"
