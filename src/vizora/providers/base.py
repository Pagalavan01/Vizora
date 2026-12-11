"""Abstract base interface for Vizora LLM providers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from vizora.config import validate_api_key
from vizora.exceptions import ConfigurationError


class BaseLLMProvider(ABC):
    """Contract that all LLM provider adapters must implement."""

    provider_name: str = ""

    def __init__(self, model: str, api_key: str) -> None:
        cleaned_model = (model or "").strip()
        if not cleaned_model:
            raise ConfigurationError("Provider model name must be a non-empty string.")
        self.model = cleaned_model
        self._api_key = validate_api_key(api_key)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(model={self.model!r})"

    @staticmethod
    def _validate_prompt(prompt: str) -> str:
        """Ensure the prompt is a non-empty string and return stripped text."""
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Prompt must be a non-empty string.")
        return prompt.strip()

    def _sanitize_text(self, text: str) -> str:
        """Redact the configured API key if it ever appears in diagnostic text."""
        if self._api_key and self._api_key in text:
            return text.replace(self._api_key, "[REDACTED]")
        return text

    @abstractmethod
    def generate_text(self, prompt: str, **kwargs: Any) -> str:
        """Send a text prompt to the provider and return the response text."""

    @abstractmethod
    def validate_connection(self) -> bool:
        """Verify that the provider credentials and model are reachable."""
