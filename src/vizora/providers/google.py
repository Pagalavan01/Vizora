"""Google Gemini provider adapter powered by the google-genai SDK."""

from __future__ import annotations

from typing import Any

import httpx
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types

from vizora.config import DEFAULT_GEMINI_MODEL
from vizora.exceptions import (
    AuthenticationError,
    NetworkError,
    ProviderError,
    ProviderResponseError,
    RateLimitError,
    VizoraError,
)
from vizora.providers.base import BaseLLMProvider


class GoogleGeminiProvider(BaseLLMProvider):
    """LLM provider implementation for Google Gemini via `google-genai`."""

    provider_name = "google"

    def __init__(
        self,
        model: str = DEFAULT_GEMINI_MODEL,
        api_key: str = "",
        client: Any | None = None,
    ) -> None:
        super().__init__(model=model, api_key=api_key)
        self._client = client if client is not None else self._create_client(self._api_key)

    def _create_client(self, api_key: str) -> genai.Client:
        """Initialize the Google GenAI client securely."""
        try:
            return genai.Client(api_key=api_key)
        except Exception as exc:
            raise ProviderError(
                f"Failed to initialize Gemini client: {self._sanitize_text(str(exc))}"
            ) from exc

    def _map_api_error(self, exc: genai_errors.APIError) -> ProviderError:
        """Translate a `google.genai.errors.APIError` into a Vizora provider error."""
        code = getattr(exc, "code", None)
        status = (getattr(exc, "status", None) or "").upper()
        message = self._sanitize_text(str(getattr(exc, "message", None) or exc))
        lower_msg = message.lower()

        if (
            code in (401, 403)
            or status in {"UNAUTHENTICATED", "PERMISSION_DENIED"}
            or "api key not valid" in lower_msg
            or "api_key_invalid" in lower_msg
            or "invalid api key" in lower_msg
        ):
            return AuthenticationError(
                "Gemini API authentication failed. Please verify your GEMINI_API_KEY."
            )

        if code == 429 or status == "RESOURCE_EXHAUSTED":
            return RateLimitError(
                "Gemini API rate limit or quota exceeded. Please try again later."
            )

        detail = f" ({code} {status})".strip() if (code or status) else ""
        return ProviderError(f"Gemini API request failed{detail}: {message}")

    @staticmethod
    def _build_request_config(config: Any) -> Any:
        """Disable AFC by default for plain generate_content calls to avoid SDK warnings."""
        afc_disabled = genai_types.AutomaticFunctionCallingConfig(disable=True)
        if config is None:
            return genai_types.GenerateContentConfig(
                automatic_function_calling=afc_disabled
            )
        if isinstance(config, dict):
            if "automatic_function_calling" not in config and not config.get("tools"):
                return {**config, "automatic_function_calling": afc_disabled}
            return config
        if (
            isinstance(config, genai_types.GenerateContentConfig)
            and config.automatic_function_calling is None
            and not config.tools
        ):
            return config.model_copy(
                update={"automatic_function_calling": afc_disabled}
            )
        return config

    def generate_text(self, prompt: str, **kwargs: Any) -> str:
        """Generate a clean text response from Gemini for the supplied prompt."""
        cleaned_prompt = self._validate_prompt(prompt)
        call_kwargs = dict(kwargs)
        call_kwargs["config"] = self._build_request_config(call_kwargs.get("config"))

        try:
            response = self._client.models.generate_content(
                model=self.model,
                contents=cleaned_prompt,
                **call_kwargs,
            )
        except genai_errors.APIError as exc:
            raise self._map_api_error(exc) from exc
        except (httpx.HTTPError, ConnectionError, TimeoutError, OSError) as exc:
            raise NetworkError(
                f"Network error while connecting to Gemini API: {self._sanitize_text(str(exc))}"
            ) from exc
        except VizoraError:
            raise
        except Exception as exc:
            raise ProviderResponseError(
                f"Unexpected error from Gemini API: {self._sanitize_text(str(exc))}"
            ) from exc

        text = getattr(response, "text", None)
        if not isinstance(text, str) or not text.strip():
            raise ProviderResponseError(
                "Gemini API returned an empty or unexpected response."
            )

        return text.strip()

    def validate_connection(self) -> bool:
        """Verify Gemini connectivity and authentication with a minimal prompt."""
        response_text = self.generate_text("Reply with OK.")
        return bool(response_text)
