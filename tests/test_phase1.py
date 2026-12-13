"""Unit tests for Phase 1 configuration, Gemini provider, and Vizora client."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import pytest
from google.genai import errors as genai_errors
from google.genai import types as genai_types

from vizora import (
    DEFAULT_GEMINI_MODEL,
    AuthenticationError,
    ConfigurationError,
    NetworkError,
    ProviderError,
    ProviderResponseError,
    RateLimitError,
    Vizora,
    VizoraConfig,
)
from vizora.providers import BaseLLMProvider, GoogleGeminiProvider, PROVIDER_REGISTRY


def test_config_from_env_uses_dotenv_and_defaults(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.delenv("VIZORA_MODEL", raising=False)
    monkeypatch.delenv("VIZORA_PROVIDER", raising=False)

    env_file = tmp_path / ".env"
    env_file.write_text("GEMINI_API_KEY=test-secret-123\n", encoding="utf-8")

    config = VizoraConfig.from_env(env_path=env_file)

    assert config.provider == "google"
    assert config.model == DEFAULT_GEMINI_MODEL
    assert config.model == "gemini-4-hydrogen"
    assert config.api_key == "test-secret-123"
    assert "test-secret-123" not in repr(config)


def test_config_from_env_reads_custom_gemini_model(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)

    env_file = tmp_path / ".env"
    env_file.write_text(
        "GEMINI_API_KEY=test-secret-456\nGEMINI_MODEL=gemini-2.5-pro\n",
        encoding="utf-8",
    )

    config = VizoraConfig.from_env(env_path=env_file)
    assert config.model == "gemini-2.5-pro"


@pytest.mark.parametrize("bad_key", ["", "   ", "your_api_key_here"])
def test_config_rejects_missing_or_placeholder_key(tmp_path, monkeypatch, bad_key: str) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text(f"GEMINI_API_KEY={bad_key}\n", encoding="utf-8")

    with pytest.raises(ConfigurationError) as exc_info:
        VizoraConfig.from_env(env_path=env_file)

    assert "GEMINI_API_KEY" in str(exc_info.value)


def test_vizora_client_repr_hides_api_key() -> None:
    secret = "super-secret-api-key-value"
    ai = Vizora(provider="google", model="gemini-4-hydrogen", api_key=secret)

    assert ai.provider_name == "google"
    assert ai.model == "gemini-4-hydrogen"
    assert secret not in repr(ai)
    assert secret not in repr(ai._provider)


def test_google_provider_generate_text_returns_clean_text() -> None:
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = SimpleNamespace(
        text="  EDA reveals structure, anomalies, and assumptions.  "
    )

    provider = GoogleGeminiProvider(
        model="gemini-4-hydrogen",
        api_key="real-looking-test-key",
        client=mock_client,
    )
    result = provider.generate_text("  Explain EDA.  ")

    assert result == "EDA reveals structure, anomalies, and assumptions."
    mock_client.models.generate_content.assert_called_once()
    call_kwargs = mock_client.models.generate_content.call_args.kwargs
    assert call_kwargs["model"] == "gemini-4-hydrogen"
    assert call_kwargs["contents"] == "Explain EDA."
    assert isinstance(call_kwargs["config"], genai_types.GenerateContentConfig)
    assert call_kwargs["config"].automatic_function_calling is not None
    assert call_kwargs["config"].automatic_function_calling.disable is True


def test_google_provider_maps_authentication_error_without_exposing_key() -> None:
    secret = "secret-key-abc-999"
    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = genai_errors.ClientError(
        401,
        {"error": {"code": 401, "message": f"API key not valid: {secret}", "status": "UNAUTHENTICATED"}},
    )

    provider = GoogleGeminiProvider(api_key=secret, client=mock_client)
    with pytest.raises(AuthenticationError) as exc_info:
        provider.generate_text("Hello")

    assert secret not in str(exc_info.value)


def test_google_provider_maps_rate_limit_error() -> None:
    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = genai_errors.ClientError(
        429,
        {"error": {"code": 429, "message": "Quota exceeded", "status": "RESOURCE_EXHAUSTED"}},
    )

    provider = GoogleGeminiProvider(api_key="key-123", client=mock_client)
    with pytest.raises(RateLimitError):
        provider.generate_text("Hello")


def test_google_provider_maps_network_error() -> None:
    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = httpx.ConnectError("Connection failed")

    provider = GoogleGeminiProvider(api_key="key-123", client=mock_client)
    with pytest.raises(NetworkError):
        provider.generate_text("Hello")


def test_google_provider_rejects_empty_response() -> None:
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = SimpleNamespace(text="   ")

    provider = GoogleGeminiProvider(api_key="key-123", client=mock_client)
    with pytest.raises(ProviderResponseError):
        provider.generate_text("Hello")


def test_provider_registry_contains_google_provider() -> None:
    assert "google" in PROVIDER_REGISTRY
    assert issubclass(PROVIDER_REGISTRY["google"], BaseLLMProvider)


def test_vizora_from_env_loads_credentials_from_dotenv(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text(
        "GEMINI_API_KEY=dotenv-valid-key\nGEMINI_MODEL=gemini-4-hydrogen\n",
        encoding="utf-8",
    )

    ai = Vizora.from_env(env_path=env_file)

    assert ai.has_credentials is True
    assert ai.provider_name == "google"
    assert ai.model == "gemini-4-hydrogen"
    assert "dotenv-valid-key" not in repr(ai)


def test_vizora_without_credentials_defers_validation_until_ai_call(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("VIZORA_PROVIDER", raising=False)

    ai = Vizora()

    assert ai.has_credentials is False
    assert ai.provider_name == "google"

    with pytest.raises(ConfigurationError) as exc_info:
        ai.generate_text("Hello")
    assert "GEMINI_API_KEY" in str(exc_info.value)

    with pytest.raises(ConfigurationError):
        ai.validate_connection()
