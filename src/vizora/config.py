"""Configuration management and secure environment loading for Vizora."""

from __future__ import annotations

import os
from dataclasses import InitVar, dataclass, field
from pathlib import Path

from dotenv import find_dotenv, load_dotenv

from vizora.exceptions import ConfigurationError

DEFAULT_PROVIDER = "google"
DEFAULT_GEMINI_MODEL = "gemini-4-hydrogen"

_PLACEHOLDER_KEYS = frozenset(
    {
        "your_api_key_here",
        "your-api-key-here",
        "the_users_own_key",
        "changeme",
    }
)

PROVIDER_API_KEY_ENV_VARS: dict[str, str] = {
    "google": "GEMINI_API_KEY",
}

PROVIDER_MODEL_ENV_VARS: dict[str, tuple[str, ...]] = {
    "google": ("GEMINI_MODEL", "VIZORA_MODEL"),
}

PROVIDER_DEFAULT_MODELS: dict[str, str] = {
    "google": DEFAULT_GEMINI_MODEL,
}


def load_env_file(env_path: str | Path | None = None) -> Path | None:
    """Load environment variables from a `.env` file without overriding OS variables.

    Args:
        env_path: Optional explicit path to a `.env` file. If omitted, searches
            upward from the current working directory.

    Returns:
        The resolved Path to the loaded `.env` file, or None if no file was found.

    Raises:
        ConfigurationError: If an explicit `env_path` does not exist.
    """
    if env_path is not None:
        resolved_path = Path(env_path).expanduser()
        if not resolved_path.is_file():
            raise ConfigurationError(f"Environment file not found: {resolved_path}")
        load_dotenv(dotenv_path=resolved_path, override=False)
        return resolved_path

    discovered = find_dotenv(usecwd=True)
    if discovered:
        load_dotenv(dotenv_path=discovered, override=False)
        return Path(discovered)
    return None


def validate_api_key(api_key: str | None, env_var_name: str = "GEMINI_API_KEY") -> str:
    """Validate that an API key is non-empty and not a placeholder value."""
    cleaned = (api_key or "").strip()
    if not cleaned:
        raise ConfigurationError(
            f"Missing API key. Set {env_var_name} in your .env file or environment, "
            "or pass api_key explicitly."
        )
    if cleaned.lower() in _PLACEHOLDER_KEYS:
        raise ConfigurationError(
            f"{env_var_name} is still set to a placeholder value. "
            f"Replace it with a valid API key in your .env file or environment."
        )
    return cleaned


@dataclass(frozen=True)
class VizoraConfig:
    """Validated runtime configuration for a Vizora client instance."""

    provider: str = DEFAULT_PROVIDER
    model: str = DEFAULT_GEMINI_MODEL
    api_key: str = field(default="", repr=False)
    require_api_key: InitVar[bool] = True

    def __post_init__(self, require_api_key: bool) -> None:
        normalized_provider = (self.provider or "").strip().lower()
        if normalized_provider not in PROVIDER_API_KEY_ENV_VARS:
            supported = ", ".join(sorted(PROVIDER_API_KEY_ENV_VARS))
            raise ConfigurationError(
                f"Unsupported provider '{self.provider}'. Supported providers: {supported}."
            )

        normalized_model = (self.model or "").strip()
        if not normalized_model:
            raise ConfigurationError("Model name must be a non-empty string.")

        env_var = PROVIDER_API_KEY_ENV_VARS[normalized_provider]
        if require_api_key:
            validated_key = validate_api_key(self.api_key, env_var_name=env_var)
        else:
            try:
                validated_key = validate_api_key(self.api_key, env_var_name=env_var)
            except ConfigurationError:
                validated_key = ""

        object.__setattr__(self, "provider", normalized_provider)
        object.__setattr__(self, "model", normalized_model)
        object.__setattr__(self, "api_key", validated_key)

    @property
    def has_api_key(self) -> bool:
        """Return True when a non-empty, non-placeholder API key is configured."""
        return bool(self.api_key)

    @classmethod
    def from_env(
        cls,
        provider: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        env_path: str | Path | None = None,
        require_api_key: bool = True,
    ) -> VizoraConfig:
        """Create a validated configuration from arguments, `.env`, and OS environment.

        Explicit arguments take precedence over environment variables.
        """
        load_env_file(env_path)

        resolved_provider = (
            provider
            if provider is not None
            else os.getenv("VIZORA_PROVIDER", DEFAULT_PROVIDER)
        )
        normalized_provider = (resolved_provider or "").strip().lower()
        if normalized_provider not in PROVIDER_API_KEY_ENV_VARS:
            supported = ", ".join(sorted(PROVIDER_API_KEY_ENV_VARS))
            raise ConfigurationError(
                f"Unsupported provider '{resolved_provider}'. Supported providers: {supported}."
            )

        resolved_model = model
        if resolved_model is None:
            for env_name in PROVIDER_MODEL_ENV_VARS[normalized_provider]:
                candidate = os.getenv(env_name, "").strip()
                if candidate:
                    resolved_model = candidate
                    break
        if not resolved_model:
            resolved_model = PROVIDER_DEFAULT_MODELS[normalized_provider]

        key_env_var = PROVIDER_API_KEY_ENV_VARS[normalized_provider]
        resolved_key = api_key if api_key is not None else os.getenv(key_env_var)

        return cls(
            provider=normalized_provider,
            model=resolved_model,
            api_key=resolved_key or "",
            require_api_key=require_api_key,
        )
