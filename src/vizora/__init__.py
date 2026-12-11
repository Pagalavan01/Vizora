"""Vizora: AI-powered scientific research and data analysis toolkit."""

from vizora.client import Vizora
from vizora.config import DEFAULT_GEMINI_MODEL, DEFAULT_PROVIDER, VizoraConfig
from vizora.exceptions import (
    AuthenticationError,
    ConfigurationError,
    NetworkError,
    ProviderError,
    ProviderResponseError,
    RateLimitError,
    VizoraError,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "AuthenticationError",
    "ConfigurationError",
    "DEFAULT_GEMINI_MODEL",
    "DEFAULT_PROVIDER",
    "NetworkError",
    "ProviderError",
    "ProviderResponseError",
    "RateLimitError",
    "Vizora",
    "VizoraConfig",
    "VizoraError",
]
