"""Custom exception hierarchy for Vizora."""


class VizoraError(Exception):
    """Base exception for all Vizora errors."""


class ConfigurationError(VizoraError):
    """Raised when required configuration or credentials are missing or invalid."""


class DatasetError(VizoraError):
    """Raised when dataset input is missing, invalid, or cannot be analyzed."""


class ProviderError(VizoraError):
    """Base exception for errors originating from an LLM provider."""


class AuthenticationError(ProviderError):
    """Raised when provider authentication or authorization fails."""


class RateLimitError(ProviderError):
    """Raised when provider API quota or rate limits are exceeded."""


class NetworkError(ProviderError):
    """Raised when a network or transport error occurs while calling a provider."""


class ProviderResponseError(ProviderError):
    """Raised when a provider returns an empty, blocked, or unexpected response."""
