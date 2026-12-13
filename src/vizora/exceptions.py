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


class ChartError(VizoraError):
    """Base exception for chart specification, rendering, and export errors."""


class ChartSpecificationError(ChartError):
    """Raised when a chart specification is invalid, unsupported, or incompatible."""


class ChartExecutionError(ChartError):
    """Raised when controlled chart rendering fails."""


class ChartExportError(ChartError):
    """Raised when exporting a rendered chart to disk fails."""
