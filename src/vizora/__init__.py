"""Vizora: AI-powered scientific research and data analysis toolkit."""

from vizora.client import Vizora
from vizora.config import DEFAULT_GEMINI_MODEL, DEFAULT_PROVIDER, VizoraConfig
from vizora.dataset import (
    CategoricalSummary,
    ColumnInfo,
    DataQualitySummary,
    DatasetDimensions,
    DatasetMetadata,
    DatasetProfile,
    DatetimeSummary,
    NumericalSummary,
    analyze_dataframe,
    format_llm_context,
)
from vizora.exceptions import (
    AuthenticationError,
    ConfigurationError,
    DatasetError,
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
    "CategoricalSummary",
    "ColumnInfo",
    "ConfigurationError",
    "DataQualitySummary",
    "DatasetDimensions",
    "DatasetError",
    "DatasetMetadata",
    "DatasetProfile",
    "DatetimeSummary",
    "DEFAULT_GEMINI_MODEL",
    "DEFAULT_PROVIDER",
    "NetworkError",
    "NumericalSummary",
    "ProviderError",
    "ProviderResponseError",
    "RateLimitError",
    "Vizora",
    "VizoraConfig",
    "VizoraError",
    "analyze_dataframe",
    "format_llm_context",
]
