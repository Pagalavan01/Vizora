"""Vizora: AI-powered scientific research and data analysis toolkit."""

from vizora.chart_prompts import SUPPORTED_CHART_TYPES, build_chart_generation_prompt
from vizora.charts import (
    ChartSpec,
    generate_chart_code,
    parse_chart_spec_response,
    validate_chart_spec,
)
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
    ChartError,
    ChartExecutionError,
    ChartExportError,
    ChartSpecificationError,
    ConfigurationError,
    DatasetError,
    NetworkError,
    ProviderError,
    ProviderResponseError,
    RateLimitError,
    VizoraError,
)
from vizora.execution import SUPPORTED_EXPORT_FORMATS, ChartResult, render_chart_spec

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "AuthenticationError",
    "CategoricalSummary",
    "ChartError",
    "ChartExecutionError",
    "ChartExportError",
    "ChartResult",
    "ChartSpec",
    "ChartSpecificationError",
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
    "SUPPORTED_CHART_TYPES",
    "SUPPORTED_EXPORT_FORMATS",
    "Vizora",
    "VizoraConfig",
    "VizoraError",
    "analyze_dataframe",
    "build_chart_generation_prompt",
    "format_llm_context",
    "generate_chart_code",
    "parse_chart_spec_response",
    "render_chart_spec",
    "validate_chart_spec",
]
