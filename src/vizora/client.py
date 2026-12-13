"""Core Vizora client interface."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from vizora.chart_prompts import SUPPORTED_CHART_TYPES, build_chart_generation_prompt
from vizora.charts import (
    ChartSpec,
    generate_chart_code,
    parse_chart_spec_response,
    validate_chart_spec,
)
from vizora.config import DEFAULT_PROVIDER, VizoraConfig
from vizora.dataset import (
    DEFAULT_LLM_MAX_CATEGORIES,
    DEFAULT_LLM_MAX_COLUMNS,
    DatasetProfile,
    analyze_dataframe,
)
from vizora.exceptions import ChartSpecificationError, DatasetError
from vizora.execution import ChartResult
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
        """Initialize a Vizora client; LLM credentials are optional for local analysis."""
        self._explicit_api_key = api_key
        self._env_path = env_path
        self._config = VizoraConfig.from_env(
            provider=provider,
            model=model,
            api_key=api_key,
            env_path=env_path,
            require_api_key=False,
        )
        self._provider: BaseLLMProvider | None = (
            create_provider(self._config) if self._config.has_api_key else None
        )
        self._dataset: pd.DataFrame | None = None
        self._dataset_profile: DatasetProfile | None = None

    @classmethod
    def from_env(
        cls,
        provider: str | None = None,
        model: str | None = None,
        env_path: str | Path | None = None,
    ) -> Vizora:
        """Initialize a Vizora client from `.env` and OS environment variables.

        If no LLM API key is configured yet, local dataset features remain usable
        and credentials are validated when an AI operation is invoked.
        """
        config = VizoraConfig.from_env(
            provider=provider,
            model=model,
            env_path=env_path,
            require_api_key=False,
        )
        instance = cls.__new__(cls)
        instance._explicit_api_key = None
        instance._env_path = env_path
        instance._config = config
        instance._provider = create_provider(config) if config.has_api_key else None
        instance._dataset = None
        instance._dataset_profile = None
        return instance

    @property
    def provider_name(self) -> str:
        """Return the active LLM provider identifier."""
        return self._config.provider

    @property
    def model(self) -> str:
        """Return the configured model identifier."""
        return self._config.model

    @property
    def has_credentials(self) -> bool:
        """Return True if an LLM API key is currently configured."""
        return self._provider is not None or self._config.has_api_key

    def _ensure_provider(self) -> BaseLLMProvider:
        """Validate credentials and lazily instantiate the LLM provider."""
        if self._provider is not None:
            return self._provider

        validated_config = VizoraConfig.from_env(
            provider=self._config.provider,
            model=self._config.model,
            api_key=self._explicit_api_key,
            env_path=self._env_path,
            require_api_key=True,
        )
        self._config = validated_config
        self._provider = create_provider(validated_config)
        return self._provider

    @property
    def has_data(self) -> bool:
        """Return True if a dataset has been loaded into this Vizora instance."""
        return self._dataset is not None

    @property
    def data(self) -> pd.DataFrame:
        """Return a defensive copy of the currently loaded Pandas DataFrame."""
        if self._dataset is None:
            raise DatasetError(
                "No dataset is currently loaded. Call load_data(df) first."
            )
        return self._dataset.copy(deep=True)

    @property
    def dataset_profile(self) -> DatasetProfile:
        """Return the analytical DatasetProfile for the currently loaded dataset."""
        if self._dataset_profile is None:
            raise DatasetError(
                "No dataset is currently loaded. Call load_data(df) first."
            )
        return self._dataset_profile

    def load_data(self, df: pd.DataFrame) -> DatasetProfile:
        """Validate, store, and locally profile a Pandas DataFrame without LLM calls."""
        profile = analyze_dataframe(df)
        self._dataset = df.copy(deep=True)
        self._dataset_profile = profile
        return profile

    def get_dataset_summary(self) -> dict[str, Any]:
        """Return the JSON-compatible analytical summary of the loaded dataset."""
        return self.dataset_profile.to_dict()

    def get_llm_context(
        self,
        focus: str | None = None,
        max_columns: int = DEFAULT_LLM_MAX_COLUMNS,
        max_categories: int = DEFAULT_LLM_MAX_CATEGORIES,
    ) -> str:
        """Build privacy-conscious analytical context from the loaded dataset profile."""
        return self.dataset_profile.to_llm_context(
            focus=focus,
            max_columns=max_columns,
            max_categories=max_categories,
        )

    def generate_text(self, prompt: str, **kwargs: Any) -> str:
        """Send a text prompt to the configured LLM provider and return clean text."""
        return self._ensure_provider().generate_text(prompt, **kwargs)

    def validate_connection(self) -> bool:
        """Verify connectivity and authentication with the active provider."""
        return self._ensure_provider().validate_connection()

    def ai_chart(
        self,
        prompt: str,
        *,
        render: bool = True,
        max_columns: int = DEFAULT_LLM_MAX_COLUMNS,
        max_categories: int = DEFAULT_LLM_MAX_CATEGORIES,
    ) -> ChartResult:
        """Generate a validated chart specification, plotting code, and renderable ChartResult."""
        if not isinstance(prompt, str) or not prompt.strip():
            raise ChartSpecificationError("Chart request prompt must be a non-empty string.")
        if self._dataset is None or self._dataset_profile is None:
            raise DatasetError(
                "No dataset is currently loaded. Call load_data(df) first."
            )

        provider = self._ensure_provider()
        llm_prompt = build_chart_generation_prompt(
            user_request=prompt,
            profile=self._dataset_profile,
            max_columns=max_columns,
            max_categories=max_categories,
        )
        raw_response = provider.generate_text(llm_prompt)
        raw_spec = parse_chart_spec_response(raw_response)
        spec = validate_chart_spec(raw_spec, self._dataset_profile, self._dataset)
        code = generate_chart_code(spec, self._dataset_profile)

        result = ChartResult(
            spec=spec,
            code=code,
            df=self._dataset,
            profile=self._dataset_profile,
        )
        if render:
            result.render()
        return result

    def __repr__(self) -> str:
        return f"Vizora(provider={self.provider_name!r}, model={self.model!r})"
