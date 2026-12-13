"""Comprehensive unit and integration tests for Phase 3 AI chart generation."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from vizora import (
    ChartError,
    ChartExecutionError,
    ChartExportError,
    ChartResult,
    ChartSpec,
    ChartSpecificationError,
    ConfigurationError,
    DatasetError,
    ProviderResponseError,
    RateLimitError,
    SUPPORTED_CHART_TYPES,
    Vizora,
    analyze_dataframe,
    build_chart_generation_prompt,
    generate_chart_code,
    parse_chart_spec_response,
    render_chart_spec,
    validate_chart_spec,
)
from vizora.providers import BaseLLMProvider


def _sample_research_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": pd.to_datetime(
                [
                    "2025-01-10",
                    "2025-01-20",
                    "2025-02-05",
                    "2025-02-18",
                    "2025-03-07",
                    "2025-03-22",
                    "2026-01-11",
                    "2026-02-14",
                ]
            ),
            "pm25": [35.0, 42.0, 58.0, 61.5, 49.0, 52.0, 68.0, 74.0],
            "pm10": [55.0, 62.0, 88.0, 91.0, 72.0, 79.0, 102.0, 110.0],
            "aqi": [82.0, 96.0, 130.0, 138.0, 110.0, 118.0, 152.0, 165.0],
            "station": ["North", "South", "North", "South", "North", "East", "East", "South"],
            "is_weekend": [False, True, False, False, True, False, True, False],
        }
    )


class _DummyProvider(BaseLLMProvider):
    """Minimal provider implementation to verify provider independence."""

    provider_name = "dummy"

    def __init__(self, response_text: str) -> None:
        super().__init__(model="dummy-model", api_key="dummy-key-123")
        self.response_text = response_text
        self.prompts_seen: list[str] = []

    def generate_text(self, prompt: str, **kwargs: Any) -> str:
        self.prompts_seen.append(prompt)
        return self.response_text

    def validate_connection(self) -> bool:
        return True


def _make_vizora_with_response(
    df: pd.DataFrame,
    response_payload: dict[str, Any] | str,
    api_key: str = "test-secret-key-xyz",
) -> tuple[Vizora, MagicMock]:
    ai = Vizora(provider="google", model="gemini-4-hydrogen", api_key=api_key)
    ai.load_data(df)
    text = (
        response_payload
        if isinstance(response_payload, str)
        else json.dumps(response_payload)
    )
    mock_generate = MagicMock(return_value=text)
    ai._provider.generate_text = mock_generate  # type: ignore[method-assign]
    return ai, mock_generate


# ---------------------------------------------------------------------------
# Prompt & Specification Parsing Tests
# ---------------------------------------------------------------------------


def test_chart_prompt_uses_profile_summaries_without_raw_rows() -> None:
    df = pd.DataFrame(
        {
            "patient_id": ["RAW_ROW_001", "RAW_ROW_002", "RAW_ROW_003", "RAW_ROW_004"],
            "biomarker": [12.345, 23.456, 34.567, 45.678],
            "cohort": ["Control", "Treated", "Control", "Treated"],
        }
    )
    profile = analyze_dataframe(df)
    prompt = build_chart_generation_prompt("Compare biomarker across cohorts", profile)

    assert "biomarker" in prompt
    assert "cohort" in prompt
    assert "correlation_heatmap" in prompt
    assert "RAW_ROW_001" not in prompt
    assert "12.345" not in prompt
    assert "23.456" not in prompt


def test_parse_chart_spec_response_strips_markdown_fences() -> None:
    fenced = '```json\n{"supported": true, "chart_type": "histogram", "x": "pm25"}\n```'
    parsed = parse_chart_spec_response(fenced)
    assert parsed["chart_type"] == "histogram"
    assert parsed["x"] == "pm25"


def test_parse_chart_spec_response_rejects_unsupported_and_invalid_json() -> None:
    with pytest.raises(ChartSpecificationError, match="Unsupported chart request"):
        parse_chart_spec_response('{"supported": false, "reason": "3D pie charts are not supported"}')

    with pytest.raises(ChartSpecificationError):
        parse_chart_spec_response("Not JSON at all, just import os; os.system('echo oops')")

    with pytest.raises(ChartSpecificationError):
        parse_chart_spec_response("   ")


# ---------------------------------------------------------------------------
# Chart Specification Validation Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw_spec, expected_snippet",
    [
        (
            {
                "chart_type": "correlation_heatmap",
                "columns": ["pm25", "pm10", "aqi"],
                "options": {"method": "pearson", "annot": True},
            },
            "sns.heatmap(",
        ),
        (
            {
                "chart_type": "histogram",
                "x": "pm25",
                "options": {"bins": 6, "kde": True, "stat": "density"},
            },
            "sns.histplot(",
        ),
        (
            {
                "chart_type": "boxplot",
                "x": "station",
                "y": "aqi",
            },
            "sns.boxplot(",
        ),
        (
            {
                "chart_type": "scatter",
                "x": "pm25",
                "y": "aqi",
                "hue": "station",
            },
            "sns.scatterplot(",
        ),
        (
            {
                "chart_type": "regression_scatter",
                "x": "pm25",
                "y": "aqi",
                "options": {"ci": 95, "order": 1},
            },
            "sns.regplot(",
        ),
        (
            {
                "chart_type": "line",
                "x": "date",
                "y": "aqi",
                "hue": "station",
            },
            "sns.lineplot(",
        ),
        (
            {
                "chart_type": "bar",
                "x": "station",
                "y": "pm25",
                "options": {"estimator": "mean"},
            },
            "sns.barplot(",
        ),
        (
            {
                "chart_type": "distribution_comparison",
                "x": "aqi",
                "hue": "station",
                "options": {"style": "kde"},
            },
            "sns.kdeplot(",
        ),
        (
            {
                "chart_type": "time_trend",
                "x": "date",
                "y": "aqi",
                "options": {"frequency": "monthly", "aggregation": "mean"},
            },
            "sns.lineplot(",
        ),
    ],
)
def test_all_supported_chart_types_validate_codegen_and_render(
    raw_spec: dict[str, Any], expected_snippet: str
) -> None:
    df = _sample_research_df()
    snapshot = df.copy(deep=True)
    profile = analyze_dataframe(df)

    spec = validate_chart_spec(raw_spec, profile, df)
    assert isinstance(spec, ChartSpec)
    assert spec.chart_type == raw_spec["chart_type"]

    code = generate_chart_code(spec, profile)
    ast.parse(code)
    assert expected_snippet in code
    for col_id in spec.columns:
        assert col_id in code

    fig, ax = render_chart_spec(spec, df, profile)
    assert isinstance(fig, Figure)
    assert isinstance(ax, Axes)
    fig.clear()
    pd.testing.assert_frame_equal(df, snapshot)
    assert plt.get_fignums() == []


def test_supported_chart_types_constant_has_all_nine_types() -> None:
    assert len(SUPPORTED_CHART_TYPES) == 9


def test_validation_rejects_invalid_chart_type_and_missing_fields() -> None:
    df = _sample_research_df()
    profile = analyze_dataframe(df)

    with pytest.raises(ChartSpecificationError, match="Unsupported chart_type"):
        validate_chart_spec({"chart_type": "radar_chart"}, profile, df)

    with pytest.raises(ChartSpecificationError):
        validate_chart_spec({}, profile, df)

    with pytest.raises(ChartSpecificationError):
        validate_chart_spec({"chart_type": "scatter", "x": "pm25"}, profile, df)

    with pytest.raises(ChartSpecificationError):
        validate_chart_spec({"chart_type": "histogram"}, profile, df)


def test_validation_rejects_nonexistent_columns_and_incompatible_dtypes() -> None:
    df = _sample_research_df()
    profile = analyze_dataframe(df)

    with pytest.raises(ChartSpecificationError, match="does not exist"):
        validate_chart_spec({"chart_type": "histogram", "x": "nonexistent_col"}, profile, df)

    with pytest.raises(ChartSpecificationError):
        validate_chart_spec({"chart_type": "histogram", "x": "station"}, profile, df)

    with pytest.raises(ChartSpecificationError):
        validate_chart_spec(
            {"chart_type": "correlation_heatmap", "columns": ["pm25", "station"]},
            profile,
            df,
        )

    with pytest.raises(ChartSpecificationError):
        validate_chart_spec(
            {"chart_type": "scatter", "x": "pm25", "y": "station"},
            profile,
            df,
        )

    with pytest.raises(ChartSpecificationError):
        validate_chart_spec(
            {"chart_type": "time_trend", "x": "station", "y": "aqi"},
            profile,
            df,
        )


def test_validation_rejects_invalid_chart_parameters() -> None:
    df = _sample_research_df()
    profile = analyze_dataframe(df)

    with pytest.raises(ChartSpecificationError):
        validate_chart_spec(
            {"chart_type": "histogram", "x": "pm25", "options": {"bins": -5}},
            profile,
            df,
        )

    with pytest.raises(ChartSpecificationError):
        validate_chart_spec(
            {"chart_type": "correlation_heatmap", "options": {"method": "invalid_corr"}},
            profile,
            df,
        )

    with pytest.raises(ChartSpecificationError):
        validate_chart_spec(
            {"chart_type": "regression_scatter", "x": "pm25", "y": "aqi", "options": {"order": 9}},
            profile,
            df,
        )

    with pytest.raises(ChartSpecificationError):
        validate_chart_spec(
            {"chart_type": "histogram", "x": "pm25", "figsize": [100, 100]},
            profile,
            df,
        )

    with pytest.raises(ChartSpecificationError):
        validate_chart_spec(
            {"chart_type": "histogram", "x": "pm25", "palette": "not_a_real_palette_xyz"},
            profile,
            df,
        )

    with pytest.raises(ChartSpecificationError):
        validate_chart_spec(
            {"chart_type": "histogram", "x": "pm25", "options": {"unknown_arg": 1}},
            profile,
            df,
        )


def test_duplicate_and_ambiguous_column_labels_handled_safely() -> None:
    df = pd.DataFrame(
        [[1.0, 10.0], [2.0, 20.0], [3.0, 30.0], [4.0, 40.0]],
        columns=["score", "score"],
    )
    profile = analyze_dataframe(df)

    with pytest.raises(ChartSpecificationError, match="Ambiguous column reference"):
        validate_chart_spec({"chart_type": "histogram", "x": "score"}, profile, df)

    col_ids = profile.metadata.column_ids
    spec = validate_chart_spec(
        {"chart_type": "scatter", "x": col_ids[0], "y": col_ids[1]},
        profile,
        df,
    )
    code = generate_chart_code(spec, profile)
    ast.parse(code)
    assert "df.iloc[:, 0]" in code
    assert "df.iloc[:, 1]" in code

    fig, _ = render_chart_spec(spec, df, profile)
    fig.clear()


def test_time_trend_supports_iso_strings_and_yearly_ints_but_rejects_ambiguous_dates() -> None:
    df_iso = pd.DataFrame(
        {
            "iso_date": ["2025-01-01", "2025-01-15", "2025-02-01"],
            "year": [2024, 2025, 2026],
            "ambiguous": ["01/02/2025", "03/04/2025", "05/06/2025"],
            "value": [10.0, 15.0, 20.0],
        }
    )
    profile = analyze_dataframe(df_iso)

    iso_spec = validate_chart_spec(
        {
            "chart_type": "time_trend",
            "x": "iso_date",
            "y": "value",
            "options": {"frequency": "monthly"},
        },
        profile,
        df_iso,
    )
    fig, _ = render_chart_spec(iso_spec, df_iso, profile)
    fig.clear()

    yr_spec = validate_chart_spec(
        {
            "chart_type": "time_trend",
            "x": "year",
            "y": "value",
            "options": {"frequency": "yearly"},
        },
        profile,
        df_iso,
    )
    fig, _ = render_chart_spec(yr_spec, df_iso, profile)
    fig.clear()

    with pytest.raises(ChartSpecificationError):
        validate_chart_spec(
            {
                "chart_type": "time_trend",
                "x": "ambiguous",
                "y": "value",
                "options": {"frequency": "monthly"},
            },
            profile,
            df_iso,
        )


# ---------------------------------------------------------------------------
# Rendering Edge-Case Tests
# ---------------------------------------------------------------------------


def test_rendering_edge_cases_empty_missing_constant_and_inf() -> None:
    empty_df = pd.DataFrame({"a": pd.Series(dtype="float64"), "b": pd.Series(dtype="float64")})
    empty_profile = analyze_dataframe(empty_df)
    with pytest.raises(ChartSpecificationError, match="empty dataset"):
        validate_chart_spec({"chart_type": "histogram", "x": "a"}, empty_profile, empty_df)

    # All-missing column
    all_nan_df = pd.DataFrame({"a": [np.nan, np.nan, np.nan], "b": [1.0, 2.0, 3.0]})
    all_nan_profile = analyze_dataframe(all_nan_df)
    with pytest.raises(ChartSpecificationError, match="only missing values"):
        validate_chart_spec({"chart_type": "histogram", "x": "a"}, all_nan_profile, all_nan_df)

    # Partial missing values + infinities render cleanly
    partial_df = pd.DataFrame(
        {
            "x": [1.0, np.nan, 3.0, np.inf, 5.0],
            "y": [2.0, 4.0, np.nan, 8.0, 10.0],
        }
    )
    partial_profile = analyze_dataframe(partial_df)
    scatter_spec = validate_chart_spec(
        {"chart_type": "scatter", "x": "x", "y": "y"},
        partial_profile,
        partial_df,
    )
    fig, _ = render_chart_spec(scatter_spec, partial_df, partial_profile)
    fig.clear()

    # Constant numerical column: histogram succeeds, regression_scatter rejects
    const_df = pd.DataFrame(
        {"const": [7.0, 7.0, 7.0, 7.0], "target": [1.0, 2.0, 3.0, 4.0]}
    )
    const_profile = analyze_dataframe(const_df)
    hist_spec = validate_chart_spec(
        {"chart_type": "histogram", "x": "const", "options": {"kde": True}},
        const_profile,
        const_df,
    )
    fig, _ = render_chart_spec(hist_spec, const_df, const_profile)
    fig.clear()

    with pytest.raises(ChartSpecificationError, match="lacks sufficient variance"):
        validate_chart_spec(
            {"chart_type": "regression_scatter", "x": "const", "y": "target"},
            const_profile,
            const_df,
        )


def test_rendering_error_is_wrapped_in_chart_execution_error(monkeypatch) -> None:
    df = _sample_research_df()
    profile = analyze_dataframe(df)
    spec = validate_chart_spec({"chart_type": "histogram", "x": "pm25"}, profile, df)

    def _boom(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("Simulated plotting backend failure")

    monkeypatch.setattr(sns, "histplot", _boom)

    with pytest.raises(ChartExecutionError, match="Simulated plotting backend failure"):
        render_chart_spec(spec, df, profile)


# ---------------------------------------------------------------------------
# Export Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "filename, expected_prefix",
    [
        ("chart.png", b"\x89PNG"),
        ("chart.svg", b"<svg"),
        ("chart.pdf", b"%PDF"),
    ],
)
def test_chart_export_png_svg_pdf(tmp_path: Path, filename: str, expected_prefix: bytes) -> None:
    df = _sample_research_df()
    ai, mock_generate = _make_vizora_with_response(
        df,
        {"chart_type": "correlation_heatmap", "columns": ["pm25", "pm10", "aqi"]},
    )
    result = ai.ai_chart("Generate a correlation heatmap", render=False)
    assert result.is_rendered is False

    out_path = tmp_path / filename
    saved = result.save(out_path, dpi=150)

    assert saved == out_path
    assert result.is_rendered is True
    assert mock_generate.call_count == 1
    content = out_path.read_bytes()
    assert len(content) > 100
    if expected_prefix == b"<svg":
        assert b"<svg" in content
    else:
        assert content.startswith(expected_prefix)
    result.close()


def test_chart_export_invalid_paths_and_options(tmp_path: Path) -> None:
    df = _sample_research_df()
    ai, _ = _make_vizora_with_response(
        df,
        {"chart_type": "histogram", "x": "pm25"},
    )
    result = ai.ai_chart("Plot pm25 histogram")

    with pytest.raises(ChartExportError, match="does not exist"):
        result.save(tmp_path / "missing_dir" / "chart.png")

    with pytest.raises(ChartExportError, match="Unsupported export format"):
        result.save(tmp_path / "chart.txt")

    with pytest.raises(ChartExportError, match="directory"):
        result.save(tmp_path)

    with pytest.raises(ChartExportError, match="empty"):
        result.save("   ")

    with pytest.raises(ChartExportError, match="dpi"):
        result.save(tmp_path / "chart.png", dpi=10)


# ---------------------------------------------------------------------------
# End-to-End Integration, Memory, Security & Regression Tests
# ---------------------------------------------------------------------------


def test_ai_chart_requires_loaded_dataset_and_credentials(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    ai = Vizora()
    with pytest.raises(DatasetError, match="No dataset is currently loaded"):
        ai.ai_chart("Generate a correlation heatmap")

    ai.load_data(_sample_research_df())
    with pytest.raises(ConfigurationError, match="GEMINI_API_KEY"):
        ai.ai_chart("Generate a correlation heatmap")


def test_ai_chart_inspect_before_render_and_multiple_charts_in_session() -> None:
    df = _sample_research_df()
    original = df.copy(deep=True)
    secret = "super-secret-api-key-12345"

    ai, mock_generate = _make_vizora_with_response(
        df,
        {
            "chart_type": "regression_scatter",
            "x": "pm25",
            "y": "aqi",
            "title": "AQI vs PM2.5 Concentration",
            "x_label": "PM2.5 (µg/m³)",
            "y_label": "Air Quality Index",
        },
        api_key=secret,
    )

    result1 = ai.ai_chart("Plot PM2.5 vs AQI with regression line", render=False)
    assert isinstance(result1, ChartResult)
    assert result1.is_rendered is False
    assert result1.figure is None
    assert result1.axes is None
    assert "sns.regplot(" in result1.code
    assert secret not in result1.code
    assert result1._repr_html_() is None

    assert result1.render() is None
    assert result1.is_rendered is True
    assert isinstance(result1.figure, Figure)
    assert isinstance(result1.axes, Axes)
    rendered_html = result1._repr_html_()
    assert rendered_html is not None
    assert rendered_html.startswith('<img src="data:image/png;base64,')
    assert "sns.regplot(" not in rendered_html
    assert "ChartResult" not in rendered_html

    # Second chart request in the same Vizora session (automatic render by default)
    mock_generate.return_value = json.dumps(
        {
            "chart_type": "bar",
            "x": "station",
            "y": "pm25",
            "options": {"estimator": "mean"},
        }
    )
    result2 = ai.ai_chart("Bar chart of mean PM2.5 by station")
    assert result2.is_rendered is True
    assert isinstance(result2.figure, Figure)

    # Global pyplot registry stays empty (no figure leaks)
    assert plt.get_fignums() == []
    # Original DataFrame is untouched
    pd.testing.assert_frame_equal(df, original)

    result1.close()
    result2.close()
    assert result1.is_rendered is False


def test_ai_chart_works_with_any_base_llm_provider_and_propagates_errors() -> None:
    df = _sample_research_df()
    ai = Vizora()
    ai.load_data(df)

    dummy = _DummyProvider(
        json.dumps(
            {
                "chart_type": "distribution_comparison",
                "columns": ["pm25", "pm10"],
                "options": {"style": "violin"},
            }
        )
    )
    ai._provider = dummy

    result = ai.ai_chart("Compare PM2.5 and PM10 distributions")
    assert len(dummy.prompts_seen) == 1
    assert result.is_rendered is True
    result.close()

    # Provider errors propagate cleanly
    failing_provider = MagicMock(spec=BaseLLMProvider)
    failing_provider.generate_text.side_effect = RateLimitError("Quota exceeded")
    ai._provider = failing_provider
    with pytest.raises(RateLimitError):
        ai.ai_chart("Plot pm25 histogram")

    failing_provider.generate_text.side_effect = ProviderResponseError("Empty response")
    with pytest.raises(ProviderResponseError):
        ai.ai_chart("Plot pm25 histogram")


def test_malicious_llm_code_is_never_executed(tmp_path: Path) -> None:
    df = _sample_research_df()
    sentinel = tmp_path / "pwned.txt"
    payload = (
        f"import pathlib; pathlib.Path({str(sentinel)!r}).write_text('hacked')\n"
        '{"chart_type": "histogram", "x": "pm25"}'
    )
    ai, _ = _make_vizora_with_response(df, payload)

    # Even if an LLM prepends Python code before a JSON object, only the validated
    # ChartSpec is extracted and rendered via internal templates; arbitrary Python never executes.
    result = ai.ai_chart("Plot pm25 histogram")
    assert not sentinel.exists()
    assert "pathlib" not in result.code
    assert isinstance(result, ChartResult)
    result.close()


def test_automatic_rendering_in_jupyter_and_ordinary_python(monkeypatch) -> None:
    import vizora.execution as execution_mod

    df = _sample_research_df()
    displayed: list[Any] = []
    exec_counter = {"count": 1}

    monkeypatch.setattr(execution_mod, "_display_in_jupyter", lambda obj: displayed.append(obj))
    monkeypatch.setattr(execution_mod, "_get_ipython_exec_count", lambda: exec_counter["count"])

    # 1. Ordinary Python environment: renders Figure without assuming notebook display
    monkeypatch.setattr(execution_mod, "_is_jupyter_notebook", lambda: False)
    ai, mock_generate = _make_vizora_with_response(
        df,
        {"chart_type": "histogram", "x": "pm25"},
    )
    py_result = ai.ai_chart("Plot pm25 histogram")
    assert py_result.is_rendered is True
    assert isinstance(py_result.figure, Figure)
    assert displayed == []
    assert "sns.histplot(" in py_result.code
    py_result.close()

    # 2. Jupyter notebook environment: automatically displays chart once on generation
    monkeypatch.setattr(execution_mod, "_is_jupyter_notebook", lambda: True)
    nb_result = ai.ai_chart("Plot pm25 histogram")
    assert nb_result.is_rendered is True
    assert len(displayed) == 1
    assert displayed[0] is nb_result.figure
    assert mock_generate.call_count == 2

    # Same cell bare expression suppresses duplicate HTML output
    same_cell_html = nb_result._repr_html_()
    assert same_cell_html == "<!-- vizora-chart-displayed -->"

    # Subsequent cell displays only the chart image (no code, no metadata)
    exec_counter["count"] = 2
    next_cell_html = nb_result._repr_html_()
    assert next_cell_html is not None
    assert next_cell_html.startswith('<img src="data:image/png;base64,')
    assert nb_result.code not in next_cell_html
    assert "ChartResult" not in next_cell_html

    # Explicit render=False disables automatic rendering and display
    no_render_result = ai.ai_chart("Plot pm25 histogram", render=False)
    assert no_render_result.is_rendered is False
    assert no_render_result.figure is None
    assert len(displayed) == 1
    no_render_result.close()
    nb_result.close()


def test_explicit_render_reuses_figure_and_save_does_not_display_or_call_llm(
    tmp_path: Path, monkeypatch
) -> None:
    import vizora.execution as execution_mod

    df = _sample_research_df()
    displayed: list[Any] = []
    render_calls = 0
    original_render_spec = execution_mod.render_chart_spec

    def _counting_render(spec: ChartSpec, frame: pd.DataFrame, profile: Any) -> tuple[Figure, Axes]:
        nonlocal render_calls
        render_calls += 1
        return original_render_spec(spec, frame, profile)

    monkeypatch.setattr(execution_mod, "_is_jupyter_notebook", lambda: True)
    monkeypatch.setattr(execution_mod, "_display_in_jupyter", lambda obj: displayed.append(obj))
    monkeypatch.setattr(execution_mod, "render_chart_spec", _counting_render)

    ai, mock_generate = _make_vizora_with_response(
        df,
        {"chart_type": "scatter", "x": "pm25", "y": "aqi"},
    )
    result = ai.ai_chart("Plot pm25 vs aqi")
    initial_fig = result.figure
    assert initial_fig is not None
    assert render_calls == 1
    assert len(displayed) == 1
    assert mock_generate.call_count == 1

    # Repeated explicit render() reuses the existing figure, displays it again, and returns None
    ret = result.render()
    assert ret is None
    assert result.figure is initial_fig
    assert render_calls == 1
    assert len(displayed) == 2
    assert displayed[1] is initial_fig
    assert mock_generate.call_count == 1

    # save() exports existing figure without displaying or invoking the LLM again
    out_file = tmp_path / "scatter.png"
    result.save(out_file)
    assert out_file.is_file()
    assert len(displayed) == 2
    assert mock_generate.call_count == 1
    assert render_calls == 1
    result.close()


def test_jupyter_display_emits_png_mime_bundle_without_matplotlib_inline(
    tmp_path: Path, monkeypatch
) -> None:
    import sys
    from types import ModuleType
    import vizora.execution as execution_mod

    class ZMQInteractiveShell:
        execution_count = 1

    class ColabShell(ZMQInteractiveShell):
        pass

    class TerminalInteractiveShell:
        pass

    active_shell: Any = ZMQInteractiveShell()
    published: list[tuple[Any, dict[str, Any]]] = []

    fake_ipython = ModuleType("IPython")
    fake_ipython.get_ipython = lambda: active_shell  # type: ignore[attr-defined]
    fake_display_mod = ModuleType("IPython.display")

    def _fake_display(obj: Any, **kwargs: Any) -> None:
        published.append((obj, kwargs))

    fake_display_mod.display = _fake_display  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "IPython", fake_ipython)
    monkeypatch.setitem(sys.modules, "IPython.display", fake_display_mod)

    assert execution_mod._is_jupyter_notebook() is True
    active_shell = ColabShell()
    assert execution_mod._is_jupyter_notebook() is True
    active_shell = TerminalInteractiveShell()
    assert execution_mod._is_jupyter_notebook() is False
    active_shell = None
    assert execution_mod._is_jupyter_notebook() is False

    # Simulate initial ai_chart() execution in a fresh Jupyter/Lab/Colab kernel
    active_shell = ZMQInteractiveShell()
    df = _sample_research_df()
    ai, mock_generate = _make_vizora_with_response(
        df,
        {"chart_type": "histogram", "x": "pm25"},
    )
    result = ai.ai_chart("Plot pm25 histogram")
    assert len(published) == 1
    payload, kwargs = published[0]
    assert kwargs.get("raw") is True
    assert isinstance(payload, dict)
    assert payload["image/png"].startswith(b"\x89PNG")
    assert result._repr_html_() == "<!-- vizora-chart-displayed -->"

    # Cell 2: explicit render() re-displays PNG MIME bundle without calling LLM
    ZMQInteractiveShell.execution_count = 2
    assert result.render() is None
    assert len(published) == 2
    assert published[1][0]["image/png"].startswith(b"\x89PNG")
    assert mock_generate.call_count == 1

    # save() exports without emitting display output or calling LLM
    result.save(tmp_path / "hist.png")
    assert len(published) == 2
    assert mock_generate.call_count == 1
    result.close()


def test_chart_exceptions_inherit_from_vizora_and_chart_error() -> None:
    assert issubclass(ChartSpecificationError, ChartError)
    assert issubclass(ChartExecutionError, ChartError)
    assert issubclass(ChartExportError, ChartError)
