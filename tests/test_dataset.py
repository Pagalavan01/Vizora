"""Comprehensive unit tests for Phase 2 dataset intelligence."""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from vizora import DatasetError, Vizora, analyze_dataframe


def _make_mocked_vizora(api_key: str = "unit-test-secret-key") -> tuple[Vizora, MagicMock]:
    """Create a Vizora instance whose provider client is mocked (no network calls)."""
    ai = Vizora(provider="google", model="gemini-4-hydrogen", api_key=api_key)
    mock_generate = MagicMock(side_effect=AssertionError("LLM must not be called"))
    ai._provider.generate_text = mock_generate  # type: ignore[method-assign]
    return ai, mock_generate


def test_numerical_dataset_profile() -> None:
    df = pd.DataFrame(
        {
            "temp": [10.0, 20.0, 30.0, 40.0],
            "count": [1, 2, 3, 4],
        }
    )
    profile = analyze_dataframe(df)

    assert profile.dimensions.rows == 4
    assert profile.dimensions.columns == 2
    assert profile.dimensions.total_cells == 8
    assert profile.metadata.numerical_columns == ["temp", "count"]
    assert profile.quality.total_missing == 0
    assert profile.quality.duplicate_rows == 0

    temp_stats = profile.numerical_summaries["temp"]
    assert temp_stats.count == 4
    assert temp_stats.mean == pytest.approx(25.0)
    assert temp_stats.std == pytest.approx(12.909944487)
    assert temp_stats.min == pytest.approx(10.0)
    assert temp_stats.q25 == pytest.approx(17.5)
    assert temp_stats.median == pytest.approx(25.0)
    assert temp_stats.q75 == pytest.approx(32.5)
    assert temp_stats.max == pytest.approx(40.0)


def test_categorical_dataset_profile() -> None:
    df = pd.DataFrame(
        {
            "city": pd.Series(["Delhi", "Mumbai", "Delhi", "Pune"], dtype="object"),
            "grade": pd.Series(["A", "B", "A", "A"], dtype="category"),
        }
    )
    profile = analyze_dataframe(df)

    assert profile.metadata.categorical_columns == ["city", "grade"]
    assert profile.numerical_summaries == {}

    city_summary = profile.categorical_summaries["city"]
    assert city_summary.count == 4
    assert city_summary.unique_count == 3
    assert city_summary.top == "Delhi"
    assert city_summary.top_frequency == 2
    assert city_summary.top_percentage == pytest.approx(50.0)
    assert city_summary.value_counts["Delhi"] == 2


def test_mixed_numerical_and_categorical_dataset() -> None:
    df = pd.DataFrame(
        {
            "pm25": [35.2, 80.5, 42.1],
            "station": ["North", "South", "North"],
        }
    )
    profile = analyze_dataframe(df)

    assert profile.metadata.column_names == ["pm25", "station"]
    assert profile.metadata.numerical_columns == ["pm25"]
    assert profile.metadata.categorical_columns == ["station"]
    assert "pm25" in profile.numerical_summaries
    assert "station" in profile.categorical_summaries


def test_dataset_with_missing_values() -> None:
    df = pd.DataFrame(
        {
            "x": [1.0, np.nan, 3.0, np.nan],
            "label": ["a", None, "a", "b"],
        }
    )
    profile = analyze_dataframe(df)

    assert profile.quality.total_missing == 3
    assert profile.quality.missing_percentage == pytest.approx(37.5)
    assert profile.quality.missing_by_column == {"x": 2, "label": 1}
    assert profile.quality.missing_percentage_by_column["x"] == pytest.approx(50.0)
    assert profile.quality.missing_percentage_by_column["label"] == pytest.approx(25.0)
    assert profile.numerical_summaries["x"].count == 2
    assert profile.numerical_summaries["x"].missing_count == 2


def test_dataset_with_duplicate_rows() -> None:
    df = pd.DataFrame(
        {
            "a": [1, 1, 2, 3],
            "b": ["x", "x", "y", "z"],
        }
    )
    profile = analyze_dataframe(df)

    assert profile.quality.duplicate_rows == 1
    assert profile.quality.duplicate_percentage == pytest.approx(25.0)


@pytest.mark.parametrize(
    "empty_df, expected_cols",
    [
        (pd.DataFrame(), 0),
        (pd.DataFrame({"num": pd.Series(dtype="float64"), "cat": pd.Series(dtype="object")}), 2),
    ],
)
def test_empty_dataframe_handled_without_zero_division(
    empty_df: pd.DataFrame, expected_cols: int
) -> None:
    profile = analyze_dataframe(empty_df)

    assert profile.dimensions.rows == 0
    assert profile.dimensions.columns == expected_cols
    assert profile.dimensions.total_cells == 0
    assert profile.quality.total_missing == 0
    assert profile.quality.missing_percentage == 0.0
    assert profile.quality.duplicate_rows == 0
    assert profile.quality.duplicate_percentage == 0.0
    assert json.loads(profile.to_json())


def test_constant_numerical_column() -> None:
    df = pd.DataFrame({"const": [7.0, 7.0, 7.0, 7.0]})
    profile = analyze_dataframe(df)
    stats = profile.numerical_summaries["const"]

    assert stats.mean == pytest.approx(7.0)
    assert stats.std == pytest.approx(0.0)
    assert stats.min == pytest.approx(7.0)
    assert stats.q25 == pytest.approx(7.0)
    assert stats.median == pytest.approx(7.0)
    assert stats.q75 == pytest.approx(7.0)
    assert stats.max == pytest.approx(7.0)


def test_datetime_columns_naive_tz_aware_and_unconverted_strings() -> None:
    df = pd.DataFrame(
        {
            "naive_dt": pd.to_datetime(["2025-01-01", "2025-01-03", None]),
            "utc_dt": pd.to_datetime(["2025-02-01", "2025-02-05", "2025-02-05"], utc=True),
            "date_text": ["2025-01-01", "2025-01-02", "2025-01-03"],
        }
    )
    profile = analyze_dataframe(df)

    assert profile.metadata.datetime_columns == ["naive_dt", "utc_dt"]
    # String dates must NOT be auto-converted into datetime columns.
    assert profile.metadata.categorical_columns == ["date_text"]

    naive_summary = profile.datetime_summaries["naive_dt"]
    assert naive_summary.count == 2
    assert naive_summary.missing_count == 1
    assert naive_summary.is_timezone_aware is False
    assert naive_summary.timezone is None
    assert naive_summary.min_date == "2025-01-01T00:00:00"
    assert naive_summary.max_date == "2025-01-03T00:00:00"

    utc_summary = profile.datetime_summaries["utc_dt"]
    assert utc_summary.is_timezone_aware is True
    assert utc_summary.timezone == "UTC"
    assert utc_summary.unique_count == 2


def test_boolean_columns_classified_and_summarized() -> None:
    df = pd.DataFrame({"is_valid": [True, False, True, True]})
    profile = analyze_dataframe(df)

    assert profile.metadata.boolean_columns == ["is_valid"]
    assert profile.metadata.numerical_columns == []
    assert "is_valid" in profile.categorical_summaries
    bool_summary = profile.categorical_summaries["is_valid"]
    assert bool_summary.top is True
    assert bool_summary.top_frequency == 3


def test_pandas_nullable_dtypes() -> None:
    df = pd.DataFrame(
        {
            "nullable_int": pd.Series([10, 20, pd.NA], dtype="Int64"),
            "nullable_float": pd.Series([1.5, np.inf, pd.NA], dtype="Float64"),
            "nullable_bool": pd.Series([True, pd.NA, False], dtype="boolean"),
            "nullable_str": pd.Series(["alpha", "beta", pd.NA], dtype="string"),
        }
    )
    profile = analyze_dataframe(df)

    assert profile.metadata.numerical_columns == ["nullable_int", "nullable_float"]
    assert profile.metadata.boolean_columns == ["nullable_bool"]
    assert profile.metadata.categorical_columns == ["nullable_str"]
    assert profile.numerical_summaries["nullable_int"].mean == pytest.approx(15.0)
    assert profile.numerical_summaries["nullable_float"].infinite_count == 1
    assert json.loads(profile.to_json())


def test_high_cardinality_categorical_truncation() -> None:
    df = pd.DataFrame({"sample_id": [f"id_{i}" for i in range(50)]})
    profile = analyze_dataframe(df, max_categories=5)
    summary = profile.categorical_summaries["sample_id"]

    assert summary.unique_count == 50
    assert len(summary.value_counts) == 5
    assert summary.is_truncated is True
    assert summary.omitted_unique_count == 45


@pytest.mark.parametrize(
    "bad_input",
    [None, {"a": [1, 2]}, [1, 2, 3], "not a dataframe", 42],
)
def test_invalid_input_types_raise_dataset_error(bad_input: object) -> None:
    ai, _ = _make_mocked_vizora()

    with pytest.raises(DatasetError):
        ai.load_data(bad_input)  # type: ignore[arg-type]


def test_json_serialization_handles_nan_inf_numpy_and_timestamps() -> None:
    df = pd.DataFrame(
        {
            "val": [1.0, np.inf, -np.inf, np.nan],
            "ts": pd.to_datetime(["2025-03-01", "2025-03-02", None, "2025-03-04"]),
        }
    )
    profile = analyze_dataframe(df)
    summary_dict = profile.to_dict()
    serialized = json.dumps(summary_dict, allow_nan=False)
    decoded = json.loads(serialized)

    assert decoded["dimensions"]["rows"] == 4
    assert decoded["numerical_summaries"]["val"]["max"] == "Infinity"
    assert decoded["numerical_summaries"]["val"]["min"] == "-Infinity"
    assert decoded["numerical_summaries"]["val"]["mean"] is None


def test_loading_second_dataset_replaces_previous_state() -> None:
    ai, _ = _make_mocked_vizora()
    df1 = pd.DataFrame({"a": [1, 2]})
    df2 = pd.DataFrame({"b": ["x", "y", "z"], "c": [10, 20, 30]})

    ai.load_data(df1)
    assert ai.dataset_profile.dimensions.rows == 2
    assert ai.dataset_profile.metadata.column_names == ["a"]

    ai.load_data(df2)
    assert ai.dataset_profile.dimensions.rows == 3
    assert ai.dataset_profile.metadata.column_names == ["b", "c"]
    assert list(ai.data.columns) == ["b", "c"]


def test_load_data_does_not_modify_or_share_original_dataframe() -> None:
    ai, _ = _make_mocked_vizora()
    original = pd.DataFrame({"val": [1.0, np.nan, 3.0], "grp": ["a", "a", "b"]})
    snapshot = original.copy(deep=True)

    ai.load_data(original)
    pd.testing.assert_frame_equal(original, snapshot)

    # Mutating the caller's DataFrame later must not affect Vizora's stored copy.
    original.loc[0, "val"] = 999.0
    assert ai.data.loc[0, "val"] == pytest.approx(1.0)


def test_load_data_and_context_never_trigger_llm_or_leak_rows_or_secrets() -> None:
    secret = "super-secret-key-should-never-appear"
    ai, mock_generate = _make_mocked_vizora(api_key=secret)
    df = pd.DataFrame(
        {
            "patient_secret_id": [
                "ROW_VAL_ALPHA_001",
                "ROW_VAL_BETA_002",
                "ROW_VAL_GAMMA_003",
                "ROW_VAL_DELTA_004",
                "ROW_VAL_EPSILON_005",
            ],
            "measurement": [10.0, 23.456, 50.0, 77.891, 90.0],
        }
    )

    profile = ai.load_data(df)
    summary = ai.get_dataset_summary()
    context = ai.get_llm_context(focus="measurement")

    mock_generate.assert_not_called()
    assert profile.dimensions.rows == 5
    assert summary["dimensions"]["rows"] == 5
    assert secret not in context
    assert "measurement" in context
    assert "Duplicate Rows: 0" in context
    assert "Total Missing Values: 0" in context
    # Individual raw rows and all-unique identifier values must not be dumped.
    assert "ROW_VAL_ALPHA_001" not in context
    assert "23.456" not in context
    assert "77.891" not in context


def test_accessing_dataset_before_load_data_raises_dataset_error() -> None:
    ai, _ = _make_mocked_vizora()

    assert ai.has_data is False
    with pytest.raises(DatasetError):
        _ = ai.data
    with pytest.raises(DatasetError):
        _ = ai.dataset_profile
    with pytest.raises(DatasetError):
        ai.get_dataset_summary()
    with pytest.raises(DatasetError):
        ai.get_llm_context()


def test_complete_local_analysis_without_credentials(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    ai = Vizora()
    assert ai.has_credentials is False

    df = pd.DataFrame(
        {
            "reading": [10.0, 20.0, None, 40.0],
            "site": ["north", "south", "north", "east"],
        }
    )
    profile = ai.load_data(df)
    summary = ai.get_dataset_summary()
    context = ai.get_llm_context(focus="reading")

    assert ai.has_data is True
    assert profile.dimensions.rows == 4
    assert summary["numerical_summaries"]["reading"]["mean"] == pytest.approx(23.333333333)
    assert "reading" in context
    assert "site" in context


def test_duplicate_column_labels_preserve_all_metadata_and_summaries() -> None:
    df = pd.DataFrame(
        [[1.0, 100.0], [2.0, 200.0], [3.0, np.nan]],
        columns=["score", "score"],
    )
    profile = analyze_dataframe(df)

    assert profile.dimensions.columns == 2
    assert len(profile.metadata.column_ids) == 2
    assert len(set(profile.metadata.column_ids)) == 2
    assert profile.metadata.column_labels == ["score", "score"]
    assert len(profile.metadata.columns) == 2
    assert len(profile.metadata.dtypes) == 2
    assert len(profile.quality.missing_by_column) == 2
    assert len(profile.numerical_summaries) == 2

    matches = profile.get_columns("score")
    assert len(matches) == 2
    assert matches[0].position == 0
    assert matches[1].position == 1
    assert profile.numerical_summaries[matches[0].column_id].mean == pytest.approx(2.0)
    assert profile.numerical_summaries[matches[1].column_id].mean == pytest.approx(150.0)
    assert profile.numerical_summaries[matches[1].column_id].missing_count == 1

    # Ambiguous lookup by duplicate label should prompt for column_id; column_id lookup succeeds.
    with pytest.raises(DatasetError):
        profile.get_column("score")
    assert profile.get_column(matches[0].column_id).position == 0

    decoded = json.loads(profile.to_json())
    assert len(decoded["numerical_summaries"]) == 2
    context = profile.to_llm_context()
    assert matches[0].column_id in context
    assert matches[1].column_id in context


def test_colliding_int_and_str_column_labels_do_not_overwrite() -> None:
    df = pd.DataFrame(
        [[10, "alpha"], [20, "beta"], [30, "alpha"]],
        columns=[1, "1"],
    )
    profile = analyze_dataframe(df)

    assert profile.dimensions.columns == 2
    assert profile.metadata.column_labels == [1, "1"]
    assert type(profile.metadata.column_labels[0]) is int
    assert type(profile.metadata.column_labels[1]) is str
    assert len(profile.metadata.columns) == 2
    assert len(profile.numerical_summaries) == 1
    assert len(profile.categorical_summaries) == 1

    int_col = profile.get_column(1)
    str_col = profile.get_column("1")
    assert int_col.column_id != str_col.column_id
    assert int_col.kind == "numerical"
    assert str_col.kind == "categorical"
    assert profile.numerical_summaries[int_col.column_id].mean == pytest.approx(20.0)
    assert profile.categorical_summaries[str_col.column_id].top == "alpha"

    decoded = json.loads(profile.to_json())
    assert len(decoded["metadata"]["columns"]) == 2
    context = profile.to_llm_context()
    assert int_col.column_id in context
    assert str_col.column_id in context


def test_adversarial_collision_with_disambiguated_column_name() -> None:
    df = pd.DataFrame(
        [[1, 2, 3]],
        columns=["x", "x", "x [col 0]"],
    )
    profile = analyze_dataframe(df)

    assert len(profile.metadata.column_ids) == 3
    assert len(set(profile.metadata.column_ids)) == 3
    assert len(profile.numerical_summaries) == 3
    assert profile.get_column("x [col 0]").position == 2
    assert json.loads(profile.to_json())


def test_load_data_output_is_compact_and_separates_detailed_stats() -> None:
    ai, mock_generate = _make_mocked_vizora()
    df = pd.DataFrame(
        {
            "pm25": [10.0, 20.0, np.nan, 10.0],
            "station<tag>": ["North", "South", "North", "North"],
        }
    )
    # Add a duplicate row so duplicate count is non-zero
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)

    profile = ai.load_data(df)
    text_output = repr(profile)
    html_output = profile._repr_html_()

    mock_generate.assert_not_called()
    assert str(profile) == text_output

    # Text fallback checks
    assert "Dataset loaded (5 rows x 2 columns)" in text_output
    assert "Total missing values: 1" in text_output
    assert "Duplicate rows: 2" in text_output
    assert "pm25 (float64): missing=1" in text_output
    assert "station<tag> (object): missing=0" in text_output
    assert "numerical_summaries" not in text_output
    assert "q25=" not in text_output
    assert "value_counts" not in text_output

    # HTML representation checks
    assert "Dataset loaded" in html_output
    assert "5 rows" in html_output
    assert "2 columns" in html_output
    assert "station&lt;tag&gt;" in html_output
    assert "pm25" in html_output
    assert "float64" in html_output
    assert "numerical_summaries" not in html_output
    assert "categorical_summaries" not in html_output

    # Detailed info remains accessible via existing methods and properties
    assert profile.numerical_summaries["pm25"].mean == pytest.approx(12.5)
    assert ai.get_dataset_summary()["dimensions"]["rows"] == 5
    assert "pm25" in ai.get_llm_context()


def test_empty_column_dataframe_compact_overview() -> None:
    profile = analyze_dataframe(pd.DataFrame())
    text_output = str(profile)
    html_output = profile._repr_html_()

    assert "0 rows x 0 columns" in text_output
    assert "Columns: (none)" in text_output
    assert "No columns in dataset" in html_output
