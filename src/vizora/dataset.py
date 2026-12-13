"""Local dataset inspection, profiling, and LLM context preparation for Vizora."""

from __future__ import annotations

import datetime as dt
import html
import json
import math
import warnings
from dataclasses import asdict, dataclass, is_dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

from vizora.exceptions import DatasetError

ColumnKind = Literal["numerical", "categorical", "datetime", "boolean", "other"]

DEFAULT_MAX_CATEGORICAL_VALUES = 10
DEFAULT_LLM_MAX_COLUMNS = 30
DEFAULT_LLM_MAX_CATEGORIES = 5


def _is_missing_scalar(value: Any) -> bool:
    """Return True if a scalar value represents a missing/NA value."""
    if value is None or value is pd.NA or value is pd.NaT:
        return True
    try:
        result = pd.isna(value)
    except (TypeError, ValueError):
        return False
    return isinstance(result, (bool, np.bool_)) and bool(result)


def _to_json_safe(value: Any) -> Any:
    """Recursively convert NumPy, Pandas, and non-finite values to JSON-safe types."""
    if is_dataclass(value) and not isinstance(value, type):
        return _to_json_safe(asdict(value))
    if isinstance(value, dict):
        return {str(k): _to_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json_safe(item) for item in value]
    if _is_missing_scalar(value):
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        numeric = float(value)
        if math.isnan(numeric):
            return None
        if math.isinf(numeric):
            return "Infinity" if numeric > 0 else "-Infinity"
        return numeric
    if isinstance(value, (pd.Timestamp, dt.datetime, dt.date)):
        return value.isoformat()
    if isinstance(value, (pd.Timedelta, dt.timedelta, np.timedelta64)):
        return str(value)
    if isinstance(value, str):
        return value
    return str(value)


def _safe_float(value: Any) -> float | None:
    """Convert a scalar numeric stat to float, preserving inf and mapping NaN/NA to None."""
    if _is_missing_scalar(value):
        return None
    numeric = float(value)
    if math.isnan(numeric):
        return None
    return numeric


def _safe_percentage(part: int, total: int, precision: int = 4) -> float:
    """Compute percentage safely without raising ZeroDivisionError."""
    if total <= 0:
        return 0.0
    return round((part / total) * 100.0, precision)


def _classify_series_kind(series: pd.Series) -> ColumnKind:
    """Classify a Pandas Series into a high-level Vizora column kind."""
    dtype = series.dtype
    # Check boolean before numeric because Pandas considers bool dtypes numeric.
    if pd.api.types.is_bool_dtype(dtype):
        return "boolean"
    if pd.api.types.is_datetime64_any_dtype(dtype) or isinstance(
        dtype, pd.DatetimeTZDtype
    ):
        return "datetime"
    if (
        pd.api.types.is_complex_dtype(dtype)
        or pd.api.types.is_timedelta64_dtype(dtype)
        or isinstance(dtype, (pd.IntervalDtype, pd.PeriodDtype))
    ):
        return "other"
    if pd.api.types.is_numeric_dtype(dtype):
        return "numerical"
    if (
        isinstance(dtype, pd.CategoricalDtype)
        or pd.api.types.is_string_dtype(dtype)
        or pd.api.types.is_object_dtype(dtype)
    ):
        return "categorical"
    return "other"


def _compute_value_counts(series: pd.Series) -> pd.Series:
    """Compute descending non-null value counts, handling unhashable objects safely."""
    non_null = series.dropna()
    if non_null.empty:
        return pd.Series(dtype="int64")
    try:
        counts = non_null.value_counts(dropna=True)
    except TypeError:
        counts = non_null.map(repr).value_counts(dropna=True)
    if isinstance(series.dtype, pd.CategoricalDtype):
        counts = counts[counts > 0]
    return counts


def _count_duplicate_rows(df: pd.DataFrame) -> int:
    """Count duplicate rows, falling back cleanly if unhashable objects exist."""
    if df.empty or df.shape[1] == 0:
        return 0
    try:
        return int(df.duplicated().sum())
    except TypeError:
        normalized = df.copy()
        for idx in range(normalized.shape[1]):
            col_series = normalized.iloc[:, idx]
            if pd.api.types.is_object_dtype(col_series.dtype):
                normalized.iloc[:, idx] = col_series.map(
                    lambda v: v if _is_missing_scalar(v) else repr(v)
                )
        return int(normalized.duplicated().sum())


def _assign_column_ids(columns: pd.Index) -> list[str]:
    """Generate unique, stable string identifiers for every DataFrame column."""
    base_names = [str(col) for col in columns]
    counts: dict[str, int] = {}
    for name in base_names:
        counts[name] = counts.get(name, 0) + 1

    # Reserve non-colliding names first so disambiguated IDs can never clash.
    used_ids: set[str] = {name for name, count in counts.items() if count == 1}
    assigned: list[str] = []

    for idx, base in enumerate(base_names):
        if counts[base] == 1:
            assigned.append(base)
            continue

        candidate = f"{base} [col {idx}]"
        disambiguator = 1
        while candidate in used_ids:
            candidate = f"{base} [col {idx}_{disambiguator}]"
            disambiguator += 1
        used_ids.add(candidate)
        assigned.append(candidate)

    return assigned


def _label_matches(info: ColumnInfo, target: Any) -> bool:
    """Match an original Pandas column label while distinguishing e.g. 1 vs '1' vs True."""
    return type(info.label) is type(target) and info.label == target


@dataclass(frozen=True)
class DatasetDimensions:
    """Row, column, and cell counts for a dataset."""

    rows: int
    columns: int
    total_cells: int


@dataclass(frozen=True)
class ColumnInfo:
    """Structural and missingness metadata for a single dataset column."""

    column_id: str
    name: str
    label: Any
    position: int
    dtype: str
    kind: ColumnKind
    non_null_count: int
    missing_count: int
    missing_percentage: float
    unique_count: int


@dataclass(frozen=True)
class DatasetMetadata:
    """Organized column classifications and schema metadata."""

    column_ids: list[str]
    column_names: list[str]
    column_labels: list[Any]
    dtypes: dict[str, str]
    numerical_columns: list[str]
    categorical_columns: list[str]
    datetime_columns: list[str]
    boolean_columns: list[str]
    other_columns: list[str]
    columns: dict[str, ColumnInfo]

    def get_columns(self, label_or_id: Any) -> list[ColumnInfo]:
        """Return matching ColumnInfo entries by exact original label or column_id."""
        exact = [
            info for info in self.columns.values() if _label_matches(info, label_or_id)
        ]
        if exact:
            return exact
        if isinstance(label_or_id, str) and label_or_id in self.columns:
            return [self.columns[label_or_id]]
        return []


@dataclass(frozen=True)
class DataQualitySummary:
    """Missing-value and duplicate-row metrics calculated locally."""

    total_missing: int
    missing_percentage: float
    missing_by_column: dict[str, int]
    missing_percentage_by_column: dict[str, float]
    duplicate_rows: int
    duplicate_percentage: float


@dataclass(frozen=True)
class NumericalSummary:
    """Descriptive statistics for a numerical column."""

    column: str
    label: Any
    count: int
    missing_count: int
    infinite_count: int
    mean: float | None
    std: float | None
    min: float | None
    q25: float | None
    median: float | None
    q75: float | None
    max: float | None


@dataclass(frozen=True)
class CategoricalSummary:
    """Descriptive summary for a categorical, string, object, or boolean column."""

    column: str
    label: Any
    count: int
    missing_count: int
    unique_count: int
    top: Any
    top_frequency: int | None
    top_percentage: float | None
    value_counts: dict[str, int]
    is_truncated: bool
    omitted_unique_count: int


@dataclass(frozen=True)
class DatetimeSummary:
    """Range and timezone metadata for a datetime column."""

    column: str
    label: Any
    count: int
    missing_count: int
    unique_count: int
    min_date: str | None
    max_date: str | None
    timezone: str | None
    is_timezone_aware: bool


@dataclass(frozen=True)
class DatasetProfile:
    """Unified, JSON-serializable analytical summary of a loaded DataFrame."""

    dimensions: DatasetDimensions
    metadata: DatasetMetadata
    quality: DataQualitySummary
    numerical_summaries: dict[str, NumericalSummary]
    categorical_summaries: dict[str, CategoricalSummary]
    datetime_summaries: dict[str, DatetimeSummary]

    def get_columns(self, label_or_id: Any) -> list[ColumnInfo]:
        """Return matching ColumnInfo entries by exact original label or column_id."""
        return self.metadata.get_columns(label_or_id)

    def get_column(self, label_or_id: Any) -> ColumnInfo:
        """Return a single ColumnInfo by exact label or unique column_id."""
        matches = self.get_columns(label_or_id)
        if not matches:
            raise DatasetError(f"Column not found: {label_or_id!r}.")
        if len(matches) > 1:
            ids = ", ".join(m.column_id for m in matches)
            raise DatasetError(
                f"Column label {label_or_id!r} matches multiple columns ({ids}); "
                "look up by column_id instead."
            )
        return matches[0]

    def to_dict(self) -> dict[str, Any]:
        """Convert the complete dataset profile to a JSON-compatible dictionary."""
        return _to_json_safe(self)

    def to_json(self, indent: int = 2) -> str:
        """Serialize the dataset profile as strict JSON without non-standard NaN/Inf."""
        return json.dumps(self.to_dict(), indent=indent, allow_nan=False)

    def to_llm_context(
        self,
        focus: str | None = None,
        max_columns: int = DEFAULT_LLM_MAX_COLUMNS,
        max_categories: int = DEFAULT_LLM_MAX_CATEGORIES,
    ) -> str:
        """Format calculated metadata and summaries into privacy-conscious LLM context."""
        return format_llm_context(
            self,
            focus=focus,
            max_columns=max_columns,
            max_categories=max_categories,
        )

    def _format_text_overview(self) -> str:
        """Return a concise, human-readable overview of the loaded dataset."""
        dims = self.dimensions
        qual = self.quality
        lines = [
            f"Dataset loaded ({dims.rows} rows x {dims.columns} columns)",
            f"Total missing values: {qual.total_missing} | Duplicate rows: {qual.duplicate_rows}",
        ]
        if dims.columns == 0:
            lines.append("Columns: (none)")
            return "\n".join(lines)

        lines.append("Columns:")
        for col_id in self.metadata.column_ids:
            info = self.metadata.columns[col_id]
            lines.append(f"  - {info.column_id} ({info.dtype}): missing={info.missing_count}")
        return "\n".join(lines)

    def __str__(self) -> str:
        return self._format_text_overview()

    def __repr__(self) -> str:
        return self._format_text_overview()

    def _repr_html_(self) -> str:
        """Return a compact, research-friendly HTML overview for Jupyter notebooks."""
        dims = self.dimensions
        qual = self.quality
        rows_html: list[str] = []
        for col_id in self.metadata.column_ids:
            info = self.metadata.columns[col_id]
            rows_html.append(
                "<tr>"
                f"<td style='padding:4px 10px;border-top:1px solid #e2e8f0;'><code>{html.escape(info.column_id)}</code></td>"
                f"<td style='padding:4px 10px;border-top:1px solid #e2e8f0;'>{html.escape(info.dtype)}</td>"
                f"<td style='padding:4px 10px;border-top:1px solid #e2e8f0;text-align:right;'>{info.missing_count}</td>"
                "</tr>"
            )

        table_html = (
            "<table style='border-collapse:collapse;width:100%;font-size:13px;margin-top:8px;'>"
            "<thead><tr>"
            "<th style='text-align:left;padding:4px 10px;border-bottom:1px solid #cbd5e0;'>Column</th>"
            "<th style='text-align:left;padding:4px 10px;border-bottom:1px solid #cbd5e0;'>Type</th>"
            "<th style='text-align:right;padding:4px 10px;border-bottom:1px solid #cbd5e0;'>Missing</th>"
            "</tr></thead>"
            f"<tbody>{''.join(rows_html)}</tbody>"
            "</table>"
            if rows_html
            else "<div style='color:#4a5568;font-size:13px;margin-top:6px;'>No columns in dataset.</div>"
        )

        return (
            "<div style='border:1px solid #e2e8f0;border-radius:6px;padding:10px 14px;"
            "margin:6px 0;max-width:680px;font-family:sans-serif;'>"
            "<div style='font-weight:600;color:#1a202c;margin-bottom:4px;'>"
            "Dataset loaded"
            "</div>"
            "<div style='font-size:13px;color:#2d3748;'>"
            f"<strong>Dimensions:</strong> {dims.rows} rows &times; {dims.columns} columns &nbsp;|&nbsp; "
            f"<strong>Total missing:</strong> {qual.total_missing} &nbsp;|&nbsp; "
            f"<strong>Duplicate rows:</strong> {qual.duplicate_rows}"
            "</div>"
            f"{table_html}"
            "</div>"
        )


def _summarize_numerical(
    column_id: str,
    label: Any,
    series: pd.Series,
) -> NumericalSummary:
    """Compute descriptive statistics for a numerical column without altering data."""
    missing_count = int(series.isna().sum())
    non_null = series.dropna()
    count = int(len(non_null))

    if count == 0:
        return NumericalSummary(
            column=column_id,
            label=label,
            count=0,
            missing_count=missing_count,
            infinite_count=0,
            mean=None,
            std=None,
            min=None,
            q25=None,
            median=None,
            q75=None,
            max=None,
        )

    float_series = non_null.astype("float64")
    infinite_count = int(np.isinf(float_series.to_numpy()).sum())

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        quantiles = float_series.quantile([0.25, 0.5, 0.75])
        mean_val = float_series.mean()
        std_val = float_series.std()
        min_val = float_series.min()
        max_val = float_series.max()

    return NumericalSummary(
        column=column_id,
        label=label,
        count=count,
        missing_count=missing_count,
        infinite_count=infinite_count,
        mean=_safe_float(mean_val),
        std=_safe_float(std_val),
        min=_safe_float(min_val),
        q25=_safe_float(quantiles.loc[0.25]),
        median=_safe_float(quantiles.loc[0.5]),
        q75=_safe_float(quantiles.loc[0.75]),
        max=_safe_float(max_val),
    )


def _summarize_categorical(
    column_id: str,
    label: Any,
    series: pd.Series,
    max_categories: int = DEFAULT_MAX_CATEGORICAL_VALUES,
) -> CategoricalSummary:
    """Compute frequency summary for categorical, string, object, or boolean columns."""
    missing_count = int(series.isna().sum())
    count = int(len(series) - missing_count)
    counts = _compute_value_counts(series)
    unique_count = int(len(counts))

    if count == 0 or counts.empty:
        return CategoricalSummary(
            column=column_id,
            label=label,
            count=count,
            missing_count=missing_count,
            unique_count=0,
            top=None,
            top_frequency=None,
            top_percentage=None,
            value_counts={},
            is_truncated=False,
            omitted_unique_count=0,
        )

    top_value = _to_json_safe(counts.index[0])
    top_freq = int(counts.iloc[0])
    top_pct = _safe_percentage(top_freq, count)

    limited = counts.iloc[:max_categories]
    distribution = {str(_to_json_safe(idx)): int(freq) for idx, freq in limited.items()}
    is_truncated = unique_count > max_categories
    omitted = max(0, unique_count - max_categories)

    return CategoricalSummary(
        column=column_id,
        label=label,
        count=count,
        missing_count=missing_count,
        unique_count=unique_count,
        top=top_value,
        top_frequency=top_freq,
        top_percentage=top_pct,
        value_counts=distribution,
        is_truncated=is_truncated,
        omitted_unique_count=omitted,
    )


def _summarize_datetime(
    column_id: str,
    label: Any,
    series: pd.Series,
) -> DatetimeSummary:
    """Compute range and timezone metadata for a datetime column."""
    missing_count = int(series.isna().sum())
    non_null = series.dropna()
    count = int(len(non_null))
    tz = getattr(series.dtype, "tz", None)
    is_tz_aware = tz is not None
    tz_name = str(tz) if tz is not None else None

    if count == 0:
        return DatetimeSummary(
            column=column_id,
            label=label,
            count=0,
            missing_count=missing_count,
            unique_count=0,
            min_date=None,
            max_date=None,
            timezone=tz_name,
            is_timezone_aware=is_tz_aware,
        )

    return DatetimeSummary(
        column=column_id,
        label=label,
        count=count,
        missing_count=missing_count,
        unique_count=int(non_null.nunique(dropna=True)),
        min_date=pd.Timestamp(non_null.min()).isoformat(),
        max_date=pd.Timestamp(non_null.max()).isoformat(),
        timezone=tz_name,
        is_timezone_aware=is_tz_aware,
    )


def analyze_dataframe(
    df: pd.DataFrame,
    max_categories: int = DEFAULT_MAX_CATEGORICAL_VALUES,
) -> DatasetProfile:
    """Inspect a Pandas DataFrame locally and return a structured DatasetProfile.

    Args:
        df: Input Pandas DataFrame to profile. The DataFrame is never modified.
        max_categories: Maximum number of distinct values retained in each
            categorical column's frequency distribution.

    Raises:
        DatasetError: If `df` is not a Pandas DataFrame or `max_categories < 1`.
    """
    if not isinstance(df, pd.DataFrame):
        raise DatasetError(
            f"Expected a pandas.DataFrame, got {type(df).__name__}."
        )
    if max_categories < 1:
        raise DatasetError("max_categories must be at least 1.")

    rows, cols = df.shape
    total_cells = int(rows * cols)
    dimensions = DatasetDimensions(rows=int(rows), columns=int(cols), total_cells=total_cells)

    column_ids = _assign_column_ids(df.columns)
    column_names: list[str] = []
    column_labels: list[Any] = []
    dtypes: dict[str, str] = {}
    numerical_columns: list[str] = []
    categorical_columns: list[str] = []
    datetime_columns: list[str] = []
    boolean_columns: list[str] = []
    other_columns: list[str] = []
    columns_info: dict[str, ColumnInfo] = {}

    missing_by_column: dict[str, int] = {}
    missing_pct_by_column: dict[str, float] = {}
    numerical_summaries: dict[str, NumericalSummary] = {}
    categorical_summaries: dict[str, CategoricalSummary] = {}
    datetime_summaries: dict[str, DatetimeSummary] = {}

    kind_buckets: dict[ColumnKind, list[str]] = {
        "numerical": numerical_columns,
        "categorical": categorical_columns,
        "datetime": datetime_columns,
        "boolean": boolean_columns,
        "other": other_columns,
    }

    for idx, (raw_label, col_id) in enumerate(zip(df.columns, column_ids)):
        col_name = str(raw_label)
        series = df.iloc[:, idx]
        kind = _classify_series_kind(series)
        dtype_str = str(series.dtype)

        missing_count = int(series.isna().sum())
        non_null_count = int(rows - missing_count)
        missing_pct = _safe_percentage(missing_count, rows)

        if kind in {"categorical", "boolean"}:
            cat_summary = _summarize_categorical(
                col_id, raw_label, series, max_categories=max_categories
            )
            unique_count = cat_summary.unique_count
            categorical_summaries[col_id] = cat_summary
        elif kind == "numerical":
            num_summary = _summarize_numerical(col_id, raw_label, series)
            numerical_summaries[col_id] = num_summary
            unique_count = int(series.dropna().nunique(dropna=True)) if non_null_count else 0
        elif kind == "datetime":
            dt_summary = _summarize_datetime(col_id, raw_label, series)
            datetime_summaries[col_id] = dt_summary
            unique_count = dt_summary.unique_count
        else:
            try:
                unique_count = int(series.dropna().nunique(dropna=True)) if non_null_count else 0
            except TypeError:
                unique_count = int(series.dropna().map(repr).nunique())

        column_names.append(col_name)
        column_labels.append(raw_label)
        dtypes[col_id] = dtype_str
        kind_buckets[kind].append(col_id)
        columns_info[col_id] = ColumnInfo(
            column_id=col_id,
            name=col_name,
            label=raw_label,
            position=idx,
            dtype=dtype_str,
            kind=kind,
            non_null_count=non_null_count,
            missing_count=missing_count,
            missing_percentage=missing_pct,
            unique_count=unique_count,
        )
        missing_by_column[col_id] = missing_count
        missing_pct_by_column[col_id] = missing_pct

    total_missing = int(sum(missing_by_column.values()))
    duplicate_rows = _count_duplicate_rows(df)

    quality = DataQualitySummary(
        total_missing=total_missing,
        missing_percentage=_safe_percentage(total_missing, total_cells),
        missing_by_column=missing_by_column,
        missing_percentage_by_column=missing_pct_by_column,
        duplicate_rows=duplicate_rows,
        duplicate_percentage=_safe_percentage(duplicate_rows, rows),
    )

    metadata = DatasetMetadata(
        column_ids=column_ids,
        column_names=column_names,
        column_labels=column_labels,
        dtypes=dtypes,
        numerical_columns=numerical_columns,
        categorical_columns=categorical_columns,
        datetime_columns=datetime_columns,
        boolean_columns=boolean_columns,
        other_columns=other_columns,
        columns=columns_info,
    )

    return DatasetProfile(
        dimensions=dimensions,
        metadata=metadata,
        quality=quality,
        numerical_summaries=numerical_summaries,
        categorical_summaries=categorical_summaries,
        datetime_summaries=datetime_summaries,
    )


def _format_stat_value(value: float | None) -> str:
    """Format a statistical float cleanly for LLM context text."""
    if value is None:
        return "N/A"
    if math.isinf(value):
        return "Infinity" if value > 0 else "-Infinity"
    return f"{value:.4g}"


def _prioritize_columns(
    column_names: list[str],
    focus: str | None,
    max_columns: int,
) -> tuple[list[str], int]:
    """Select up to `max_columns` columns, prioritizing names relevant to `focus`."""
    if len(column_names) <= max_columns:
        return column_names, 0
    if not focus or not focus.strip():
        return column_names[:max_columns], len(column_names) - max_columns

    tokens = [tok.strip().lower() for tok in focus.replace(",", " ").split() if tok.strip()]
    prioritized = [c for c in column_names if any(t in c.lower() for t in tokens)]
    remaining = [c for c in column_names if c not in prioritized]
    selected = (prioritized + remaining)[:max_columns]
    return selected, len(column_names) - len(selected)


def format_llm_context(
    profile: DatasetProfile,
    focus: str | None = None,
    max_columns: int = DEFAULT_LLM_MAX_COLUMNS,
    max_categories: int = DEFAULT_LLM_MAX_CATEGORIES,
) -> str:
    """Format a DatasetProfile into compact, privacy-conscious analytical context.

    No raw dataset rows, API keys, or environment secrets are included.
    """
    if max_columns < 1 or max_categories < 1:
        raise DatasetError("max_columns and max_categories must be at least 1.")

    dims = profile.dimensions
    meta = profile.metadata
    qual = profile.quality

    lines: list[str] = [
        "### Dataset Overview",
        f"- Rows: {dims.rows}",
        f"- Columns: {dims.columns}",
        f"- Total Cells: {dims.total_cells}",
        f"- Total Missing Values: {qual.total_missing} ({qual.missing_percentage:.2f}%)",
        f"- Duplicate Rows: {qual.duplicate_rows} ({qual.duplicate_percentage:.2f}%)",
    ]
    if focus and focus.strip():
        lines.append(f"- Analytical Focus: {focus.strip()}")

    if dims.columns == 0:
        lines.append("\nNo columns are present in this dataset.")
        return "\n".join(lines)

    selected_cols, omitted_cols = _prioritize_columns(
        meta.column_ids, focus=focus, max_columns=max_columns
    )
    selected_set = set(selected_cols)

    lines.append("\n### Column Schema")
    for col_id in selected_cols:
        info = meta.columns[col_id]
        label_note = (
            f"label={info.label!r} <{type(info.label).__name__}>, "
            if info.column_id != info.name or not isinstance(info.label, str)
            else ""
        )
        lines.append(
            f"- {col_id} ({label_note}{info.kind}, dtype={info.dtype}): "
            f"non_null={info.non_null_count}, missing={info.missing_count} "
            f"({info.missing_percentage:.2f}%), unique={info.unique_count}"
        )
    if omitted_cols > 0:
        lines.append(f"- ... ({omitted_cols} additional columns omitted for brevity)")

    num_cols = [c for c in meta.numerical_columns if c in selected_set]
    if num_cols:
        lines.append("\n### Numerical Summaries")
        for col_name in num_cols:
            s = profile.numerical_summaries[col_name]
            inf_note = f", infinite={s.infinite_count}" if s.infinite_count else ""
            lines.append(
                f"- {col_name}: count={s.count}, missing={s.missing_count}{inf_note}, "
                f"mean={_format_stat_value(s.mean)}, std={_format_stat_value(s.std)}, "
                f"min={_format_stat_value(s.min)}, 25%={_format_stat_value(s.q25)}, "
                f"median={_format_stat_value(s.median)}, 75%={_format_stat_value(s.q75)}, "
                f"max={_format_stat_value(s.max)}"
            )

    cat_cols = [
        c for c in (meta.categorical_columns + meta.boolean_columns) if c in selected_set
    ]
    if cat_cols:
        lines.append("\n### Categorical & Boolean Summaries")
        for col_name in cat_cols:
            s = profile.categorical_summaries[col_name]
            if s.count > 1 and s.unique_count == s.count:
                lines.append(
                    f"- {col_name}: count={s.count}, missing={s.missing_count}, "
                    f"unique={s.unique_count} (all values unique; sample values omitted)"
                )
                continue

            top_items = list(s.value_counts.items())[:max_categories]
            dist_str = ", ".join(f"{k!r}: {v}" for k, v in top_items) if top_items else "none"
            extra = s.unique_count - len(top_items)
            extra_note = f" (+{extra} more)" if extra > 0 else ""
            top_desc = (
                f"{s.top!r} ({s.top_frequency}, {s.top_percentage:.2f}%)"
                if s.top_frequency is not None and s.top_percentage is not None
                else "N/A"
            )
            lines.append(
                f"- {col_name}: count={s.count}, missing={s.missing_count}, "
                f"unique={s.unique_count}, top={top_desc}, top_values=[{dist_str}]{extra_note}"
            )

    dt_cols = [c for c in meta.datetime_columns if c in selected_set]
    if dt_cols:
        lines.append("\n### Datetime Summaries")
        for col_name in dt_cols:
            s = profile.datetime_summaries[col_name]
            tz_label = s.timezone if s.is_timezone_aware else "naive"
            lines.append(
                f"- {col_name}: count={s.count}, missing={s.missing_count}, "
                f"unique={s.unique_count}, min={s.min_date or 'N/A'}, "
                f"max={s.max_date or 'N/A'}, timezone={tz_label}"
            )

    return "\n".join(lines)
