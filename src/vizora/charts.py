"""Chart specification parsing, validation, and Python code generation for Vizora."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import seaborn as sns

from vizora.chart_prompts import SUPPORTED_CHART_TYPES
from vizora.dataset import ColumnInfo, DatasetProfile
from vizora.exceptions import ChartSpecificationError

_PALETTE_PATTERN = re.compile(r"^[A-Za-z0-9_+-]{1,64}$")

_CORRELATION_METHODS = frozenset({"pearson", "spearman", "kendall"})
_HIST_STATS = frozenset({"count", "frequency", "probability", "percent", "density"})
_ORIENTATIONS = frozenset({"vertical", "horizontal"})
_BAR_ESTIMATORS = frozenset({"mean", "median", "sum", "count"})
_LINE_ESTIMATORS = frozenset({"mean", "median", "sum", "none"})
_TIME_AGGREGATIONS = frozenset({"mean", "median", "sum", "count", "min", "max"})
_TIME_FREQUENCIES = frozenset({"monthly", "yearly"})
_DIST_STYLES = frozenset({"kde", "violin", "hist", "ecdf"})
_MISSING_STRATEGIES = frozenset({"drop_pairwise", "drop_listwise", "drop"})

_ALLOWED_OPTIONS_BY_TYPE: dict[str, frozenset[str]] = {
    "correlation_heatmap": frozenset({"method", "annot"}),
    "histogram": frozenset({"bins", "kde", "stat"}),
    "boxplot": frozenset({"orient"}),
    "scatter": frozenset({"alpha", "s"}),
    "regression_scatter": frozenset({"ci", "order", "alpha", "s"}),
    "line": frozenset({"markers", "estimator"}),
    "bar": frozenset({"orient", "estimator", "top_n"}),
    "distribution_comparison": frozenset({"style"}),
    "time_trend": frozenset({"frequency", "aggregation", "markers"}),
}

_ALL_KNOWN_OPTIONS = frozenset().union(*_ALLOWED_OPTIONS_BY_TYPE.values())


@dataclass(frozen=True)
class ChartSpec:
    """Validated, immutable specification for a Vizora research visualization."""

    chart_type: str
    title: str
    columns: tuple[str, ...]
    x: str | None = None
    y: str | None = None
    hue: str | None = None
    x_label: str | None = None
    y_label: str | None = None
    figsize: tuple[float, float] = (8.0, 5.0)
    palette: str = "colorblind"
    legend: bool = True
    legend_title: str | None = None
    annotations: bool = True
    missing_value_strategy: str = "drop_pairwise"
    subtitle: str | None = None
    options: dict[str, Any] = field(default_factory=dict)


def parse_chart_spec_response(raw_response: str) -> dict[str, Any]:
    """Extract and parse a structured JSON chart specification from an LLM reply."""
    if not isinstance(raw_response, str) or not raw_response.strip():
        raise ChartSpecificationError("LLM returned an empty chart specification response.")

    cleaned = raw_response.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned).strip()

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            try:
                parsed = json.loads(cleaned[start : end + 1])
            except json.JSONDecodeError as exc:
                raise ChartSpecificationError(
                    f"LLM response could not be parsed as valid JSON: {exc}"
                ) from exc
        else:
            raise ChartSpecificationError(
                "LLM response did not contain a valid JSON chart specification object."
            )

    if not isinstance(parsed, dict):
        raise ChartSpecificationError(
            "Chart specification must be a JSON object."
        )

    if parsed.get("supported") is False:
        reason = str(parsed.get("reason") or "The requested chart is not supported for this dataset.").strip()
        raise ChartSpecificationError(f"Unsupported chart request: {reason}")

    return parsed


def resolve_column_reference(ref: Any, profile: DatasetProfile) -> ColumnInfo:
    """Resolve a column identifier or unambiguous label to a single ColumnInfo."""
    if ref is None or (isinstance(ref, str) and not ref.strip()):
        raise ChartSpecificationError("Column reference cannot be empty.")

    if isinstance(ref, str) and ref in profile.metadata.columns:
        return profile.metadata.columns[ref]

    matches = profile.get_columns(ref)
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        candidate_ids = ", ".join(repr(m.column_id) for m in matches)
        raise ChartSpecificationError(
            f"Ambiguous column reference {ref!r} matches multiple columns ({candidate_ids}). "
            "Specify the exact column_id."
        )

    available = ", ".join(repr(cid) for cid in profile.metadata.column_ids[:15])
    suffix = "..." if len(profile.metadata.column_ids) > 15 else ""
    raise ChartSpecificationError(
        f"Column {ref!r} does not exist in the dataset. Available columns: {available}{suffix}"
    )


def _validate_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ChartSpecificationError(f"Parameter '{name}' must be a boolean, got {type(value).__name__}.")
    return value


def _validate_figsize(raw_figsize: Any, default: tuple[float, float]) -> tuple[float, float]:
    if raw_figsize is None:
        return default
    if not isinstance(raw_figsize, (list, tuple)) or len(raw_figsize) != 2:
        raise ChartSpecificationError("Parameter 'figsize' must be a 2-element [width, height] list.")
    width, height = raw_figsize
    if isinstance(width, bool) or isinstance(height, bool):
        raise ChartSpecificationError("Parameter 'figsize' dimensions must be numeric.")
    try:
        w = float(width)
        h = float(height)
    except (TypeError, ValueError) as exc:
        raise ChartSpecificationError("Parameter 'figsize' dimensions must be numeric.") from exc
    if not (2.0 <= w <= 24.0 and 2.0 <= h <= 20.0):
        raise ChartSpecificationError(
            "Parameter 'figsize' dimensions must be between [2, 2] and [24, 20] inches."
        )
    return (w, h)


def _validate_palette(raw_palette: Any, default: str) -> str:
    if raw_palette is None or (isinstance(raw_palette, str) and not raw_palette.strip()):
        return default
    if not isinstance(raw_palette, str) or not _PALETTE_PATTERN.match(raw_palette.strip()):
        raise ChartSpecificationError(f"Invalid color palette name: {raw_palette!r}.")
    palette = raw_palette.strip()
    try:
        sns.color_palette(palette)
    except Exception as exc:
        raise ChartSpecificationError(
            f"Unsupported Seaborn/Matplotlib color palette {palette!r}."
        ) from exc
    return palette


def _validate_optional_str(value: Any, name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ChartSpecificationError(f"Parameter '{name}' must be a string or null.")
    cleaned = value.strip()
    return cleaned if cleaned else None


def _get_series(df: pd.DataFrame, info: ColumnInfo) -> pd.Series:
    """Extract a column Series safely by position so duplicate labels never collide."""
    return df.iloc[:, info.position]


def _extract_finite_numeric_pair(
    df: pd.DataFrame,
    x_info: ColumnInfo,
    y_info: ColumnInfo,
) -> tuple[np.ndarray, np.ndarray]:
    """Return aligned finite float arrays for two numerical columns."""
    x_num = pd.to_numeric(_get_series(df, x_info), errors="coerce").astype("float64")
    y_num = pd.to_numeric(_get_series(df, y_info), errors="coerce").astype("float64")
    mask = np.isfinite(x_num.to_numpy()) & np.isfinite(y_num.to_numpy())
    return x_num.to_numpy()[mask], y_num.to_numpy()[mask]


def is_valid_iso_date_series(series: pd.Series) -> bool:
    """Return True if all non-null values in a series parse strictly as ISO-8601 dates."""
    non_null = series.dropna()
    if non_null.empty:
        return False
    if not non_null.map(lambda v: isinstance(v, str)).all():
        return False
    try:
        pd.to_datetime(non_null, format="ISO8601", errors="raise")
        return True
    except (ValueError, TypeError):
        return False


def is_valid_year_series(series: pd.Series) -> bool:
    """Return True if a numerical series contains integer calendar years (1000..9999)."""
    non_null = series.dropna()
    if non_null.empty:
        return False
    numeric = pd.to_numeric(non_null, errors="coerce")
    if numeric.isna().any():
        return False
    arr = numeric.to_numpy(dtype="float64")
    if not np.isfinite(arr).all():
        return False
    return bool(np.all((arr == np.floor(arr)) & (arr >= 1000) & (arr <= 9999)))


def _require_non_empty_column(df: pd.DataFrame, info: ColumnInfo) -> None:
    if _get_series(df, info).dropna().empty:
        raise ChartSpecificationError(
            f"Column {info.column_id!r} contains only missing values and cannot be plotted."
        )


def _validate_options(chart_type: str, raw_options: Any) -> dict[str, Any]:
    if raw_options is None:
        return {}
    if not isinstance(raw_options, dict):
        raise ChartSpecificationError("Parameter 'options' must be a JSON object.")

    allowed = _ALLOWED_OPTIONS_BY_TYPE[chart_type]
    cleaned: dict[str, Any] = {}
    for key, value in raw_options.items():
        if value is None:
            continue
        if key not in _ALL_KNOWN_OPTIONS:
            raise ChartSpecificationError(
                f"Unknown chart option {key!r} for chart type '{chart_type}'."
            )
        if key in allowed:
            cleaned[key] = value
    return cleaned


def validate_chart_spec(
    raw_spec: dict[str, Any],
    profile: DatasetProfile,
    df: pd.DataFrame,
) -> ChartSpec:
    """Validate a raw chart specification dict against the DatasetProfile and DataFrame."""
    if not isinstance(raw_spec, dict):
        raise ChartSpecificationError("Chart specification must be a dictionary.")
    if raw_spec.get("supported") is False:
        reason = str(raw_spec.get("reason") or "Unsupported chart request.").strip()
        raise ChartSpecificationError(f"Unsupported chart request: {reason}")
    if df.empty:
        raise ChartSpecificationError(
            "Cannot generate a chart from an empty dataset (0 rows)."
        )

    chart_type = raw_spec.get("chart_type")
    if not isinstance(chart_type, str) or chart_type.strip() not in SUPPORTED_CHART_TYPES:
        supported = ", ".join(SUPPORTED_CHART_TYPES)
        raise ChartSpecificationError(
            f"Unsupported chart_type {chart_type!r}. Supported chart types: {supported}."
        )
    chart_type = chart_type.strip()

    default_figsize = (9.0, 7.0) if chart_type == "correlation_heatmap" else (8.5, 5.2)
    figsize = _validate_figsize(raw_spec.get("figsize"), default=default_figsize)

    default_palette = "coolwarm" if chart_type == "correlation_heatmap" else "colorblind"
    palette = _validate_palette(raw_spec.get("palette"), default=default_palette)

    legend = (
        _validate_bool(raw_spec["legend"], "legend")
        if raw_spec.get("legend") is not None
        else True
    )
    annotations = (
        _validate_bool(raw_spec["annotations"], "annotations")
        if raw_spec.get("annotations") is not None
        else True
    )

    missing_strategy = raw_spec.get("missing_value_strategy") or "drop_pairwise"
    if not isinstance(missing_strategy, str) or missing_strategy not in _MISSING_STRATEGIES:
        raise ChartSpecificationError(
            f"Invalid missing_value_strategy {missing_strategy!r}. "
            f"Allowed: {', '.join(sorted(_MISSING_STRATEGIES))}."
        )

    subtitle = _validate_optional_str(raw_spec.get("subtitle"), "subtitle")
    legend_title = _validate_optional_str(raw_spec.get("legend_title"), "legend_title")
    x_label = _validate_optional_str(raw_spec.get("x_label"), "x_label")
    y_label = _validate_optional_str(raw_spec.get("y_label"), "y_label")
    title = _validate_optional_str(raw_spec.get("title"), "title")

    raw_columns = raw_spec.get("columns")
    if raw_columns is not None and not isinstance(raw_columns, list):
        raise ChartSpecificationError("Parameter 'columns' must be a list of column identifiers.")

    opts = _validate_options(chart_type, raw_spec.get("options"))

    x_ref = raw_spec.get("x")
    y_ref = raw_spec.get("y")
    hue_ref = raw_spec.get("hue")

    x_info = resolve_column_reference(x_ref, profile) if x_ref is not None else None
    y_info = resolve_column_reference(y_ref, profile) if y_ref is not None else None
    hue_info = resolve_column_reference(hue_ref, profile) if hue_ref is not None else None

    for info in (x_info, y_info, hue_info):
        if info is not None:
            _require_non_empty_column(df, info)

    resolved_columns: list[ColumnInfo] = []
    if raw_columns:
        seen_ids: set[str] = set()
        for col_ref in raw_columns:
            info = resolve_column_reference(col_ref, profile)
            _require_non_empty_column(df, info)
            if info.column_id in seen_ids:
                raise ChartSpecificationError(
                    f"Duplicate column {info.column_id!r} in 'columns'."
                )
            seen_ids.add(info.column_id)
            resolved_columns.append(info)

    validated_options: dict[str, Any] = {}
    used_cols: list[str] = []

    if chart_type == "correlation_heatmap":
        if not resolved_columns:
            num_ids = profile.metadata.numerical_columns
            resolved_columns = [profile.metadata.columns[cid] for cid in num_ids]
        non_num = [c.column_id for c in resolved_columns if c.kind != "numerical"]
        if non_num:
            raise ChartSpecificationError(
                f"Correlation heatmap requires numerical columns; non-numerical columns specified: {non_num}."
            )
        if len(resolved_columns) < 2:
            raise ChartSpecificationError(
                "Correlation heatmap requires at least 2 numerical columns."
            )
        for c in resolved_columns:
            _require_non_empty_column(df, c)

        method = opts.get("method", "pearson")
        if not isinstance(method, str) or method not in _CORRELATION_METHODS:
            raise ChartSpecificationError(
                f"Invalid correlation method {method!r}. Allowed: {', '.join(sorted(_CORRELATION_METHODS))}."
            )
        annot = opts.get("annot", annotations if len(resolved_columns) <= 12 else False)
        _validate_bool(annot, "options.annot")
        validated_options = {"method": method, "annot": annot}
        used_cols = [c.column_id for c in resolved_columns]
        x_info = y_info = hue_info = None
        title = title or f"{method.title()} Correlation Heatmap"

    elif chart_type == "histogram":
        if x_info is None and len(resolved_columns) == 1:
            x_info = resolved_columns[0]
        if x_info is None:
            raise ChartSpecificationError("Histogram requires a numerical 'x' column.")
        if x_info.kind != "numerical":
            raise ChartSpecificationError(
                f"Histogram requires a numerical column for 'x', got {x_info.column_id!r} ({x_info.kind})."
            )
        if hue_info is not None and hue_info.kind not in {"categorical", "boolean"}:
            raise ChartSpecificationError(
                f"Histogram 'hue' must be categorical or boolean, got {hue_info.column_id!r} ({hue_info.kind})."
            )

        bins = opts.get("bins", "auto")
        if isinstance(bins, bool) or (
            bins != "auto" and (not isinstance(bins, int) or not (1 <= bins <= 200))
        ):
            raise ChartSpecificationError(
                "Histogram option 'bins' must be 'auto' or an integer between 1 and 200."
            )
        kde = opts.get("kde", True)
        _validate_bool(kde, "options.kde")
        stat = opts.get("stat", "count")
        if not isinstance(stat, str) or stat not in _HIST_STATS:
            raise ChartSpecificationError(
                f"Invalid histogram 'stat' {stat!r}. Allowed: {', '.join(sorted(_HIST_STATS))}."
            )
        validated_options = {"bins": bins, "kde": kde, "stat": stat}
        used_cols = [c.column_id for c in (x_info, hue_info) if c is not None]
        x_label = x_label or x_info.name
        y_label = y_label or stat.title()
        title = title or f"Distribution of {x_info.name}"

    elif chart_type == "boxplot":
        orient = opts.get("orient")
        if orient is not None and (not isinstance(orient, str) or orient not in _ORIENTATIONS):
            raise ChartSpecificationError(
                f"Invalid boxplot 'orient' {orient!r}. Allowed: vertical, horizontal."
            )

        if x_info is None and y_info is None and len(resolved_columns) >= 2:
            non_num = [c.column_id for c in resolved_columns if c.kind != "numerical"]
            if non_num:
                raise ChartSpecificationError(
                    f"Multi-column boxplot requires numerical columns; got non-numerical: {non_num}."
                )
            orient = orient or "vertical"
            validated_options = {"orient": orient, "multi_column": True}
            used_cols = [c.column_id for c in resolved_columns]
            title = title or "Comparison of Numerical Distributions"
        else:
            if y_info is None and x_info is None and len(resolved_columns) == 1:
                y_info = resolved_columns[0]

            if y_info is not None and y_info.kind == "numerical":
                if x_info is not None and x_info.kind not in {"categorical", "boolean"}:
                    raise ChartSpecificationError(
                        f"Grouped boxplot 'x' must be categorical or boolean, got {x_info.column_id!r} ({x_info.kind})."
                    )
                orient = orient or "vertical"
            elif x_info is not None and x_info.kind == "numerical":
                if y_info is not None and y_info.kind not in {"categorical", "boolean"}:
                    raise ChartSpecificationError(
                        f"Horizontal boxplot 'y' must be categorical or boolean, got {y_info.column_id!r} ({y_info.kind})."
                    )
                orient = orient or "horizontal"
            else:
                raise ChartSpecificationError(
                    "Boxplot requires at least one numerical variable (and optional categorical grouping)."
                )

            if hue_info is not None and hue_info.kind not in {"categorical", "boolean"}:
                raise ChartSpecificationError(
                    f"Boxplot 'hue' must be categorical or boolean, got {hue_info.column_id!r} ({hue_info.kind})."
                )
            validated_options = {"orient": orient, "multi_column": False}
            used_cols = list(
                dict.fromkeys(c.column_id for c in (x_info, y_info, hue_info) if c is not None)
            )
            num_target = y_info if (y_info is not None and y_info.kind == "numerical") else x_info
            grp_target = x_info if num_target is y_info else y_info
            if orient == "vertical":
                x_label = x_label or (grp_target.name if grp_target else None)
                y_label = y_label or num_target.name  # type: ignore[union-attr]
            else:
                x_label = x_label or num_target.name  # type: ignore[union-attr]
                y_label = y_label or (grp_target.name if grp_target else None)
            title = title or (
                f"{num_target.name} by {grp_target.name}"  # type: ignore[union-attr]
                if grp_target is not None
                else f"Boxplot of {num_target.name}"  # type: ignore[union-attr]
            )

    elif chart_type in {"scatter", "regression_scatter"}:
        if x_info is None or y_info is None:
            raise ChartSpecificationError(
                f"{chart_type} requires both 'x' and 'y' numerical columns."
            )
        if x_info.kind != "numerical" or y_info.kind != "numerical":
            raise ChartSpecificationError(
                f"{chart_type} requires numerical 'x' and 'y' columns, got "
                f"{x_info.column_id!r} ({x_info.kind}) and {y_info.column_id!r} ({y_info.kind})."
            )
        alpha = opts.get("alpha", 0.8 if chart_type == "scatter" else 0.75)
        if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not (0.0 < float(alpha) <= 1.0):
            raise ChartSpecificationError("Option 'alpha' must be a number in (0, 1].")
        s_val = opts.get("s", 55)
        if isinstance(s_val, bool) or not isinstance(s_val, (int, float)) or not (5.0 <= float(s_val) <= 500.0):
            raise ChartSpecificationError("Option 's' (marker size) must be between 5 and 500.")

        if chart_type == "scatter":
            if hue_info is not None and hue_info.kind not in {"categorical", "boolean", "numerical"}:
                raise ChartSpecificationError(
                    f"Scatter 'hue' column {hue_info.column_id!r} has unsupported kind {hue_info.kind}."
                )
            validated_options = {"alpha": float(alpha), "s": float(s_val)}
            title = title or f"{y_info.name} vs. {x_info.name}"
        else:
            if x_info.column_id == y_info.column_id:
                raise ChartSpecificationError(
                    "Regression scatter plot requires two distinct numerical columns for 'x' and 'y'."
                )
            if hue_info is not None and hue_info.kind not in {"categorical", "boolean"}:
                raise ChartSpecificationError(
                    f"Regression scatter 'hue' must be categorical or boolean, got {hue_info.column_id!r} ({hue_info.kind})."
                )
            order = opts.get("order", 1)
            if isinstance(order, bool) or not isinstance(order, int) or not (1 <= order <= 3):
                raise ChartSpecificationError("Regression option 'order' must be an integer between 1 and 3.")
            ci = opts.get("ci", 95)
            if ci is not None and (isinstance(ci, bool) or not isinstance(ci, int) or not (0 <= ci <= 99)):
                raise ChartSpecificationError("Regression option 'ci' must be null or an integer between 0 and 99.")

            x_arr, y_arr = _extract_finite_numeric_pair(df, x_info, y_info)
            min_points = max(3, order + 2)
            if len(x_arr) < min_points:
                raise ChartSpecificationError(
                    f"Regression line is unsuitable: at least {min_points} finite (x, y) pairs are required, "
                    f"found {len(x_arr)}."
                )
            if len(np.unique(x_arr)) <= order or np.isclose(float(np.std(x_arr)), 0.0):
                raise ChartSpecificationError(
                    f"Regression line is unsuitable: predictor column {x_info.column_id!r} lacks sufficient variance."
                )
            validated_options = {
                "alpha": float(alpha),
                "s": float(s_val),
                "order": order,
                "ci": ci,
            }
            title = title or f"Regression Analysis: {y_info.name} vs. {x_info.name}"

        used_cols = list(dict.fromkeys(c.column_id for c in (x_info, y_info, hue_info) if c is not None))
        x_label = x_label or x_info.name
        y_label = y_label or y_info.name

    elif chart_type == "line":
        if x_info is None or y_info is None:
            raise ChartSpecificationError("Line chart requires both 'x' and 'y' columns.")
        if x_info.kind not in {"datetime", "numerical", "categorical"}:
            raise ChartSpecificationError(
                f"Line chart 'x' must be datetime, numerical, or categorical, got {x_info.column_id!r} ({x_info.kind})."
            )
        if y_info.kind != "numerical":
            raise ChartSpecificationError(
                f"Line chart 'y' must be numerical, got {y_info.column_id!r} ({y_info.kind})."
            )
        if hue_info is not None and hue_info.kind not in {"categorical", "boolean"}:
            raise ChartSpecificationError(
                f"Line chart 'hue' must be categorical or boolean, got {hue_info.column_id!r} ({hue_info.kind})."
            )
        markers = opts.get("markers", True)
        _validate_bool(markers, "options.markers")
        estimator = opts.get("estimator", "mean")
        if not isinstance(estimator, str) or estimator not in _LINE_ESTIMATORS:
            raise ChartSpecificationError(
                f"Invalid line chart 'estimator' {estimator!r}. Allowed: {', '.join(sorted(_LINE_ESTIMATORS))}."
            )
        validated_options = {"markers": markers, "estimator": estimator}
        used_cols = list(dict.fromkeys(c.column_id for c in (x_info, y_info, hue_info) if c is not None))
        x_label = x_label or x_info.name
        y_label = y_label or y_info.name
        title = title or f"{y_info.name} over {x_info.name}"

    elif chart_type == "bar":
        if x_info is None:
            raise ChartSpecificationError("Bar chart requires a categorical, boolean, or discrete 'x' column.")
        if x_info.kind == "numerical" and x_info.unique_count > 25:
            raise ChartSpecificationError(
                f"Bar chart 'x' column {x_info.column_id!r} is continuous numerical with {x_info.unique_count} unique values; "
                "use a histogram instead."
            )
        if x_info.kind not in {"categorical", "boolean", "numerical"}:
            raise ChartSpecificationError(
                f"Bar chart 'x' column {x_info.column_id!r} has incompatible kind {x_info.kind}."
            )
        if y_info is not None and y_info.kind != "numerical":
            raise ChartSpecificationError(
                f"Bar chart 'y' must be numerical when provided, got {y_info.column_id!r} ({y_info.kind})."
            )
        if hue_info is not None and hue_info.kind not in {"categorical", "boolean"}:
            raise ChartSpecificationError(
                f"Bar chart 'hue' must be categorical or boolean, got {hue_info.column_id!r} ({hue_info.kind})."
            )

        orient = opts.get("orient", "vertical")
        if not isinstance(orient, str) or orient not in _ORIENTATIONS:
            raise ChartSpecificationError(
                f"Invalid bar chart 'orient' {orient!r}. Allowed: vertical, horizontal."
            )
        estimator = opts.get("estimator", "mean" if y_info is not None else "count")
        if not isinstance(estimator, str) or estimator not in _BAR_ESTIMATORS:
            raise ChartSpecificationError(
                f"Invalid bar chart 'estimator' {estimator!r}. Allowed: {', '.join(sorted(_BAR_ESTIMATORS))}."
            )
        top_n = opts.get("top_n")
        if top_n is not None and (isinstance(top_n, bool) or not isinstance(top_n, int) or not (1 <= top_n <= 50)):
            raise ChartSpecificationError("Bar chart option 'top_n' must be an integer between 1 and 50.")

        validated_options = {"orient": orient, "estimator": estimator, "top_n": top_n}
        used_cols = list(dict.fromkeys(c.column_id for c in (x_info, y_info, hue_info) if c is not None))
        metric_label = y_info.name if y_info is not None else "Count"
        if orient == "vertical":
            x_label = x_label or x_info.name
            y_label = y_label or (f"{estimator.title()} of {y_info.name}" if y_info is not None and estimator != "count" else metric_label)
        else:
            x_label = x_label or (f"{estimator.title()} of {y_info.name}" if y_info is not None and estimator != "count" else metric_label)
            y_label = y_label or x_info.name
        title = title or (f"{metric_label} by {x_info.name}" if y_info is not None else f"Counts of {x_info.name}")

    elif chart_type == "distribution_comparison":
        style = opts.get("style", "kde")
        if not isinstance(style, str) or style not in _DIST_STYLES:
            raise ChartSpecificationError(
                f"Invalid distribution_comparison 'style' {style!r}. Allowed: {', '.join(sorted(_DIST_STYLES))}."
            )

        if len(resolved_columns) >= 2 and x_info is None and y_info is None:
            non_num = [c.column_id for c in resolved_columns if c.kind != "numerical"]
            if non_num:
                raise ChartSpecificationError(
                    f"Distribution comparison across columns requires numerical columns; got {non_num}."
                )
            if hue_info is not None:
                raise ChartSpecificationError(
                    "Multi-column distribution comparison does not accept an additional 'hue' column."
                )
            validated_options = {"style": style, "multi_column": True}
            used_cols = [c.column_id for c in resolved_columns]
            x_label = x_label or ("Variable" if style == "violin" else "Value")
            y_label = y_label or ("Value" if style == "violin" else ("Density" if style == "kde" else "Proportion" if style == "ecdf" else "Count"))
            title = title or "Distribution Comparison Across Variables"
        else:
            num_col = y_info if (y_info is not None and y_info.kind == "numerical") else x_info
            group_col = hue_info
            if group_col is None:
                if num_col is y_info and x_info is not None:
                    group_col = x_info
                elif num_col is x_info and y_info is not None:
                    group_col = y_info

            if num_col is None or num_col.kind != "numerical":
                raise ChartSpecificationError(
                    "Distribution comparison requires at least one numerical variable (or >= 2 numerical 'columns')."
                )
            if group_col is None or group_col.kind not in {"categorical", "boolean"}:
                raise ChartSpecificationError(
                    "Grouped distribution comparison requires a categorical or boolean grouping column ('hue' or 'x')."
                )
            x_info = num_col
            y_info = None
            hue_info = group_col
            validated_options = {"style": style, "multi_column": False}
            used_cols = list(dict.fromkeys([num_col.column_id, group_col.column_id]))
            if style == "violin":
                x_label = x_label or group_col.name
                y_label = y_label or num_col.name
            else:
                x_label = x_label or num_col.name
                y_label = y_label or ("Density" if style == "kde" else "Proportion" if style == "ecdf" else "Count")
            title = title or f"Distribution of {num_col.name} by {group_col.name}"

    elif chart_type == "time_trend":
        if x_info is None:
            raise ChartSpecificationError("Time trend chart requires a date/time 'x' column.")
        frequency = opts.get("frequency", "monthly")
        if not isinstance(frequency, str) or frequency not in _TIME_FREQUENCIES:
            raise ChartSpecificationError(
                f"Invalid time_trend 'frequency' {frequency!r}. Allowed: monthly, yearly."
            )

        series = _get_series(df, x_info)
        if x_info.kind == "datetime":
            date_representation = "datetime"
        elif x_info.kind == "categorical" and is_valid_iso_date_series(series):
            date_representation = "iso_string"
        elif x_info.kind == "numerical" and frequency == "yearly" and is_valid_year_series(series):
            date_representation = "year_int"
        else:
            raise ChartSpecificationError(
                f"Column {x_info.column_id!r} ({x_info.dtype}) is not a valid datetime or supported "
                "unambiguous date representation for a time trend visualization."
            )

        if y_info is not None and y_info.kind != "numerical":
            raise ChartSpecificationError(
                f"Time trend 'y' must be numerical when provided, got {y_info.column_id!r} ({y_info.kind})."
            )
        if hue_info is not None and hue_info.kind not in {"categorical", "boolean"}:
            raise ChartSpecificationError(
                f"Time trend 'hue' must be categorical or boolean, got {hue_info.column_id!r} ({hue_info.kind})."
            )

        aggregation = opts.get("aggregation", "mean" if y_info is not None else "count")
        if not isinstance(aggregation, str) or aggregation not in _TIME_AGGREGATIONS:
            raise ChartSpecificationError(
                f"Invalid time_trend 'aggregation' {aggregation!r}. Allowed: {', '.join(sorted(_TIME_AGGREGATIONS))}."
            )
        markers = opts.get("markers", True)
        _validate_bool(markers, "options.markers")
        validated_options = {
            "frequency": frequency,
            "aggregation": aggregation,
            "markers": markers,
            "date_representation": date_representation,
        }
        used_cols = list(dict.fromkeys(c.column_id for c in (x_info, y_info, hue_info) if c is not None))
        x_label = x_label or ("Month" if frequency == "monthly" else "Year")
        if y_info is not None:
            y_label = y_label or (
                f"{aggregation.title()} of {y_info.name}" if aggregation != "count" else "Count"
            )
            title = title or f"{frequency.title()} Trend of {y_info.name}"
        else:
            y_label = y_label or "Record Count"
            title = title or f"{frequency.title()} Record Count Trend"

    return ChartSpec(
        chart_type=chart_type,
        title=title or "Vizora Research Chart",
        columns=tuple(used_cols),
        x=x_info.column_id if x_info is not None else None,
        y=y_info.column_id if y_info is not None else None,
        hue=hue_info.column_id if hue_info is not None else None,
        x_label=x_label,
        y_label=y_label,
        figsize=figsize,
        palette=palette,
        legend=legend,
        legend_title=legend_title,
        annotations=annotations,
        missing_value_strategy=missing_strategy,
        subtitle=subtitle,
        options=validated_options,
    )


def _code_col_expr(profile: DatasetProfile, col_id: str) -> str:
    """Return a safe Pandas column extraction expression on `df`."""
    info = profile.metadata.columns[col_id]
    if info.column_id == info.name and isinstance(info.label, str):
        return f"df[{info.label!r}]"
    return f"df.iloc[:, {info.position}]"


def _build_plot_df_lines(spec: ChartSpec, profile: DatasetProfile) -> list[str]:
    """Generate clean, non-mutating DataFrame preparation statements."""
    simple_cols = all(
        profile.metadata.columns[cid].column_id == profile.metadata.columns[cid].name
        and isinstance(profile.metadata.columns[cid].label, str)
        for cid in spec.columns
    )
    if simple_cols:
        col_list = ", ".join(repr(profile.metadata.columns[cid].label) for cid in spec.columns)
        return [f"plot_df = df[[{col_list}]].copy()"]

    lines = ["plot_df = pd.DataFrame({"]
    for cid in spec.columns:
        lines.append(f"    {cid!r}: {_code_col_expr(profile, cid)},")
    lines.append("})")
    return lines


def generate_chart_code(spec: ChartSpec, profile: DatasetProfile) -> str:
    """Generate readable, reproducible Matplotlib/Seaborn Python code from a ChartSpec."""
    needs_numpy = spec.chart_type in {"regression_scatter", "correlation_heatmap"}
    lines: list[str] = [
        "import matplotlib.pyplot as plt",
        "import pandas as pd",
        "import seaborn as sns",
    ]
    if needs_numpy:
        lines.insert(1, "import numpy as np")

    lines.extend(
        [
            "",
            'sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)',
            *_build_plot_df_lines(spec, profile),
            "",
            f"fig, ax = plt.subplots(figsize={spec.figsize!r})",
        ]
    )

    ct = spec.chart_type
    opts = spec.options

    if ct == "correlation_heatmap":
        method = opts.get("method", "pearson")
        annot = opts.get("annot", True)
        lines.extend(
            [
                f"corr = plot_df.corr(method={method!r}, numeric_only=True)",
                f"mask = np.triu(np.ones_like(corr, dtype=bool), k=1)",
                "sns.heatmap(",
                "    corr,",
                "    mask=mask,",
                f"    cmap={spec.palette!r},",
                "    center=0,",
                "    vmin=-1,",
                "    vmax=1,",
                f"    annot={annot!r},",
                '    fmt=".2f",',
                "    square=True,",
                '    linewidths=0.5,',
                '    cbar_kws={"shrink": 0.8, "label": "Correlation"},',
                "    ax=ax,",
                ")",
            ]
        )

    elif ct == "histogram":
        x_col = spec.x
        hue_col = spec.hue
        bins = opts.get("bins", "auto")
        kde = opts.get("kde", True)
        stat = opts.get("stat", "count")
        drop_cols = [c for c in (x_col, hue_col) if c is not None]
        lines.append(f"plot_df = plot_df.dropna(subset={drop_cols!r})")
        lines.append(f"use_kde = {kde!r} and plot_df[{x_col!r}].nunique() > 1")
        lines.extend(
            [
                "sns.histplot(",
                "    data=plot_df,",
                f"    x={x_col!r},",
                *( [f"    hue={hue_col!r},"] if hue_col else [] ),
                f"    bins={bins!r},",
                "    kde=use_kde,",
                f"    stat={stat!r},",
                f"    palette={spec.palette!r}," if hue_col else '    color="#2b6cb0",',
                f"    legend={spec.legend!r},",
                "    ax=ax,",
                ")",
            ]
        )

    elif ct == "boxplot":
        if opts.get("multi_column"):
            lines.extend(
                [
                    'melted = plot_df.melt(var_name="Variable", value_name="Value").dropna()',
                    "sns.boxplot(",
                    "    data=melted,",
                    '    x="Variable",' if opts.get("orient") == "vertical" else '    y="Variable",',
                    '    y="Value",' if opts.get("orient") == "vertical" else '    x="Value",',
                    '    hue="Variable",',
                    f"    palette={spec.palette!r},",
                    "    legend=False,",
                    "    ax=ax,",
                    ")",
                ]
            )
        else:
            drop_cols = [c for c in (spec.x, spec.y, spec.hue) if c is not None]
            lines.append(f"plot_df = plot_df.dropna(subset={drop_cols!r})")
            lines.append("sns.boxplot(")
            lines.append("    data=plot_df,")
            if spec.x is not None:
                lines.append(f"    x={spec.x!r},")
            if spec.y is not None:
                lines.append(f"    y={spec.y!r},")
            if spec.hue is not None:
                lines.append(f"    hue={spec.hue!r},")
                lines.append(f"    palette={spec.palette!r},")
                lines.append(f"    legend={spec.legend!r},")
            else:
                lines.append('    color="#2b6cb0",')
            lines.append("    ax=ax,")
            lines.append(")")

    elif ct == "scatter":
        drop_cols = [c for c in (spec.x, spec.y, spec.hue) if c is not None]
        lines.append(f"plot_df = plot_df.dropna(subset={drop_cols!r})")
        lines.extend(
            [
                "sns.scatterplot(",
                "    data=plot_df,",
                f"    x={spec.x!r},",
                f"    y={spec.y!r},",
                *( [f"    hue={spec.hue!r},"] if spec.hue else [] ),
                f"    palette={spec.palette!r}," if spec.hue else '    color="#2b6cb0",',
                f"    alpha={opts.get('alpha', 0.8)!r},",
                f"    s={opts.get('s', 55)!r},",
                f"    legend={spec.legend!r},",
                "    ax=ax,",
                ")",
            ]
        )

    elif ct == "regression_scatter":
        drop_cols = [c for c in (spec.x, spec.y, spec.hue) if c is not None]
        lines.append(f"plot_df = plot_df.dropna(subset={drop_cols!r})")
        order = opts.get("order", 1)
        ci = opts.get("ci", 95)
        alpha = opts.get("alpha", 0.75)
        s_val = opts.get("s", 55)
        if spec.hue is None:
            lines.extend(
                [
                    "sns.regplot(",
                    "    data=plot_df,",
                    f"    x={spec.x!r},",
                    f"    y={spec.y!r},",
                    f"    order={order!r},",
                    f"    ci={ci!r},",
                    f'    scatter_kws={{"alpha": {alpha!r}, "s": {s_val!r}, "color": "#2b6cb0", "label": "Observed data"}},',
                    '    line_kws={"color": "#c53030", "linewidth": 2.0, "label": "Fitted regression"},',
                    "    ax=ax,",
                    ")",
                ]
            )
            if spec.annotations and order == 1:
                lines.extend(
                    [
                        f"r_val = plot_df[{spec.x!r}].corr(plot_df[{spec.y!r}])",
                        'ax.text(0.03, 0.95, f"R² = {r_val**2:.3f}", transform=ax.transAxes, va="top",',
                        '        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.85})',
                    ]
                )
        else:
            lines.extend(
                [
                    "sns.scatterplot(",
                    "    data=plot_df,",
                    f"    x={spec.x!r},",
                    f"    y={spec.y!r},",
                    f"    hue={spec.hue!r},",
                    f"    palette={spec.palette!r},",
                    f"    alpha={alpha!r},",
                    f"    s={s_val!r},",
                    f"    legend={spec.legend!r},",
                    "    ax=ax,",
                    ")",
                    f"for _, grp in plot_df.groupby({spec.hue!r}, observed=True):",
                    f"    if grp[{spec.x!r}].nunique() > {order} and len(grp) >= {max(3, order + 2)}:",
                    "        sns.regplot(",
                    "            data=grp,",
                    f"            x={spec.x!r},",
                    f"            y={spec.y!r},",
                    f"            order={order!r},",
                    f"            ci={ci!r},",
                    "            scatter=False,",
                    "            ax=ax,",
                    "        )",
                ]
            )

    elif ct == "line":
        drop_cols = [c for c in (spec.x, spec.y, spec.hue) if c is not None]
        lines.append(f"plot_df = plot_df.dropna(subset={drop_cols!r}).sort_values(by={spec.x!r})")
        estimator = opts.get("estimator", "mean")
        est_arg = None if estimator == "none" else estimator
        lines.extend(
            [
                "sns.lineplot(",
                "    data=plot_df,",
                f"    x={spec.x!r},",
                f"    y={spec.y!r},",
                *( [f"    hue={spec.hue!r},"] if spec.hue else [] ),
                f"    estimator={est_arg!r},",
                f"    marker={'o' if opts.get('markers', True) else None!r},",
                f"    palette={spec.palette!r}," if spec.hue else '    color="#2b6cb0",',
                f"    legend={spec.legend!r},",
                "    ax=ax,",
                ")",
            ]
        )

    elif ct == "bar":
        drop_cols = [c for c in (spec.x, spec.y, spec.hue) if c is not None]
        lines.append(f"plot_df = plot_df.dropna(subset={drop_cols!r})")
        orient = opts.get("orient", "vertical")
        estimator = opts.get("estimator", "mean" if spec.y else "count")
        top_n = opts.get("top_n")
        if top_n is not None:
            lines.append(
                f"top_cats = plot_df[{spec.x!r}].value_counts().nlargest({top_n!r}).index"
            )
            lines.append(f"plot_df = plot_df[plot_df[{spec.x!r}].isin(top_cats)]")

        if spec.y is None:
            lines.extend(
                [
                    "sns.countplot(",
                    "    data=plot_df,",
                    f"    {'x' if orient == 'vertical' else 'y'}={spec.x!r},",
                    *( [f"    hue={spec.hue!r},"] if spec.hue else [] ),
                    f"    palette={spec.palette!r}," if spec.hue else '    color="#2b6cb0",',
                    f"    legend={spec.legend!r}," if spec.hue else "",
                    "    ax=ax,",
                    ")",
                ]
            )
        else:
            lines.extend(
                [
                    "sns.barplot(",
                    "    data=plot_df,",
                    f"    {'x' if orient == 'vertical' else 'y'}={spec.x!r},",
                    f"    {'y' if orient == 'vertical' else 'x'}={spec.y!r},",
                    *( [f"    hue={spec.hue!r},"] if spec.hue else [] ),
                    f"    estimator={estimator!r},",
                    f"    palette={spec.palette!r}," if spec.hue else '    color="#2b6cb0",',
                    f"    legend={spec.legend!r}," if spec.hue else "",
                    "    ax=ax,",
                    ")",
                ]
            )
        lines = [line for line in lines if line != ""]

    elif ct == "distribution_comparison":
        style = opts.get("style", "kde")
        if opts.get("multi_column"):
            lines.append('melted = plot_df.melt(var_name="Variable", value_name="Value").dropna()')
            if style == "violin":
                lines.extend(
                    [
                        "sns.violinplot(",
                        "    data=melted,",
                        '    x="Variable",',
                        '    y="Value",',
                        '    hue="Variable",',
                        f"    palette={spec.palette!r},",
                        "    legend=False,",
                        "    ax=ax,",
                        ")",
                    ]
                )
            elif style == "hist":
                lines.extend(
                    [
                        "sns.histplot(",
                        "    data=melted,",
                        '    x="Value",',
                        '    hue="Variable",',
                        "    element='step',",
                        "    stat='density',",
                        "    common_norm=False,",
                        f"    palette={spec.palette!r},",
                        f"    legend={spec.legend!r},",
                        "    ax=ax,",
                        ")",
                    ]
                )
            elif style == "ecdf":
                lines.extend(
                    [
                        "sns.ecdfplot(",
                        "    data=melted,",
                        '    x="Value",',
                        '    hue="Variable",',
                        f"    palette={spec.palette!r},",
                        f"    legend={spec.legend!r},",
                        "    ax=ax,",
                        ")",
                    ]
                )
            else:
                lines.extend(
                    [
                        "sns.kdeplot(",
                        "    data=melted,",
                        '    x="Value",',
                        '    hue="Variable",',
                        "    common_norm=False,",
                        "    fill=True,",
                        "    alpha=0.25,",
                        "    warn_singular=False,",
                        f"    palette={spec.palette!r},",
                        f"    legend={spec.legend!r},",
                        "    ax=ax,",
                        ")",
                    ]
                )
        else:
            drop_cols = [c for c in (spec.x, spec.hue) if c is not None]
            lines.append(f"plot_df = plot_df.dropna(subset={drop_cols!r})")
            if style == "violin":
                lines.extend(
                    [
                        "sns.violinplot(",
                        "    data=plot_df,",
                        f"    x={spec.hue!r},",
                        f"    y={spec.x!r},",
                        f"    hue={spec.hue!r},",
                        f"    palette={spec.palette!r},",
                        "    legend=False,",
                        "    ax=ax,",
                        ")",
                    ]
                )
            elif style == "hist":
                lines.extend(
                    [
                        "sns.histplot(",
                        "    data=plot_df,",
                        f"    x={spec.x!r},",
                        f"    hue={spec.hue!r},",
                        "    element='step',",
                        "    stat='density',",
                        "    common_norm=False,",
                        f"    palette={spec.palette!r},",
                        f"    legend={spec.legend!r},",
                        "    ax=ax,",
                        ")",
                    ]
                )
            elif style == "ecdf":
                lines.extend(
                    [
                        "sns.ecdfplot(",
                        "    data=plot_df,",
                        f"    x={spec.x!r},",
                        f"    hue={spec.hue!r},",
                        f"    palette={spec.palette!r},",
                        f"    legend={spec.legend!r},",
                        "    ax=ax,",
                        ")",
                    ]
                )
            else:
                lines.extend(
                    [
                        "sns.kdeplot(",
                        "    data=plot_df,",
                        f"    x={spec.x!r},",
                        f"    hue={spec.hue!r},",
                        "    common_norm=False,",
                        "    fill=True,",
                        "    alpha=0.25,",
                        "    warn_singular=False,",
                        f"    palette={spec.palette!r},",
                        f"    legend={spec.legend!r},",
                        "    ax=ax,",
                        ")",
                    ]
                )

    elif ct == "time_trend":
        frequency = opts.get("frequency", "monthly")
        aggregation = opts.get("aggregation", "mean" if spec.y else "count")
        date_repr = opts.get("date_representation", "datetime")
        drop_cols = [c for c in (spec.x, spec.y, spec.hue) if c is not None]
        lines.append(f"plot_df = plot_df.dropna(subset={drop_cols!r})")

        if date_repr == "iso_string":
            lines.append(
                f'plot_df["_period_dt"] = pd.to_datetime(plot_df[{spec.x!r}], format="ISO8601")'
            )
            dt_source = '"_period_dt"'
        elif date_repr == "year_int":
            lines.append(f'plot_df["_period_label"] = plot_df[{spec.x!r}].astype(int).astype(str)')
        else:
            dt_source = repr(spec.x)

        if date_repr != "year_int":
            fmt = "%Y-%m" if frequency == "monthly" else "%Y"
            lines.append(
                f'plot_df["_period_label"] = plot_df[{dt_source}].dt.strftime({fmt!r})'
            )

        group_cols = ["_period_label"] + ([spec.hue] if spec.hue else [])
        if spec.y is not None:
            lines.append(
                f'trend_df = plot_df.groupby({group_cols!r}, as_index=False, observed=True)[{spec.y!r}].agg({aggregation!r})'
            )
            y_target = spec.y
        else:
            lines.append(
                f'trend_df = plot_df.groupby({group_cols!r}, as_index=False, observed=True).size().rename(columns={{"size": "_count"}})'
            )
            y_target = "_count"

        lines.extend(
            [
                'trend_df = trend_df.sort_values("_period_label")',
                "sns.lineplot(",
                "    data=trend_df,",
                '    x="_period_label",',
                f"    y={y_target!r},",
                *( [f"    hue={spec.hue!r},"] if spec.hue else [] ),
                f"    marker={'o' if opts.get('markers', True) else None!r},",
                f"    palette={spec.palette!r}," if spec.hue else '    color="#2b6cb0",',
                f"    legend={spec.legend!r},",
                "    ax=ax,",
                ")",
                'ax.tick_params(axis="x", rotation=45)',
            ]
        )

    title_text = f"{spec.title}\n{spec.subtitle}" if spec.subtitle else spec.title
    lines.append(f"ax.set_title({title_text!r}, fontsize=13, fontweight='bold', pad=12)")
    if spec.x_label:
        lines.append(f"ax.set_xlabel({spec.x_label!r}, fontsize=11)")
    if spec.y_label:
        lines.append(f"ax.set_ylabel({spec.y_label!r}, fontsize=11)")

    if spec.legend and spec.legend_title and spec.hue:
        lines.extend(
            [
                "leg = ax.get_legend()",
                "if leg is not None:",
                f"    leg.set_title({spec.legend_title!r})",
            ]
        )
    elif not spec.legend:
        lines.extend(
            [
                "leg = ax.get_legend()",
                "if leg is not None:",
                "    leg.remove()",
            ]
        )

    lines.extend(
        [
            "sns.despine(ax=ax)",
            "fig.tight_layout()",
        ]
    )
    return "\n".join(lines) + "\n"
