"""Controlled chart rendering, Jupyter display, and export for Vizora."""

from __future__ import annotations

import base64
import html
import io
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from vizora.charts import ChartSpec
from vizora.dataset import DatasetProfile
from vizora.exceptions import ChartExecutionError, ChartExportError

SUPPORTED_EXPORT_FORMATS = frozenset({"png", "svg", "pdf"})


def _is_jupyter_notebook() -> bool:
    """Return True when executing inside an interactive Jupyter/Colab notebook kernel."""
    try:
        from IPython import get_ipython

        shell = get_ipython()
        if shell is None:
            return False
        return any(cls.__name__ == "ZMQInteractiveShell" for cls in type(shell).__mro__)
    except Exception:
        return False


def _get_ipython_exec_count() -> int | None:
    """Return the active IPython execution count, or None outside IPython."""
    try:
        from IPython import get_ipython

        shell = get_ipython()
        if shell is None:
            return None
        return getattr(shell, "execution_count", None)
    except Exception:
        return None


def _display_in_jupyter(obj: Any) -> None:
    """Display a Matplotlib Figure as an inline PNG MIME bundle in Jupyter."""
    try:
        from IPython.display import display
    except ImportError:
        return

    if isinstance(obj, Figure):
        buf = io.BytesIO()
        obj.savefig(buf, format="png", dpi=120, bbox_inches="tight")
        display({"image/png": buf.getvalue()}, raw=True)
        return

    display(obj)


def _build_plot_dataframe(spec: ChartSpec, df: pd.DataFrame, profile: DatasetProfile) -> pd.DataFrame:
    """Construct an isolated DataFrame keyed by validated column_id without mutating `df`."""
    data: dict[str, pd.Series] = {}
    for col_id in spec.columns:
        info = profile.metadata.columns[col_id]
        series = df.iloc[:, info.position].copy()
        if info.kind == "numerical":
            numeric = pd.to_numeric(series, errors="coerce").astype("float64")
            series = numeric.replace([np.inf, -np.inf], np.nan)
        data[col_id] = series
    return pd.DataFrame(data, index=df.index)


def _require_non_empty_plot_data(plot_df: pd.DataFrame, context: str) -> None:
    if plot_df.empty:
        raise ChartExecutionError(
            f"Cannot render chart ({context}): no valid non-missing observations remain."
        )


def render_chart_spec(
    spec: ChartSpec,
    df: pd.DataFrame,
    profile: DatasetProfile,
) -> tuple[Figure, Axes]:
    """Execute a validated ChartSpec using Vizora's trusted internal renderer.

    Never executes arbitrary Python strings; uses an isolated Matplotlib Figure
    without touching global pyplot state or modifying the caller's DataFrame.
    """
    if df.empty:
        raise ChartExecutionError("Cannot render chart: dataset contains 0 rows.")

    plot_df = _build_plot_dataframe(spec, df, profile)
    fig = Figure(figsize=spec.figsize, dpi=100)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)

    ct = spec.chart_type
    opts = spec.options
    primary_color = "#2b6cb0"

    try:
        with (
            sns.axes_style("whitegrid"),
            sns.plotting_context("paper", font_scale=1.1),
        ):
            if ct == "correlation_heatmap":
                method = opts.get("method", "pearson")
                annot = opts.get("annot", True)
                corr = plot_df.corr(method=method, numeric_only=True)
                if corr.isna().all().all():
                    raise ChartExecutionError(
                        "Unable to compute correlation matrix: insufficient overlapping finite observations."
                    )
                mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
                sns.heatmap(
                    corr,
                    mask=mask,
                    cmap=spec.palette,
                    center=0,
                    vmin=-1,
                    vmax=1,
                    annot=annot,
                    fmt=".2f",
                    square=True,
                    linewidths=0.5,
                    cbar_kws={"shrink": 0.8, "label": "Correlation"},
                    ax=ax,
                )

            elif ct == "histogram":
                drop_cols = [c for c in (spec.x, spec.hue) if c is not None]
                clean_df = plot_df.dropna(subset=drop_cols)
                _require_non_empty_plot_data(clean_df, "histogram")
                assert spec.x is not None
                use_kde = bool(opts.get("kde", True)) and clean_df[spec.x].nunique() > 1
                hist_kwargs: dict[str, Any] = {
                    "data": clean_df,
                    "x": spec.x,
                    "bins": opts.get("bins", "auto"),
                    "kde": use_kde,
                    "stat": opts.get("stat", "count"),
                    "legend": spec.legend,
                    "ax": ax,
                }
                if spec.hue is not None:
                    hist_kwargs["hue"] = spec.hue
                    hist_kwargs["palette"] = spec.palette
                else:
                    hist_kwargs["color"] = primary_color
                sns.histplot(**hist_kwargs)

            elif ct == "boxplot":
                if opts.get("multi_column"):
                    melted = plot_df.melt(var_name="Variable", value_name="Value").dropna()
                    _require_non_empty_plot_data(melted, "boxplot")
                    is_vert = opts.get("orient", "vertical") == "vertical"
                    sns.boxplot(
                        data=melted,
                        x="Variable" if is_vert else "Value",
                        y="Value" if is_vert else "Variable",
                        hue="Variable",
                        palette=spec.palette,
                        legend=False,
                        ax=ax,
                    )
                else:
                    drop_cols = [c for c in (spec.x, spec.y, spec.hue) if c is not None]
                    clean_df = plot_df.dropna(subset=drop_cols)
                    _require_non_empty_plot_data(clean_df, "boxplot")
                    box_kwargs: dict[str, Any] = {"data": clean_df, "ax": ax}
                    if spec.x is not None:
                        box_kwargs["x"] = spec.x
                    if spec.y is not None:
                        box_kwargs["y"] = spec.y
                    if spec.hue is not None:
                        box_kwargs["hue"] = spec.hue
                        box_kwargs["palette"] = spec.palette
                        box_kwargs["legend"] = spec.legend
                    else:
                        box_kwargs["color"] = primary_color
                    sns.boxplot(**box_kwargs)

            elif ct == "scatter":
                drop_cols = [c for c in (spec.x, spec.y, spec.hue) if c is not None]
                clean_df = plot_df.dropna(subset=drop_cols)
                _require_non_empty_plot_data(clean_df, "scatter")
                scatter_kwargs: dict[str, Any] = {
                    "data": clean_df,
                    "x": spec.x,
                    "y": spec.y,
                    "alpha": opts.get("alpha", 0.8),
                    "s": opts.get("s", 55),
                    "legend": spec.legend,
                    "ax": ax,
                }
                if spec.hue is not None:
                    scatter_kwargs["hue"] = spec.hue
                    scatter_kwargs["palette"] = spec.palette
                else:
                    scatter_kwargs["color"] = primary_color
                sns.scatterplot(**scatter_kwargs)

            elif ct == "regression_scatter":
                drop_cols = [c for c in (spec.x, spec.y, spec.hue) if c is not None]
                clean_df = plot_df.dropna(subset=drop_cols)
                assert spec.x is not None and spec.y is not None
                order = int(opts.get("order", 1))
                ci = opts.get("ci", 95)
                alpha = float(opts.get("alpha", 0.75))
                s_val = float(opts.get("s", 55))
                min_points = max(3, order + 2)
                if len(clean_df) < min_points or clean_df[spec.x].nunique() <= order:
                    raise ChartExecutionError(
                        "Cannot fit regression line: insufficient finite pairs or zero predictor variance."
                    )

                if spec.hue is None:
                    sns.regplot(
                        data=clean_df,
                        x=spec.x,
                        y=spec.y,
                        order=order,
                        ci=ci,
                        scatter_kws={
                            "alpha": alpha,
                            "s": s_val,
                            "color": primary_color,
                            "label": "Observed data",
                        },
                        line_kws={
                            "color": "#c53030",
                            "linewidth": 2.0,
                            "label": "Fitted regression",
                        },
                        ax=ax,
                    )
                    if spec.annotations and order == 1:
                        r_val = clean_df[spec.x].corr(clean_df[spec.y])
                        if pd.notna(r_val) and np.isfinite(r_val):
                            ax.text(
                                0.03,
                                0.95,
                                f"R² = {r_val ** 2:.3f}",
                                transform=ax.transAxes,
                                va="top",
                                bbox={
                                    "boxstyle": "round,pad=0.3",
                                    "facecolor": "white",
                                    "alpha": 0.85,
                                },
                            )
                else:
                    sns.scatterplot(
                        data=clean_df,
                        x=spec.x,
                        y=spec.y,
                        hue=spec.hue,
                        palette=spec.palette,
                        alpha=alpha,
                        s=s_val,
                        legend=spec.legend,
                        ax=ax,
                    )
                    fitted_groups = 0
                    for _, grp in clean_df.groupby(spec.hue, observed=True):
                        if grp[spec.x].nunique() > order and len(grp) >= min_points:
                            sns.regplot(
                                data=grp,
                                x=spec.x,
                                y=spec.y,
                                order=order,
                                ci=ci,
                                scatter=False,
                                ax=ax,
                            )
                            fitted_groups += 1
                    if fitted_groups == 0:
                        raise ChartExecutionError(
                            "No hue group has enough valid points and predictor variance to fit a regression line."
                        )

            elif ct == "line":
                drop_cols = [c for c in (spec.x, spec.y, spec.hue) if c is not None]
                clean_df = plot_df.dropna(subset=drop_cols).sort_values(by=spec.x)
                _require_non_empty_plot_data(clean_df, "line")
                estimator = opts.get("estimator", "mean")
                est_arg = None if estimator == "none" else estimator
                line_kwargs: dict[str, Any] = {
                    "data": clean_df,
                    "x": spec.x,
                    "y": spec.y,
                    "estimator": est_arg,
                    "marker": "o" if opts.get("markers", True) else None,
                    "legend": spec.legend,
                    "ax": ax,
                }
                if spec.hue is not None:
                    line_kwargs["hue"] = spec.hue
                    line_kwargs["palette"] = spec.palette
                else:
                    line_kwargs["color"] = primary_color
                sns.lineplot(**line_kwargs)

            elif ct == "bar":
                drop_cols = [c for c in (spec.x, spec.y, spec.hue) if c is not None]
                clean_df = plot_df.dropna(subset=drop_cols)
                _require_non_empty_plot_data(clean_df, "bar")
                assert spec.x is not None
                top_n = opts.get("top_n")
                if top_n is not None:
                    top_cats = clean_df[spec.x].value_counts().nlargest(top_n).index
                    clean_df = clean_df[clean_df[spec.x].isin(top_cats)]
                orient = opts.get("orient", "vertical")
                estimator = opts.get("estimator", "mean" if spec.y else "count")

                if spec.y is None:
                    count_kwargs: dict[str, Any] = {
                        "data": clean_df,
                        "x" if orient == "vertical" else "y": spec.x,
                        "ax": ax,
                    }
                    if spec.hue is not None:
                        count_kwargs["hue"] = spec.hue
                        count_kwargs["palette"] = spec.palette
                        count_kwargs["legend"] = spec.legend
                    else:
                        count_kwargs["color"] = primary_color
                    sns.countplot(**count_kwargs)
                else:
                    bar_kwargs: dict[str, Any] = {
                        "data": clean_df,
                        "x" if orient == "vertical" else "y": spec.x,
                        "y" if orient == "vertical" else "x": spec.y,
                        "estimator": estimator,
                        "ax": ax,
                    }
                    if spec.hue is not None:
                        bar_kwargs["hue"] = spec.hue
                        bar_kwargs["palette"] = spec.palette
                        bar_kwargs["legend"] = spec.legend
                    else:
                        bar_kwargs["color"] = primary_color
                    sns.barplot(**bar_kwargs)

            elif ct == "distribution_comparison":
                style = opts.get("style", "kde")
                if opts.get("multi_column"):
                    melted = plot_df.melt(var_name="Variable", value_name="Value").dropna()
                    _require_non_empty_plot_data(melted, "distribution_comparison")
                    x_arg, hue_arg = "Value", "Variable"
                    comp_df = melted
                else:
                    drop_cols = [c for c in (spec.x, spec.hue) if c is not None]
                    comp_df = plot_df.dropna(subset=drop_cols)
                    _require_non_empty_plot_data(comp_df, "distribution_comparison")
                    assert spec.x is not None and spec.hue is not None
                    x_arg, hue_arg = spec.x, spec.hue

                if style == "violin":
                    sns.violinplot(
                        data=comp_df,
                        x=hue_arg,
                        y=x_arg,
                        hue=hue_arg,
                        palette=spec.palette,
                        legend=False,
                        ax=ax,
                    )
                elif style == "hist":
                    sns.histplot(
                        data=comp_df,
                        x=x_arg,
                        hue=hue_arg,
                        element="step",
                        stat="density",
                        common_norm=False,
                        palette=spec.palette,
                        legend=spec.legend,
                        ax=ax,
                    )
                elif style == "ecdf":
                    sns.ecdfplot(
                        data=comp_df,
                        x=x_arg,
                        hue=hue_arg,
                        palette=spec.palette,
                        legend=spec.legend,
                        ax=ax,
                    )
                else:
                    has_variance = any(
                        grp[x_arg].nunique() > 1 for _, grp in comp_df.groupby(hue_arg, observed=True)
                    )
                    if has_variance:
                        sns.kdeplot(
                            data=comp_df,
                            x=x_arg,
                            hue=hue_arg,
                            common_norm=False,
                            fill=True,
                            alpha=0.25,
                            warn_singular=False,
                            palette=spec.palette,
                            legend=spec.legend,
                            ax=ax,
                        )
                    else:
                        sns.histplot(
                            data=comp_df,
                            x=x_arg,
                            hue=hue_arg,
                            element="step",
                            stat="density",
                            common_norm=False,
                            palette=spec.palette,
                            legend=spec.legend,
                            ax=ax,
                        )

            elif ct == "time_trend":
                drop_cols = [c for c in (spec.x, spec.y, spec.hue) if c is not None]
                clean_df = plot_df.dropna(subset=drop_cols).copy()
                _require_non_empty_plot_data(clean_df, "time_trend")
                assert spec.x is not None

                frequency = opts.get("frequency", "monthly")
                aggregation = opts.get("aggregation", "mean" if spec.y else "count")
                date_repr = opts.get("date_representation", "datetime")

                if date_repr == "iso_string":
                    dt_series = pd.to_datetime(clean_df[spec.x], format="ISO8601")
                    clean_df["_period_sort"] = dt_series.dt.to_period(
                        "M" if frequency == "monthly" else "Y"
                    ).dt.to_timestamp()
                    fmt = "%Y-%m" if frequency == "monthly" else "%Y"
                    clean_df["_period_label"] = dt_series.dt.strftime(fmt)
                elif date_repr == "year_int":
                    years = clean_df[spec.x].astype(int)
                    clean_df["_period_sort"] = years
                    clean_df["_period_label"] = years.astype(str)
                else:
                    dt_series = clean_df[spec.x]
                    if getattr(dt_series.dt, "tz", None) is not None:
                        dt_series = dt_series.dt.tz_localize(None)
                    clean_df["_period_sort"] = dt_series.dt.to_period(
                        "M" if frequency == "monthly" else "Y"
                    ).dt.to_timestamp()
                    fmt = "%Y-%m" if frequency == "monthly" else "%Y"
                    clean_df["_period_label"] = dt_series.dt.strftime(fmt)

                group_cols = ["_period_sort", "_period_label"] + ([spec.hue] if spec.hue else [])
                if spec.y is not None:
                    trend_df = (
                        clean_df.groupby(group_cols, as_index=False, observed=True)[spec.y]
                        .agg(aggregation)
                    )
                    y_target = spec.y
                else:
                    trend_df = (
                        clean_df.groupby(group_cols, as_index=False, observed=True)
                        .size()
                        .rename(columns={"size": "_count"})
                    )
                    y_target = "_count"

                trend_df = trend_df.sort_values("_period_sort")
                time_kwargs: dict[str, Any] = {
                    "data": trend_df,
                    "x": "_period_label",
                    "y": y_target,
                    "marker": "o" if opts.get("markers", True) else None,
                    "legend": spec.legend,
                    "ax": ax,
                }
                if spec.hue is not None:
                    time_kwargs["hue"] = spec.hue
                    time_kwargs["palette"] = spec.palette
                else:
                    time_kwargs["color"] = primary_color
                sns.lineplot(**time_kwargs)
                ax.tick_params(axis="x", rotation=45)

            title_text = f"{spec.title}\n{spec.subtitle}" if spec.subtitle else spec.title
            ax.set_title(title_text, fontsize=13, fontweight="bold", pad=12)
            if spec.x_label:
                ax.set_xlabel(spec.x_label, fontsize=11)
            if spec.y_label:
                ax.set_ylabel(spec.y_label, fontsize=11)

            if spec.legend and spec.legend_title and spec.hue:
                leg = ax.get_legend()
                if leg is not None:
                    leg.set_title(spec.legend_title)
            elif not spec.legend:
                leg = ax.get_legend()
                if leg is not None:
                    leg.remove()

            sns.despine(ax=ax)
            fig.tight_layout()
    except ChartExecutionError:
        fig.clear()
        raise
    except Exception as exc:
        fig.clear()
        raise ChartExecutionError(
            f"Failed to render {spec.chart_type} chart: {exc}"
        ) from exc

    return fig, ax


class ChartResult:
    """Result object returned by `Vizora.ai_chart()` for inspection, rendering, and export."""

    def __init__(
        self,
        spec: ChartSpec,
        code: str,
        df: pd.DataFrame,
        profile: DatasetProfile,
    ) -> None:
        self.spec = spec
        self.code = code
        self._df = df.copy(deep=True)
        self._profile = profile
        self._figure: Figure | None = None
        self._axes: Axes | None = None
        self._last_displayed_exec_count: int | None = None

    @property
    def figure(self) -> Figure | None:
        """Return the rendered Matplotlib Figure, or None before `render()` is called."""
        return self._figure

    @property
    def axes(self) -> Axes | None:
        """Return the rendered Matplotlib Axes, or None before `render()` is called."""
        return self._axes

    @property
    def is_rendered(self) -> bool:
        """Return True if the chart has been rendered into a Matplotlib Figure."""
        return self._figure is not None

    def render(self, show: bool | None = None) -> None:
        """Render and display the Matplotlib chart without emitting code or metadata.

        Reuses the existing Figure if already rendered; never invokes the LLM.
        """
        if self._figure is None:
            fig, ax = render_chart_spec(self.spec, self._df, self._profile)
            self._figure = fig
            self._axes = ax

        should_display = show if show is not None else _is_jupyter_notebook()
        if should_display:
            _display_in_jupyter(self._figure)
            self._last_displayed_exec_count = _get_ipython_exec_count()

    def save(
        self,
        path: str | Path,
        dpi: int = 300,
        bbox_inches: str = "tight",
    ) -> Path:
        """Export the rendered chart to PNG, SVG, or PDF."""
        if isinstance(path, str) and not path.strip():
            raise ChartExportError("Output file path cannot be empty.")
        if not isinstance(path, (str, Path)):
            raise ChartExportError(
                f"Output path must be a str or pathlib.Path, got {type(path).__name__}."
            )
        if isinstance(dpi, bool) or not isinstance(dpi, int) or not (50 <= dpi <= 1200):
            raise ChartExportError("Export 'dpi' must be an integer between 50 and 1200.")

        target = Path(path).expanduser()
        if target.exists() and target.is_dir():
            raise ChartExportError(f"Output path is a directory, not a file: {target}")

        suffix = target.suffix.lower().lstrip(".")
        if suffix not in SUPPORTED_EXPORT_FORMATS:
            allowed = ", ".join(sorted(SUPPORTED_EXPORT_FORMATS))
            raise ChartExportError(
                f"Unsupported export format {target.suffix!r}. Supported formats: {allowed}."
            )

        if not target.parent.exists():
            raise ChartExportError(
                f"Output directory does not exist: {target.parent}"
            )

        if not self.is_rendered:
            self.render(show=False)

        assert self._figure is not None
        try:
            self._figure.savefig(
                target,
                format=suffix,
                dpi=dpi,
                bbox_inches=bbox_inches,
            )
        except Exception as exc:
            raise ChartExportError(
                f"Failed to export chart to {target}: {exc}"
            ) from exc

        return target

    def close(self) -> None:
        """Release the rendered Matplotlib Figure and free memory."""
        if self._figure is not None:
            self._figure.clear()
            self._figure = None
            self._axes = None
            self._last_displayed_exec_count = None

    def _repr_html_(self) -> str | None:
        """Render only the visualization image in Jupyter without code or metadata."""
        if self._figure is None:
            return None

        exec_count = _get_ipython_exec_count()
        if (
            self._last_displayed_exec_count is not None
            and exec_count is not None
            and self._last_displayed_exec_count == exec_count
        ):
            # Suppress duplicate output when render() already displayed this figure in the same cell.
            return "<!-- vizora-chart-displayed -->"

        buf = io.BytesIO()
        self._figure.savefig(buf, format="png", dpi=120, bbox_inches="tight")
        encoded = base64.b64encode(buf.getvalue()).decode("ascii")
        escaped_title = html.escape(self.spec.title)
        return f'<img src="data:image/png;base64,{encoded}" alt="{escaped_title}"/>'

    def __repr__(self) -> str:
        status = "rendered" if self.is_rendered else "not rendered"
        return (
            f"ChartResult(chart_type={self.spec.chart_type!r}, "
            f"title={self.spec.title!r}, status={status!r})"
        )
