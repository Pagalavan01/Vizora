"""Chart-generation prompt construction for Vizora Phase 3."""

from __future__ import annotations

from vizora.dataset import (
    DEFAULT_LLM_MAX_CATEGORIES,
    DEFAULT_LLM_MAX_COLUMNS,
    DatasetProfile,
)

SUPPORTED_CHART_TYPES: tuple[str, ...] = (
    "correlation_heatmap",
    "histogram",
    "boxplot",
    "scatter",
    "regression_scatter",
    "line",
    "bar",
    "distribution_comparison",
    "time_trend",
)


def build_chart_generation_prompt(
    user_request: str,
    profile: DatasetProfile,
    max_columns: int = DEFAULT_LLM_MAX_COLUMNS,
    max_categories: int = DEFAULT_LLM_MAX_CATEGORIES,
) -> str:
    """Build a structured chart-specification prompt from dataset metadata.

    Reuses the existing privacy-conscious DatasetProfile LLM context without
    sending raw dataset rows or credentials.
    """
    cleaned_request = (user_request or "").strip()
    if not cleaned_request:
        raise ValueError("Chart request prompt must be a non-empty string.")

    dataset_context = profile.to_llm_context(
        focus=cleaned_request,
        max_columns=max_columns,
        max_categories=max_categories,
    )

    meta = profile.metadata
    column_inventory = (
        f"- All valid column_ids: {meta.column_ids}\n"
        f"- Numerical columns: {meta.numerical_columns}\n"
        f"- Categorical columns: {meta.categorical_columns}\n"
        f"- Boolean columns: {meta.boolean_columns}\n"
        f"- Datetime columns: {meta.datetime_columns}"
    )

    return (
        "You are a scientific data visualization assistant for Vizora.\n"
        "Your task is to translate a researcher's natural-language chart request into a "
        "validated JSON chart specification.\n\n"
        "STRICT RULES:\n"
        "1. Return ONLY a single valid JSON object (no Python code, no markdown prose outside JSON).\n"
        "2. Select ONLY exact `column_id` values that actually exist in the dataset schema below. "
        "NEVER invent, rename, or guess column names.\n"
        "3. Respect column data types and statistical suitability:\n"
        "   - `correlation_heatmap`: requires >= 2 numerical columns (`columns`, or omit `columns` to use all numerical columns).\n"
        "   - `histogram`: requires 1 numerical column (`x`), optional categorical/boolean `hue`.\n"
        "   - `boxplot`: requires 1 numerical column (`y` or `x`) with optional categorical/boolean grouping (`x` or `hue`), "
        "or >= 2 numerical `columns` for side-by-side comparison.\n"
        "   - `scatter`: requires numerical `x` and numerical `y`, optional `hue`.\n"
        "   - `regression_scatter`: requires numerical `x` and numerical `y` with non-constant predictor values and >= 3 valid pairs.\n"
        "   - `line`: requires `x` (datetime, numerical, or ordered categorical) and numerical `y`, optional categorical/boolean `hue`.\n"
        "   - `bar`: requires categorical/boolean/discrete `x`, optional numerical `y` (omit `y` for counts), optional `hue`.\n"
        "   - `distribution_comparison`: compares either 1 numerical `y` across categorical/boolean `hue`/`x`, "
        "or >= 2 numerical `columns` (options.style: 'kde' | 'violin' | 'hist' | 'ecdf').\n"
        "   - `time_trend`: requires a datetime column (or explicit ISO-8601 date column / integer year column for yearly) as `x`, "
        "optional numerical `y` (omit for record counts), optional `hue`, with `options.frequency`: 'monthly' | 'yearly'.\n"
        "4. Apply research-quality visualization standards:\n"
        "   - Concise, descriptive academic title.\n"
        "   - Clear axis labels (include units if evident from column names/metadata).\n"
        "   - Restrained, colorblind-friendly palette (e.g. 'colorblind', 'viridis', 'coolwarm', 'vlag').\n"
        "   - Appropriate figure dimensions `[width, height]` in inches.\n"
        "   - Explicit missing-value strategy ('drop_pairwise' or 'drop_listwise') without altering data integrity.\n"
        "   - Legible legends (`legend: true/false`) and helpful annotations (`annotations: true/false`).\n"
        "5. If the request asks for an unsupported chart type, non-existent columns, or incompatible types, "
        'return: {"supported": false, "reason": "<clear explanation>"}.\n\n'
        "JSON SCHEMA FOR SUPPORTED REQUESTS:\n"
        "{\n"
        '  "supported": true,\n'
        f'  "chart_type": "<one of: {", ".join(SUPPORTED_CHART_TYPES)}>",\n'
        '  "columns": ["<col_id>", ...],\n'
        '  "x": "<col_id or null>",\n'
        '  "y": "<col_id or null>",\n'
        '  "hue": "<col_id or null>",\n'
        '  "title": "<descriptive research title>",\n'
        '  "subtitle": "<optional short subtitle or null>",\n'
        '  "x_label": "<clear x-axis label or null>",\n'
        '  "y_label": "<clear y-axis label or null>",\n'
        '  "figsize": [8.0, 5.0],\n'
        '  "palette": "colorblind",\n'
        '  "legend": true,\n'
        '  "legend_title": "<optional legend title or null>",\n'
        '  "annotations": true,\n'
        '  "missing_value_strategy": "drop_pairwise",\n'
        '  "options": {\n'
        '    "method": "pearson | spearman | kendall (correlation_heatmap)",\n'
        '    "bins": "auto | int (histogram)",\n'
        '    "kde": true,\n'
        '    "stat": "count | density | probability | percent (histogram)",\n'
        '    "orient": "vertical | horizontal (boxplot, bar)",\n'
        '    "estimator": "mean | median | sum | count | none (bar, line)",\n'
        '    "aggregation": "mean | median | sum | count | min | max (time_trend)",\n'
        '    "frequency": "monthly | yearly (time_trend)",\n'
        '    "style": "kde | violin | hist | ecdf (distribution_comparison)",\n'
        '    "ci": 95,\n'
        '    "order": 1,\n'
        '    "markers": true,\n'
        '    "alpha": 0.8,\n'
        '    "top_n": null\n'
        "  }\n"
        "}\n\n"
        f"### Valid Column Inventory\n{column_inventory}\n\n"
        f"{dataset_context}\n\n"
        f"### Researcher Request\n{cleaned_request}\n"
    )
