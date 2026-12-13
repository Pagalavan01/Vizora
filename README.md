# Vizora

AI-powered scientific research and data analysis toolkit.

## Capabilities

### Phase 1 & Phase 2: Provider-Independent LLM Client & Local Dataset Intelligence

- `Vizora()` and `Vizora.from_env()` work without LLM credentials for local dataset profiling; credentials are validated only when an AI feature is invoked.
- `ai.load_data(df)` validates, defensively copies, and profiles a `pandas.DataFrame` locally with zero LLM API calls, preserving duplicate and colliding column labels (such as `1` and `"1"`).
- `ai.dataset_profile` exposes structured metadata, data quality metrics, and numerical/categorical/datetime summaries.
- `ai.get_dataset_summary()` returns a strict JSON-compatible dictionary.
- `ai.get_llm_context()` formats metadata and calculated summaries into compact, privacy-conscious analytical context without sending raw rows.

### Phase 3: AI Chart Generation (`ai_chart`)

Phase 3 adds natural-language chart generation via `src/vizora/chart_prompts.py`, `src/vizora/charts.py`, and `src/vizora/execution.py`:

- **Natural-language chart specification:** `ai.ai_chart(prompt)` uses the configured LLM provider and compact `DatasetProfile` metadata (never raw dataset rows or API keys) to produce a structured JSON chart specification.
- **Validation & controlled execution:** Specifications are validated against actual DataFrame columns, data types, and statistical suitability before generating Python plotting code. Arbitrary LLM-returned Python is never executed (`exec()` is never used); charts render strictly through Vizora's trusted internal Matplotlib/Seaborn templates.
- **Inspectable & separated output:** `result.code` exposes clean, reproducible Matplotlib/Seaborn code (`print(result.code)`) separately from chart rendering (`result.render()` displays only the chart).
- **Automatic notebook rendering:** `ai.ai_chart(prompt)` defaults to `render=True`, automatically rendering and displaying the chart in Jupyter notebooks (pass `render=False` to defer rendering), while returning a rendered `ChartResult` cleanly in ordinary Python scripts.
- **Figure & Axes access:** `result.figure` and `result.axes` expose the isolated `matplotlib.figure.Figure` and `Axes` without mutating global pyplot state or the loaded DataFrame.
- **Publication-ready exports:** Export to `.png`, `.svg`, and `.pdf` via `result.save(path, dpi=300)` with tight bounding boxes without triggering extra LLM requests or notebook displays.

#### Supported Chart Types

1. `correlation_heatmap` — Pearson, Spearman, or Kendall correlation matrix for numerical variables
2. `histogram` — Numerical distributions with optional KDE and categorical grouping
3. `boxplot` — Single, grouped, or multi-column numerical boxplots
4. `scatter` — Numerical scatter plots with optional `hue` grouping
5. `regression_scatter` — Scatter plots with OLS/polynomial regression fits and suitability checks
6. `line` — Line charts across datetime, numerical, or ordered categorical axes
7. `bar` — Categorical/discrete count and aggregated bar charts (vertical or horizontal)
8. `distribution_comparison` — KDE, violin, stepped histogram, or ECDF comparisons across groups or columns
9. `time_trend` — Monthly and yearly trend visualizations from datetime, ISO-8601 date, or yearly columns

### Complete Chart Generation Example

```python
import pandas as pd
from vizora import Vizora

df = pd.read_csv("research_dataset.csv")

ai = Vizora.from_env()
ai.load_data(df)

# 1. Generate a chart (automatically renders and displays in Jupyter)
result = ai.ai_chart(
    "Generate a correlation heatmap for all numerical variables"
)

# 2. Inspect the generated Python code separately
print(result.code)

# 3. Re-display the existing chart in Jupyter (or render if render=False was used)
result.render()

# Access Matplotlib Figure and Axes directly if needed
fig, ax = result.figure, result.axes

# 4. Export to PNG, SVG, or PDF
result.save("correlation_heatmap.png", dpi=300)
result.save("correlation_heatmap.svg")
result.save("correlation_heatmap.pdf")

# Optional: release figure memory when done
result.close()
```

### Known Limitations (Phase 3)

- Chart generation is intentionally constrained to the 9 supported Matplotlib/Seaborn chart types above; requests outside this set (e.g., 3D plots, radar charts, interactive Plotly widgets) raise `ChartSpecificationError`.
- Only `google` (Google Gemini) is currently registered as a live LLM provider adapter; additional providers are planned for Phase 6.
- Time-trend charts require true `datetime` columns, unambiguous ISO-8601 date strings, or integer years (for yearly trends); ambiguous date strings (e.g., `01/02/2025`) are rejected rather than guessed.
- Regression scatter plots require at least 3 finite observations (more for higher polynomial orders) and non-constant predictor values.

## Setup

1. Install dependencies (Python >= 3.12, `pandas`, `matplotlib`, `seaborn`, `google-genai`, `python-dotenv`):

```bash
pip install -r requirements.txt
```

2. Configure your `.env` file in the repository root (see `.env.example`):

```env
VIZORA_PROVIDER=google
GEMINI_MODEL=gemini-4-hydrogen
GEMINI_API_KEY=your_api_key_here
```

> **Security:** Never commit `.env` or hardcode API keys in code or notebooks.

3. Run the Gemini connection test (from the repository root):

```bash
python tests/test_gemini_connection.py
```

4. Run the automated unit tests:

```bash
pytest
```
