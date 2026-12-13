# Vizora

AI-powered scientific research and data analysis toolkit.

## Phase 2 Status

Phase 2 adds local Pandas dataset intelligence via `src/vizora/dataset.py`:

- `Vizora()` and `Vizora.from_env()` work without LLM credentials for local dataset profiling; credentials are validated only when an AI feature is invoked.
- `ai.load_data(df)` validates, defensively copies, and profiles a `pandas.DataFrame` locally with zero LLM API calls, preserving duplicate and colliding column labels (such as `1` and `"1"`).
- `ai.dataset_profile` exposes structured metadata, data quality metrics, and numerical/categorical/datetime summaries.
- `ai.get_dataset_summary()` returns a strict JSON-compatible dictionary.
- `ai.get_llm_context()` formats metadata and calculated summaries into compact, privacy-conscious analytical context without sending raw rows.

### Quick Dataset Example

```python
import pandas as pd
from vizora import Vizora

# Works locally even before configuring an LLM API key
ai = Vizora()
df = pd.read_csv("research_dataset.csv")

profile = ai.load_data(df)
summary = ai.get_dataset_summary()
context = ai.get_llm_context(focus="distributions and missing values")
```

## Setup

1. Install dependencies:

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
