# Vizora

AI-powered scientific research and data analysis toolkit.

## Phase 1 Status

Phase 1 establishes the `vizora` Python package layout (`src/vizora/`), secure environment configuration via `.env`, an extensible LLM provider abstraction, and the Google Gemini provider (`google-genai`) with `gemini-4-hydrogen` as the configurable default model.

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
