"""Phase 1 live connection test for Vizora's Google Gemini integration."""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running directly from the repository root before editable installation.
_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from vizora import Vizora, VizoraError

TEST_PROMPT = (
    "Explain the importance of exploratory data analysis in scientific research "
    "in three sentences."
)


def main() -> int:
    """Load configuration, query Gemini, and report connection status."""
    try:
        ai = Vizora.from_env()
        print(f"Initialized Vizora ({ai.provider_name}, model={ai.model}).")
        print(f"Prompt: {TEST_PROMPT}\n")

        response = ai.generate_text(TEST_PROMPT)
        print("Response:")
        print(response)
        print("\nConnection status: SUCCESS")
        return 0
    except VizoraError as exc:
        print(f"Connection status: FAILED ({type(exc).__name__}): {exc}")
        return 1
    except Exception as exc:
        print(f"Connection status: FAILED (Unexpected {type(exc).__name__}): {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
