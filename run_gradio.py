#!/usr/bin/env python3
"""SA3 Studio entry point — launches the Gradio UI.

Usage:
    uv run python run_gradio.py
    # or after pip install: sa3-studio
"""

import sys
from pathlib import Path

# Ensure src/ is on path so `sa3_studio` imports work
sys.path.insert(0, str(Path(__file__).parent / "src"))

from sa3_studio.run_gradio import main  # noqa: F401 — delegates to the real entry point

if __name__ == "__main__":
    main()
