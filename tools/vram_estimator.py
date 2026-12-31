#!/usr/bin/env python3
"""Launcher for `python tools/vram_estimator.py ...` from a checkout. The code is in src/llm_lab/vram.py."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from llm_lab.vram import main  # noqa: E402

if __name__ == "__main__":
    main()
