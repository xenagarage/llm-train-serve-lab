#!/usr/bin/env python3
"""Launcher for `python train/compare_runs.py ...` from a checkout. The code is in src/llm_lab/train/compare.py."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from llm_lab.train.compare import main  # noqa: E402

if __name__ == "__main__":
    main()
