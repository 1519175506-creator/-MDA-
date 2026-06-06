#!/usr/bin/env python3
"""Extend TuShare market parquet through end-date — delegates to repo scripts/."""
from __future__ import annotations

import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
runpy.run_path(str(ROOT / "scripts" / "extend_market_to_2025.py"), run_name="__main__")
