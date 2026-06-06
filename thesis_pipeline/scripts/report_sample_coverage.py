#!/usr/bin/env python3
"""Sample coverage funnel — delegates to repo scripts/."""
from __future__ import annotations

import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
runpy.run_path(str(ROOT / "scripts" / "report_sample_coverage.py"), run_name="__main__")
