#!/usr/bin/env python3
"""Export H1 / H1' / H3 main spec tables — delegates to repo scripts/."""
from __future__ import annotations

import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
runpy.run_path(str(ROOT / "scripts" / "run_recommended_main_specs.py"), run_name="__main__")
