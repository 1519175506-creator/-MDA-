#!/usr/bin/env python3
"""Thesis main regression entry — delegates to repo scripts/."""
from __future__ import annotations

import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
runpy.run_path(str(ROOT / "scripts" / "run_tail_jump_main_regression.py"), run_name="__main__")
