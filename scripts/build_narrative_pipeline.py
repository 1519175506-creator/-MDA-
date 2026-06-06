#!/usr/bin/env python3
"""Run full multi-source narrative gap pipeline (MD&A + interactive + guba)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from interactive_factor.cli import cmd_narrative_build  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description="Build narrative gap thesis artifacts")
    p.add_argument("--skip-guba", action="store_true")
    p.add_argument("--no-lora", action="store_true")
    p.add_argument("--year-start", type=int, default=2020)
    p.add_argument("--year-end", type=int, default=2024)
    args = p.parse_args()
    ns = argparse.Namespace(
        mda_dir="",
        guba_dir="",
        monthly_panel=str(_ROOT / "artifacts" / "monthly_factor_panel.parquet"),
        model_dir=str(_ROOT / "artifacts" / "model_lora_v2"),
        year_start=args.year_start,
        year_end=args.year_end,
        window_days=90,
        min_questions=5,
        guba_max_posts=500,
        skip_guba=args.skip_guba,
        no_lora=args.no_lora,
        mda_out="",
        interactive_out="",
        guba_out="",
        out="",
        out_xlsx="",
        qc_top_n=20,
    )
    return cmd_narrative_build(ns)


if __name__ == "__main__":
    raise SystemExit(main())
