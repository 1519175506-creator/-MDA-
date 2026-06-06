#!/usr/bin/env python3
"""Merge external 2010-2015 HS300 xlsx + TuShare 2016-2025 into one semi-annual table."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from interactive_factor.config import ARTIFACTS_DIR
from interactive_factor.market.hs300_constituents_merge import export_merged_constituents_2010_2025

DEFAULT_EXTERNAL = ARTIFACTS_DIR / "incoming" / "2010-2015沪深300.xlsx"
RAWDATA_EXTERNAL = Path(
    "/Users/dori/Documents/毕业论文/RawData/HS300_Constituents/2010-2015沪深300.xlsx"
)
WECHAT_EXTERNAL = Path(
    "/Users/dori/Library/Containers/com.tencent.xinWeChat/Data/Documents/"
    "xwechat_files/wxid_t7s5kn82o9v922_f1c2/msg/file/2026-05/2010-2015沪深300.xlsx"
)


def _resolve_external(path: str) -> Path:
    if path:
        return Path(path)
    for cand in (RAWDATA_EXTERNAL, WECHAT_EXTERNAL, DEFAULT_EXTERNAL):
        if cand.is_file():
            return cand
    return DEFAULT_EXTERNAL


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--external", type=str, default="", help="2010-2015 xlsx path")
    ap.add_argument("--year-start", type=int, default=2010)
    ap.add_argument("--year-end", type=int, default=2025)
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    ext_path = _resolve_external(args.external)
    if not ext_path.is_file():
        print(
            f"error: place xlsx at {DEFAULT_EXTERNAL}\n"
            f"  or pass --external (WeChat path not found: {WECHAT_EXTERNAL})",
            file=sys.stderr,
        )
        return 1

    (ARTIFACTS_DIR / "incoming").mkdir(parents=True, exist_ok=True)
    if ext_path != DEFAULT_EXTERNAL and not DEFAULT_EXTERNAL.is_file():
        import shutil

        shutil.copy2(ext_path, DEFAULT_EXTERNAL)

    df, out, qc = export_merged_constituents_2010_2025(
        ext_path,
        year_start=args.year_start,
        year_end=args.year_end,
        out_csv=Path(args.out) if args.out else None,
    )
    print(json.dumps({"rows": len(df), "wrote": str(out), "qc": qc}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
