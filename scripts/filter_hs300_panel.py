#!/usr/bin/env python3
"""Filter narrative_gap_panel to HS300 PIT universe."""

from __future__ import annotations

import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from interactive_factor.market.filter_panel import build_hs300_gap_panel


def main() -> int:
    df = build_hs300_gap_panel()
    print(json.dumps({"rows": len(df), "out": "artifacts/narrative_gap_hs300.parquet"}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
