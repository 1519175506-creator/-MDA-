"""Convert local HS300 matrix / TuShare index_weight to unified long format."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from interactive_factor.config import HS300_WEIGHT_DIR, THESIS_RAW_DATA_ROOT
from interactive_factor.market.hs300_io import scode_to_ts_code, ts_code_to_scode


def build_index_weight_from_matrix(
    matrix_path: Path | None = None,
    period_dates_path: Path | None = None,
    out_path: Path | None = None,
) -> Path:
    """Build index_weight long table from semi-annual 0/1 matrix (PIT-safe semi-annual)."""
    matrix_path = matrix_path or (THESIS_RAW_DATA_ROOT / "HS300_Constituents" / "hs300_constituents_matrix.csv")
    period_dates_path = period_dates_path or (
        THESIS_RAW_DATA_ROOT / "HS300_Constituents" / "hs300_history_by_inclusion_date.csv"
    )
    out_path = out_path or (HS300_WEIGHT_DIR / "hs300_index_weight_201906_202512.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    m = pd.read_csv(matrix_path)
    code_col = "品种代码" if "品种代码" in m.columns else m.columns[0]
    period_cols = [c for c in m.columns if str(c).startswith("in_")]

    period_to_ymd: dict[str, int] = {}
    if period_dates_path.is_file():
        inc = pd.read_csv(period_dates_path)
        if "period" in inc.columns and "period_date" in inc.columns:
            for period, g in inc.groupby("period"):
                d = pd.to_datetime(g["period_date"].iloc[0])
                period_to_ymd[str(period)] = int(d.strftime("%Y%m%d"))

    rows: list[dict] = []
    for col in period_cols:
        period = str(col).replace("in_", "")
        trade_date = period_to_ymd.get(period)
        if trade_date is None:
            y, mo = period.split("-")
            trade_date = int(f"{y}{mo}15")
        members = m.loc[pd.to_numeric(m[col], errors="coerce").fillna(0).astype(int) == 1, code_col]
        for sc in members:
            scode = str(sc).zfill(6)
            rows.append(
                {
                    "index_code": "000300.SH",
                    "con_code": scode_to_ts_code(scode),
                    "trade_date": trade_date,
                    "weight": float("nan"),
                }
            )
    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False, encoding="utf-8-sig")
    rebalance = df.groupby("trade_date").size().reset_index(name="n")
    rebalance.to_csv(out_path.parent / "hs300_rebalance_dates.csv", index=False, encoding="utf-8-sig")
    return out_path
