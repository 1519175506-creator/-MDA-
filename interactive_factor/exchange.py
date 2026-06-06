"""Route interactive Q&A by listing exchange: SSE (e互动) vs SZSE (互动易)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import pandas as pd

from interactive_factor.config import HS300_WEIGHT_DIR, SSE_DATA_DIR
from interactive_factor.scode import normalize_scode

Exchange = Literal["SSE", "SZSE", "UNKNOWN"]


def interactive_exchange(scode: str | None) -> Exchange:
    """Map 6-digit scode to the official interactive platform for that listing."""
    sc = normalize_scode(scode)
    if sc is None:
        return "UNKNOWN"
    if sc.startswith(("6", "9")):
        return "SSE"
    if sc.startswith(("0", "2", "3")):
        return "SZSE"
    return "UNKNOWN"


def exchange_routing_spec() -> dict[str, str | list[str]]:
    return {
        "SSE": "Shanghai e互动 (SH.*.csv under SSE_DATA_DIR); scode prefixes 6, 9",
        "SZSE": "Shenzhen 互动易 (xlsx under INTERACTIVE_DATA_DIR); scode prefixes 0, 2, 3",
        "UNKNOWN": "Other listings (e.g. BSE); excluded from merged interactive predictions",
        "sse_file_glob": "SH.*.csv only (ignore SZ.*.csv in SSE folder)",
    }


def filter_predictions_by_exchange(
    df: pd.DataFrame,
    exchange: Exchange,
    *,
    scode_col: str = "scode",
) -> pd.DataFrame:
    if df.empty or scode_col not in df.columns:
        return df.copy()
    out = df.copy()
    out["_route"] = out[scode_col].map(lambda x: interactive_exchange(x))
    return out.loc[out["_route"] == exchange].drop(columns=["_route"]).copy()


def filter_predictions_for_merge(df: pd.DataFrame, *, scode_col: str = "scode") -> pd.DataFrame:
    """Keep rows whose scode matches the routed exchange (drops UNKNOWN and cross-source)."""
    if df.empty or scode_col not in df.columns:
        return df.copy()
    out = df.copy()
    if "exchange" in out.columns:
        routed = out[scode_col].map(lambda x: interactive_exchange(x))
        return out.loc[out["exchange"].astype(str) == routed.astype(str)].copy()
    routes = out[scode_col].map(lambda x: interactive_exchange(x))
    return out.loc[routes.isin(["SSE", "SZSE"])].copy()


def load_hs300_sse_scodes(weight_path: Path | None = None) -> set[str]:
    """Distinct HS300 constituent scodes that route to SSE (Shanghai board)."""
    from interactive_factor.market.hs300_io import load_index_weight, ts_code_to_scode

    df = load_index_weight(weight_path or (HS300_WEIGHT_DIR / "hs300_index_weight_201906_202512.csv"))
    scodes: set[str] = set()
    for code in df["con_code"].dropna().astype(str).unique():
        sc = ts_code_to_scode(code)
        if sc and interactive_exchange(sc) == "SSE":
            scodes.add(sc)
    return scodes


def sse_csv_paths_for_scodes(
    scodes: set[str],
    data_dir: Path | None = None,
) -> list[Path]:
    root = (data_dir or SSE_DATA_DIR).resolve()
    paths: list[Path] = []
    for sc in sorted(scodes):
        p = root / f"SH.{sc}.csv"
        if p.is_file():
            paths.append(p)
    return paths


def scode_from_sse_csv_path(path: Path) -> str | None:
    name = path.name
    if not name.upper().startswith("SH.") or not name.lower().endswith(".csv"):
        return None
    return normalize_scode(name[3:-4])
