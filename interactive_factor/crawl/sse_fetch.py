"""Fetch SSE e互动 Q&A via akshare and merge into SH.*.csv schema."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd

from interactive_factor.scode import normalize_scode

SSE_CSV_COLUMNS = [
    "symbol",
    "shortName",
    "indexId",
    "question",
    "questionDate",
    "authorName",
    "authorCode",
    "answer",
    "answerDate",
]


@lru_cache(maxsize=1)
def _warm_akshare_uid_map() -> None:
    """Pre-load sns.sseinfo company uid map once per process (72 POST pages)."""
    from akshare.stock_feature.stock_sns_sseinfo import _fetch_stock_uid

    _fetch_stock_uid()


def fetch_sse_qa_akshare(symbol: str) -> pd.DataFrame:
    from akshare.stock_feature.stock_sns_sseinfo import stock_sns_sseinfo

    try:
        _warm_akshare_uid_map()
    except Exception:
        return pd.DataFrame(columns=SSE_CSV_COLUMNS)
    try:
        raw = stock_sns_sseinfo(symbol=symbol)
    except KeyError:
        # Some historical/delisted symbols may not exist in akshare's uid map.
        return pd.DataFrame(columns=SSE_CSV_COLUMNS)
    if raw is None or raw.empty:
        return pd.DataFrame(columns=SSE_CSV_COLUMNS)
    return akshare_to_sse_csv(raw, symbol)


def ensure_sse_symbol(df: pd.DataFrame, scode: str) -> pd.DataFrame:
    """Backfill symbol from filename when legacy rows have blank symbol."""
    sc = normalize_scode(scode) or scode
    if df.empty:
        return df
    out = df.copy()
    if "symbol" not in out.columns:
        out["symbol"] = sc
    else:

        def _fill(val: Any) -> str:
            parsed = normalize_scode(val)
            return parsed if parsed else sc

        out["symbol"] = out["symbol"].apply(_fill)
    return out


def akshare_to_sse_csv(raw: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """Map akshare Chinese columns to local SH.*.csv header."""
    sc = normalize_scode(symbol) or symbol
    rows: list[dict[str, Any]] = []
    for d in raw.to_dict(orient="records"):
        code = normalize_scode(d.get("股票代码")) or sc
        rows.append(
            {
                "symbol": code,
                "shortName": str(d.get("公司简称") or ""),
                "indexId": "",
                "question": str(d.get("问题") or ""),
                "questionDate": str(d.get("问题时间") or ""),
                "answer": str(d.get("回答") or ""),
                "answerDate": str(d.get("回答时间") or ""),
                "authorName": str(d.get("用户名") or ""),
                "authorCode": "",
            }
        )
    df = pd.DataFrame(rows)
    out = df[SSE_CSV_COLUMNS] if not df.empty else pd.DataFrame(columns=SSE_CSV_COLUMNS)
    return ensure_sse_symbol(out, sc)


def merge_sse_csv(existing: pd.DataFrame, new_df: pd.DataFrame, *, scode: str) -> pd.DataFrame:
    existing = ensure_sse_symbol(existing, scode)
    new_df = ensure_sse_symbol(new_df, scode)
    if existing.empty:
        out = new_df
    elif new_df.empty:
        out = existing
    else:
        out = pd.concat([existing, new_df], ignore_index=True)
    out = ensure_sse_symbol(out, scode)
    if out.empty:
        return out
    out["question"] = out["question"].astype(str).str.strip()
    out["questionDate"] = out["questionDate"].astype(str).str.strip()
    out = out.drop_duplicates(subset=["question", "questionDate"], keep="last")
    out["_sort"] = pd.to_datetime(out["questionDate"], format="mixed", errors="coerce")
    out = out.sort_values("_sort", ascending=False).drop(columns=["_sort"])
    return out[SSE_CSV_COLUMNS]


def write_sse_csv(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8")
