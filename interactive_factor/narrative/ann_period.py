"""Aggregate announcement texts into MD&A report-period windows."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from tqdm import tqdm

from interactive_factor.config import (
    ANN_LLM_MAX_CHARS,
    ANN_MAX_DOCS_PER_WINDOW,
    ARTIFACTS_DIR,
    MIN_ANNOUNCEMENTS_PERIOD,
    NARRATIVE_WINDOW_DAYS,
)
from interactive_factor.narrative.align import normalize_scode, window_bounds
from interactive_factor.narrative.ann_io import read_ann_text


def _period_key(scode: str, anatime: pd.Timestamp) -> str:
    return f"{scode}_{pd.Timestamp(anatime).date()}"


def _compose_window_text(docs: pd.DataFrame, *, max_chars: int) -> tuple[str, bool]:
    parts: list[str] = []
    truncated = False
    for row in docs.itertuples(index=False):
        title = str(getattr(row, "announcementTitle", "") or "").strip()
        path = getattr(row, "ann_txt_path", None)
        body, body_trunc = read_ann_text(path)
        if body_trunc:
            truncated = True
        header = f"【公告】{title}（{getattr(row, 'announcementDate').date()}）"
        chunk = f"{header}\n{body}".strip()
        parts.append(chunk)
    text = "\n\n".join(parts).strip()
    if len(text) > max_chars:
        head = max_chars // 2
        tail = max_chars - head
        text = text[:head] + "\n...\n" + text[-tail:]
        truncated = True
    return text, truncated


def build_ann_period_panel(
    mda_period: pd.DataFrame,
    ann_catalog: pd.DataFrame,
    *,
    window_days: int = NARRATIVE_WINDOW_DAYS,
    min_announcements: int = MIN_ANNOUNCEMENTS_PERIOD,
    max_docs_per_window: int = ANN_MAX_DOCS_PER_WINDOW,
    llm_max_chars: int = ANN_LLM_MAX_CHARS,
    out_parquet: Path | None = None,
) -> pd.DataFrame:
    mda = mda_period.copy()
    mda["scode"] = mda["scode"].map(normalize_scode)
    mda["anatime"] = pd.to_datetime(mda["anatime"], errors="coerce")
    mda = mda.dropna(subset=["scode", "anatime"]).copy()

    cat = ann_catalog.copy()
    cat["scode"] = cat["scode"].map(normalize_scode)
    cat["announcementDate"] = pd.to_datetime(cat["announcementDate"], errors="coerce")
    cat = cat.dropna(subset=["scode", "announcementDate"]).copy()
    cat = cat.sort_values(["scode", "announcementDate"])

    by_scode: dict[str, pd.DataFrame] = {
        str(k): v.copy() for k, v in cat.groupby("scode", sort=False)
    }

    rows: list[dict] = []
    for rec in tqdm(mda.itertuples(index=False), total=len(mda), desc="ann windows"):
        scode = normalize_scode(getattr(rec, "scode"))
        anatime = pd.Timestamp(getattr(rec, "anatime"))
        if not scode:
            continue
        sub = by_scode.get(scode)
        if sub is None or sub.empty:
            continue
        start, end = window_bounds(anatime, window_days=window_days)
        win = sub.loc[(sub["announcementDate"] >= start) & (sub["announcementDate"] <= end)].copy()
        n_ann = int(len(win))
        if n_ann < int(min_announcements):
            continue
        if n_ann > int(max_docs_per_window):
            win = win.tail(int(max_docs_per_window)).copy()
        text, truncated = _compose_window_text(win, max_chars=int(llm_max_chars))
        if not text.strip():
            continue
        rows.append(
            {
                "scode": scode,
                "anatime": anatime,
                "ann_period_key": _period_key(scode, anatime),
                "window_start": start,
                "window_end": end,
                "ann_count": n_ann,
                "ann_char_total": float(win["char_count"].fillna(0).sum()),
                "ann_ids": ",".join(win["announcementId"].astype(str).tolist()),
                "ann_text": text,
                "ann_text_truncated": bool(truncated),
            }
        )

    out = pd.DataFrame(rows)
    if out_parquet is None:
        out_parquet = ARTIFACTS_DIR / "ann_period.parquet"
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_parquet, index=False)
    return out
