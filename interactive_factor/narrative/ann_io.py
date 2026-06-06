"""Load announcement txt catalog from index parquet + RawData txt tree."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from interactive_factor.config import (
    ANN_INDEX_PARQUET,
    ANN_MIN_CHARS,
    ANN_TXT_DIR,
    ARTIFACTS_DIR,
)
from interactive_factor.narrative.align import filter_by_universe, normalize_scode

_PAGE_NO_RE = re.compile(r"^\s*[-—]?\s*\d+\s*[-—]?\s*$")
_MULTI_BLANK_RE = re.compile(r"\n{3,}")
_URL_DATE_RE = re.compile(r"/(\d{4}-\d{2}-\d{2})/")


def _parse_date_from_url(value: str | None) -> pd.Timestamp | None:
    if not value:
        return None
    m = _URL_DATE_RE.search(str(value))
    if not m:
        return None
    ts = pd.to_datetime(m.group(1), errors="coerce")
    return None if pd.isna(ts) else pd.Timestamp(ts)


def _load_raw_jsonl_dates(path: Path) -> pd.DataFrame:
    if not path.is_file():
        return pd.DataFrame(columns=["announcementId", "announcementDate_jsonl"])
    rows: list[dict[str, str]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            ann_id = str(obj.get("announcementId") or "").strip()
            if not ann_id:
                continue
            ts = obj.get("announcementTime")
            dt = pd.to_datetime(ts, unit="ms", errors="coerce") if ts is not None else pd.NaT
            if pd.isna(dt) and obj.get("announcementDate"):
                dt = pd.to_datetime(obj.get("announcementDate"), errors="coerce")
            if pd.isna(dt):
                continue
            rows.append({"announcementId": ann_id, "announcementDate_jsonl": pd.Timestamp(dt)})
    if not rows:
        return pd.DataFrame(columns=["announcementId", "announcementDate_jsonl"])
    return pd.DataFrame(rows).drop_duplicates("announcementId", keep="last")


def enrich_ann_dates(
    df: pd.DataFrame,
    *,
    raw_jsonl_path: Path | None = None,
    metadata_csv: Path | None = None,
) -> pd.DataFrame:
    out = df.copy()
    out["announcementId"] = out["announcementId"].astype(str)
    out["announcementDate"] = pd.to_datetime(out.get("announcementDate"), errors="coerce")

    for col in ("pdf_url", "adjunctUrl"):
        if col in out.columns:
            parsed = out[col].map(_parse_date_from_url)
            out["announcementDate"] = out["announcementDate"].fillna(pd.to_datetime(parsed, errors="coerce"))

    meta_path = metadata_csv or (ANN_INDEX_PARQUET.parent / "announcements_filtered.csv")
    if meta_path.is_file():
        meta = pd.read_csv(meta_path, dtype={"announcementId": str})
        if "announcementDate" in meta.columns:
            meta = meta[["announcementId", "announcementDate"]].rename(
                columns={"announcementDate": "announcementDate_meta"}
            )
            out = out.merge(meta.drop_duplicates("announcementId"), on="announcementId", how="left")
            out["announcementDate"] = out["announcementDate"].fillna(
                pd.to_datetime(out["announcementDate_meta"], errors="coerce")
            )
            out = out.drop(columns=["announcementDate_meta"])

    jsonl_path = raw_jsonl_path or (ANN_INDEX_PARQUET.parent / "announcements_raw.jsonl")
    meta_jsonl = _load_raw_jsonl_dates(jsonl_path)
    if not meta_jsonl.empty:
        out = out.merge(meta_jsonl, on="announcementId", how="left")
        out["announcementDate"] = out["announcementDate"].fillna(
            pd.to_datetime(out["announcementDate_jsonl"], errors="coerce")
        )
        out = out.drop(columns=["announcementDate_jsonl"])

    if "year" in out.columns:
        year_fallback = pd.to_datetime(
            out["year"].astype("Int64").astype(str) + "-07-01",
            errors="coerce",
        )
        out["announcementDate"] = out["announcementDate"].fillna(year_fallback)

    return out


def clean_ann_text(text: str) -> str:
    lines = []
    for line in (text or "").splitlines():
        s = line.strip()
        if not s:
            lines.append("")
            continue
        if _PAGE_NO_RE.match(s):
            continue
        lines.append(s)
    out = "\n".join(lines).strip()
    out = _MULTI_BLANK_RE.sub("\n\n", out)
    return out


def read_ann_text(path: Path | str | None, *, max_chars: int = 0) -> tuple[str, bool]:
    if not path:
        return "", False
    fp = Path(path)
    if not fp.is_file():
        return "", False
    raw = fp.read_text(encoding="utf-8", errors="ignore")
    text = clean_ann_text(raw)
    if max_chars > 0 and len(text) > max_chars:
        head = max_chars // 2
        tail = max_chars - head
        return text[:head] + "\n...\n" + text[-tail:], True
    return text, False


def _resolve_txt_path(row: pd.Series, txt_root: Path) -> Path | None:
    txt_path = row.get("txt_path")
    if isinstance(txt_path, str) and txt_path.strip():
        p = Path(txt_path)
        if p.is_file():
            return p
    ann_id = str(row.get("announcementId") or "").strip()
    scode = normalize_scode(row.get("secCode") or row.get("scode"))
    year = row.get("year")
    if not ann_id or not scode or pd.isna(year):
        return None
    p = txt_root / scode / str(int(year)) / f"{ann_id}.txt"
    return p if p.is_file() else None


def load_ann_catalog(
    *,
    index_path: Path | None = None,
    txt_root: Path | None = None,
    min_chars: int = ANN_MIN_CHARS,
    out_parquet: Path | None = None,
) -> pd.DataFrame:
    index_path = (index_path or ANN_INDEX_PARQUET).resolve()
    txt_root = (txt_root or ANN_TXT_DIR).resolve()
    if not index_path.is_file():
        raise FileNotFoundError(f"Announcement index not found: {index_path}")

    df = pd.read_parquet(index_path)
    if df.empty:
        raise RuntimeError(f"Empty announcement index: {index_path}")

    df = df.copy()
    df["announcementId"] = df["announcementId"].astype(str)
    if "secCode" in df.columns:
        df["scode"] = df["secCode"].map(normalize_scode)
    elif "scode" in df.columns:
        df["scode"] = df["scode"].map(normalize_scode)
    else:
        raise ValueError("index missing secCode/scode")

    df = enrich_ann_dates(df)
    df["announcementDate"] = pd.to_datetime(df.get("announcementDate"), errors="coerce")
    df["char_count"] = pd.to_numeric(df.get("char_count"), errors="coerce")
    df = df.dropna(subset=["scode", "announcementDate"])
    df = df.loc[df["char_count"].fillna(0) >= int(min_chars)].copy()

    txt_paths: list[str | None] = []
    exists: list[bool] = []
    for row in df.itertuples(index=False):
        rec = row._asdict()
        p = _resolve_txt_path(pd.Series(rec), txt_root)
        txt_paths.append(str(p) if p else None)
        exists.append(p is not None)
    df["ann_txt_path"] = txt_paths
    df["ann_txt_exists"] = exists
    df = df.loc[df["ann_txt_exists"]].copy()
    df = filter_by_universe(df)

    keep = [
        c
        for c in (
            "announcementId",
            "scode",
            "announcementDate",
            "announcementTitle",
            "char_count",
            "page_count",
            "year",
            "ann_txt_path",
            "ann_txt_exists",
            "secName",
        )
        if c in df.columns
    ]
    out = df[keep].drop_duplicates(subset=["announcementId"], keep="last").copy()
    out = out.sort_values(["scode", "announcementDate", "announcementId"]).reset_index(drop=True)

    if out_parquet is None:
        out_parquet = ARTIFACTS_DIR / "ann_catalog.parquet"
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_parquet, index=False)
    return out


def build_ann_catalog_qc(catalog: pd.DataFrame) -> dict:
    by_year = (
        catalog.assign(year=catalog["announcementDate"].dt.year)
        .groupby("year")
        .size()
        .astype(int)
        .to_dict()
    )
    return {
        "n_rows": int(len(catalog)),
        "n_stocks": int(catalog["scode"].nunique()) if not catalog.empty else 0,
        "date_min": str(catalog["announcementDate"].min()) if not catalog.empty else None,
        "date_max": str(catalog["announcementDate"].max()) if not catalog.empty else None,
        "rows_by_year": {str(k): int(v) for k, v in by_year.items()},
        "median_char_count": float(catalog["char_count"].median()) if not catalog.empty else None,
    }


def write_ann_catalog_qc(catalog: pd.DataFrame, path: Path | None = None) -> dict:
    qc = build_ann_catalog_qc(catalog)
    out = path or (ARTIFACTS_DIR / "ann_catalog_qc.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(qc, ensure_ascii=False, indent=2), encoding="utf-8")
    qc["qc_json"] = str(out)
    return qc
