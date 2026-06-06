from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from openpyxl import load_workbook

from interactive_factor.config import ARTIFACTS_DIR, DATA_DIR, MIN_QSUBJ_CHARS, SSE_DATA_DIR

SCODE_PATTERN = re.compile(r"^\d{6}$")

REQUIRED_COLS = ("Scode", "Qtm", "Qsubj")


@dataclass(frozen=True)
class RawRow:
    source_relpath: str
    excel_row: int
    fields: dict[str, Any]


def discover_xlsx_files(data_dir: Path | None = None, *, sort_by_size: bool = False) -> list[Path]:
    root = data_dir or DATA_DIR
    paths = sorted(root.rglob("用户与公司问答*.xlsx"))
    paths = [p for p in paths if p.is_file() and not p.name.startswith("~$")]
    if sort_by_size:
        paths = sorted(paths, key=lambda p: p.stat().st_size)
    return paths


_YEAR_DIR = re.compile(r"^\d{4}$")


def xlsx_paths_by_year_folder(data_dir: Path | None = None) -> dict[str, list[Path]]:
    """Group xlsx paths by first directory segment under data root (e.g. 2024/... -> '2024')."""
    root = (data_dir or DATA_DIR).resolve()
    by_year: dict[str, list[Path]] = {}
    for p in discover_xlsx_files(root):
        try:
            rel = p.resolve().relative_to(root)
        except ValueError:
            continue
        if not rel.parts:
            continue
        head = rel.parts[0]
        if _YEAR_DIR.fullmatch(head):
            by_year.setdefault(head, []).append(p)
    for y in by_year:
        by_year[y].sort()
    return dict(sorted(by_year.items()))


def sample_rows_per_year(
    *,
    per_year_rows: int | None,
    total_n: int,
    seed: int,
    data_dir: Path | None = None,
    show_progress: bool = True,
) -> list[dict[str, Any]]:
    """Take up to `per_year_rows` cleaned rows per calendar-year folder, then stop (no full-file scan).

    If `per_year_rows` is None, split `total_n` as evenly as possible across years (first years get +1).
    Rows are read in shuffled-within-year file order until quota for that year is met (biased vs full corpus).
    """
    import random

    if show_progress:
        from tqdm import tqdm

        def pbar(it, **kw):
            return tqdm(it, **kw)

    else:

        def pbar(it, **kw):
            return it

    rng = random.Random(seed)
    root = (data_dir or DATA_DIR).resolve()
    by_year = xlsx_paths_by_year_folder(root)
    if not by_year:
        return []
    years = list(by_year.keys())
    ny = len(years)
    if per_year_rows is not None:
        quotas = {y: max(0, int(per_year_rows)) for y in years}
    else:
        tn = max(0, int(total_n))
        base, rem = divmod(tn, ny)
        quotas = {years[i]: base + (1 if i < rem else 0) for i in range(ny)}

    out: list[dict[str, Any]] = []
    for year in pbar(years, desc="按年抽样", unit="年"):
        quota = quotas.get(year, 0)
        if quota <= 0:
            continue
        files = list(by_year[year])
        rng.shuffle(files)
        got = 0
        for path in files:
            if got >= quota:
                break
            for row in iter_clean_rows_from_xlsx(path, root):
                if got >= quota:
                    break
                out.append(row)
                got += 1
    return out


def stable_sample_id(source_relpath: str, excel_row: int, qsubj: str) -> str:
    payload = f"{source_relpath}|{excel_row}|{qsubj}".encode("utf-8", errors="ignore")
    return hashlib.sha256(payload).hexdigest()[:24]


def _parse_qtm(value: Any) -> pd.Timestamp | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    if isinstance(value, pd.Timestamp):
        return value if pd.notna(value) else None
    ts = pd.to_datetime(value, errors="coerce")
    if pd.isna(ts):
        return None
    return ts


def clean_row_dict(
    row: dict[str, Any],
    source_relpath: str,
    excel_row: int,
) -> dict[str, Any] | None:
    scode = str(row.get("Scode", "") or "").strip()
    if not SCODE_PATTERN.fullmatch(scode):
        return None
    qsubj = str(row.get("Qsubj", "") or "").strip()
    if len(qsubj) < MIN_QSUBJ_CHARS:
        return None
    qtm = _parse_qtm(row.get("Qtm"))
    if qtm is None:
        return None
    sid = stable_sample_id(source_relpath, excel_row, qsubj)
    out = {
        "sample_id": sid,
        "scode": scode,
        "qtm": qtm,
        "qsubj": qsubj,
        "source_relpath": source_relpath,
        "excel_row": excel_row,
        "exchange": "SZSE",
    }
    for k in ("From", "Coname", "Usertp", "Usernm", "Wpaonot", "Recvtm", "Reply", "Words1", "Words2"):
        if k in row and row[k] is not None and not (isinstance(row[k], float) and pd.isna(row[k])):
            out[k.lower()] = row[k]
    return out


def _row_tuple_to_dict(header_tuple: tuple[Any, ...], values: tuple[Any, ...]) -> dict[str, Any]:
    d: dict[str, Any] = {}
    for i, name in enumerate(header_tuple):
        if name is None:
            continue
        key = str(name).strip()
        if not key:
            continue
        d[key] = values[i] if i < len(values) else None
    return d


def iter_clean_rows_from_xlsx(
    path: Path,
    data_root: Path | None = None,
) -> Iterator[dict[str, Any]]:
    """Stream cleaned rows from one xlsx using read-only mode."""
    root = (data_root or DATA_DIR).resolve()
    path = path.resolve()
    try:
        rel = str(path.relative_to(root))
    except ValueError:
        rel = path.name

    wb = load_workbook(path, read_only=True, data_only=True)
    try:
        ws = wb.active
        rows = ws.iter_rows(values_only=True)
        header_tuple = next(rows)
        if header_tuple is None:
            return
        header = tuple(str(c).strip() if c is not None else "" for c in header_tuple)
        missing = [c for c in REQUIRED_COLS if c not in header_tuple]
        if missing:
            wb.close()
            raise ValueError(f"{path}: missing columns {missing}, got {header_tuple}")

        excel_row = 1
        for values in rows:
            excel_row += 1
            if values is None:
                continue
            raw = _row_tuple_to_dict(header_tuple, values)
            cleaned = clean_row_dict(raw, rel, excel_row)
            if cleaned is None:
                continue
            yield cleaned
    finally:
        wb.close()


def load_all_clean_concat(
    data_dir: Path | None = None,
    paths: list[Path] | None = None,
) -> pd.DataFrame:
    """Load every xlsx into one DataFrame (high memory). Prefer streaming APIs for huge data."""
    files = paths or discover_xlsx_files(data_dir)
    parts: list[pd.DataFrame] = []
    root = (data_dir or DATA_DIR).resolve()
    for p in files:
        rel = str(p.resolve().relative_to(root)) if p.resolve().is_relative_to(root) else p.name
        rows = list(iter_clean_rows_from_xlsx(p, data_root=root))
        if not rows:
            continue
        df = pd.DataFrame(rows)
        df["source_file"] = rel
        parts.append(df)
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)


def reservoir_sample_rows(
    k: int,
    *,
    seed: int,
    data_dir: Path | None = None,
    paths: list[Path] | None = None,
    max_files: int | None = None,
    max_rows_per_file: int | None = None,
    sort_files_by_size: bool = False,
    show_progress: bool = True,
) -> list[dict[str, Any]]:
    """Reservoir sample k cleaned rows uniformly from all xlsx without storing full corpus."""
    import random

    if show_progress:
        from tqdm import tqdm

        def pbar(it, **kw):
            return tqdm(it, **kw)

    else:

        def pbar(it, **kw):
            return it

    rng = random.Random(seed)
    reservoir: list[dict[str, Any]] = []
    n_seen = 0
    root = data_dir or DATA_DIR
    file_list = paths or discover_xlsx_files(root, sort_by_size=sort_files_by_size)
    if max_files is not None:
        file_list = file_list[: max(0, int(max_files))]
    for path in pbar(file_list, desc="水库抽样·文件", unit="file"):
        n_in_file = 0
        rows_it = iter_clean_rows_from_xlsx(path, data_root=root)
        rows_it = pbar(
            rows_it,
            desc=path.name[:44],
            unit="行",
            leave=False,
            mininterval=0.3,
        )
        for row in rows_it:
            if max_rows_per_file is not None and n_in_file >= max_rows_per_file:
                break
            n_in_file += 1
            n_seen += 1
            if len(reservoir) < k:
                reservoir.append(row)
            else:
                j = rng.randint(1, n_seen)
                if j <= k:
                    reservoir[j - 1] = row
    return reservoir


def dedupe_dataframe(df: pd.DataFrame, subset: tuple[str, ...] | None = None) -> pd.DataFrame:
    if df.empty:
        return df
    sub = subset or ("scode", "qtm", "qsubj")
    return df.drop_duplicates(subset=list(sub), keep="first").reset_index(drop=True)


def write_data_stats(
    data_dir: Path | None = None,
    out_path: Path | None = None,
    *,
    max_files: int | None = None,
    sort_by_size: bool = False,
) -> Path:
    """Count cleaned rows per file without full concat."""
    root = data_dir or DATA_DIR
    stats: dict[str, Any] = {"data_dir": str(root), "files": {}}
    total = 0
    files = discover_xlsx_files(root, sort_by_size=sort_by_size)
    if max_files is not None:
        files = files[: max(0, int(max_files))]
    for p in files:
        n = sum(1 for _ in iter_clean_rows_from_xlsx(p, root))
        rel = str(p.resolve().relative_to(root.resolve())) if p.resolve().is_relative_to(root.resolve()) else p.name
        stats["files"][rel] = n
        total += n
    stats["total_clean_rows"] = total
    if max_files is not None:
        stats["max_files"] = int(max_files)
    out = out_path or (ARTIFACTS_DIR / "data_stats.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


_SSE_DATE = re.compile(r"(\d{4})年(\d{1,2})月(\d{1,2})日")


def _parse_sse_question_date(raw: Any) -> str | None:
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return None
    s = str(raw).strip()
    m = _SSE_DATE.search(s)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        return f"{y:04d}-{mo:02d}-{d:02d}"
    ts = pd.to_datetime(s, errors="coerce")
    if pd.isna(ts):
        return None
    return pd.Timestamp(ts).strftime("%Y-%m-%d")


def discover_sse_csv_files(data_dir: Path | None = None, *, sort_by_size: bool = False) -> list[Path]:
    """List SSE interactive CSV files (SH.600000.csv style)."""
    root = (data_dir or SSE_DATA_DIR).resolve()
    paths = sorted(root.glob("SH.*.csv"))
    paths = [p for p in paths if p.is_file()]
    if sort_by_size:
        paths = sorted(paths, key=lambda p: p.stat().st_size)
    return paths


def clean_sse_row_dict(row: dict[str, Any], source_relpath: str, csv_row: int) -> dict[str, Any] | None:
    """Map SSE CSV row to unified cleaned schema (scode, qtm, qsubj, ...)."""
    from interactive_factor.scode import normalize_scode

    symbol = row.get("symbol") or row.get("Symbol")
    scode = normalize_scode(symbol)
    if scode is None:
        return None
    qsubj = row.get("question") or row.get("Question")
    if qsubj is None or (isinstance(qsubj, float) and pd.isna(qsubj)):
        return None
    qsubj = str(qsubj).strip()
    if len(qsubj) < MIN_QSUBJ_CHARS:
        return None
    qtm = _parse_sse_question_date(row.get("questionDate") or row.get("QuestionDate"))
    if qtm is None:
        return None
    out: dict[str, Any] = {
        "sample_id": hashlib.sha256(f"{source_relpath}:{csv_row}:{scode}:{qtm}:{qsubj}".encode()).hexdigest()[:16],
        "scode": scode,
        "qtm": qtm,
        "qsubj": qsubj,
        "source_relpath": source_relpath,
        "excel_row": csv_row,
        "exchange": "SSE",
    }
    for src, dst in (("answer", "reply"), ("shortName", "coname")):
        if src in row and row[src] is not None and not (isinstance(row[src], float) and pd.isna(row[src])):
            out[dst] = row[src]
    return out


def iter_clean_rows_from_sse_csv(
    path: Path,
    data_root: Path | None = None,
) -> Iterator[dict[str, Any]]:
    """Stream cleaned rows from one SSE CSV."""
    root = (data_root or SSE_DATA_DIR).resolve()
    path = path.resolve()
    try:
        rel = str(path.relative_to(root))
    except ValueError:
        rel = path.name
    csv_row = 0
    for chunk in pd.read_csv(path, chunksize=20_000, low_memory=False):
        for _, raw in chunk.iterrows():
            csv_row += 1
            cleaned = clean_sse_row_dict(raw.to_dict(), rel, csv_row)
            if cleaned is None:
                continue
            yield cleaned
