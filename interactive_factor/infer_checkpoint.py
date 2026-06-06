"""Checkpoint / resume helpers for infer_corpus_to_parquet."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq

from interactive_factor.scode import normalize_scode


def sse_shard_dir(out_parquet: Path) -> Path:
    """Per-scode prediction shards for resumable SSE infer."""
    return out_parquet.parent / f"{out_parquet.stem}_by_scode"


def quarantine_corrupt_parquet(parquet_path: Path) -> Path | None:
    """Move unreadable parquet aside. Returns backup path if moved."""
    if not parquet_path.is_file():
        return None
    try:
        pd.read_parquet(parquet_path)
    except Exception:
        bak = parquet_path.with_name(parquet_path.name + ".corrupt.bak")
        n = 0
        while bak.exists():
            n += 1
            bak = parquet_path.with_name(parquet_path.name + f".corrupt.bak{n}")
        parquet_path.rename(bak)
        print(f"[resume] corrupt parquet moved to {bak}", file=sys.stderr)
        return bak
    return None


def read_completed_scodes(parquet_path: Path) -> set[str]:
    """Scodes present in a merged predictions parquet."""
    if not parquet_path.is_file():
        return set()
    try:
        df = pd.read_parquet(parquet_path, columns=["scode"])
    except Exception:
        return set()
    if df.empty or "scode" not in df.columns:
        return set()
    return {s for s in (normalize_scode(x) for x in df["scode"]) if s}


def read_completed_scodes_from_shards(shard_dir: Path) -> set[str]:
    """Scodes that already have a finished per-stock shard file."""
    if not shard_dir.is_dir():
        return set()
    done: set[str] = set()
    for p in shard_dir.glob("*.parquet"):
        sc = normalize_scode(p.stem)
        if sc:
            done.add(sc)
    return done


def row_count_parquet(parquet_path: Path) -> int:
    if not parquet_path.is_file():
        return 0
    try:
        return int(pq.read_metadata(parquet_path).num_rows)
    except Exception:
        return 0


def _atomic_write_parquet(parquet_path: Path, df: pd.DataFrame) -> None:
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = parquet_path.with_suffix(".writing.parquet")
    if tmp.exists():
        tmp.unlink()
    df.to_parquet(tmp, index=False)
    tmp.replace(parquet_path)


def write_scode_shard(shard_dir: Path, scode: str, rows: list[dict[str, Any]]) -> Path:
    """Write one stock's predictions atomically (safe if process is killed)."""
    sc = normalize_scode(scode)
    if not sc or not rows:
        raise ValueError("write_scode_shard requires scode and non-empty rows")
    shard_dir.mkdir(parents=True, exist_ok=True)
    out = shard_dir / f"{sc}.parquet"
    df = pd.DataFrame(rows)
    if "sample_id" in df.columns:
        df = df.drop_duplicates(subset=["sample_id"], keep="last")
    _atomic_write_parquet(out, df)
    return out


def _read_parquet_columns_safely(path: Path, columns: list[str]) -> tuple[pd.DataFrame, list[str]]:
    """Read as many columns as possible; return frame + list of failed column names."""
    parts: dict[str, pd.Series] = {}
    failed: list[str] = []
    for col in columns:
        try:
            parts[col] = pd.read_parquet(path, columns=[col])[col]
        except Exception:
            failed.append(col)
    if not parts:
        return pd.DataFrame(), failed
    n = len(next(iter(parts.values())))
    for col, ser in parts.items():
        if len(ser) != n:
            raise RuntimeError(f"Column {col} length {len(ser)} != {n} in {path}")
    return pd.DataFrame(parts), failed


def salvage_sse_parquet_to_shards(
    src_parquet: Path,
    shard_dir: Path | None = None,
) -> dict[str, int | str]:
    """Recover per-scode shards from a partially corrupt SSE predictions file.

    Reads column-by-column so damaged columns (often qsubj) do not block salvage.
  pred_id is recomputed from prob_* when that column is unreadable.
    """
    from interactive_factor.config import ID2LABEL

    src_parquet = src_parquet.resolve()
    shard_dir = shard_dir or sse_shard_dir(src_parquet)
    shard_dir.mkdir(parents=True, exist_ok=True)

    want_cols = [
        "sample_id",
        "scode",
        "qtm",
        "pred_id",
        "pred_label",
        "prob_0",
        "prob_1",
        "prob_2",
        "prob_3",
    ]
    df, failed = _read_parquet_columns_safely(src_parquet, want_cols)
    if df.empty or "scode" not in df.columns or "qtm" not in df.columns:
        raise RuntimeError(f"Cannot salvage scode/qtm from {src_parquet}; failed={failed}")

    prob_cols = [c for c in ("prob_0", "prob_1", "prob_2", "prob_3") if c in df.columns]
    if len(prob_cols) < 4:
        raise RuntimeError(f"Need prob_0..prob_3 for panel; got {prob_cols}; failed={failed}")

    if "pred_id" not in df.columns:
        probs = df[prob_cols].to_numpy(dtype=float)
        df["pred_id"] = probs.argmax(axis=1).astype(int)
        failed.append("pred_id(read_failed,recomputed)")

    if "pred_label" not in df.columns:
        df["pred_label"] = df["pred_id"].map(lambda i: ID2LABEL.get(int(i), ""))

    if "sample_id" not in df.columns:
        df["sample_id"] = df.index.astype(str)

    df["exchange"] = "SSE"
    df["qsubj"] = ""
    df["source_relpath"] = df["scode"].map(lambda s: f"SH.{normalize_scode(s)}.csv")
    df["excel_row"] = 0

    df["scode"] = df["scode"].map(normalize_scode)
    df = df.dropna(subset=["scode"])
    n = len(df)
    written = 0
    for sc, g in df.groupby("scode"):
        write_scode_shard(shard_dir, str(sc), g.to_dict(orient="records"))
        written += 1

    return {
        "src": str(src_parquet),
        "shard_dir": str(shard_dir),
        "rows_salvaged": n,
        "shards_written": written,
        "columns_failed": failed,
    }


def merge_shards_to_parquet(shard_dir: Path, out_parquet: Path) -> int:
    """Combine per-scode shards into one predictions parquet."""
    paths = sorted(shard_dir.glob("*.parquet"))
    if not paths:
        return 0
    parts: list[pd.DataFrame] = []
    for p in paths:
        try:
            parts.append(pd.read_parquet(p))
        except Exception as exc:
            print(f"[resume] skip unreadable shard {p.name}: {exc}", file=sys.stderr)
    if not parts:
        return 0
    merged = pd.concat(parts, ignore_index=True)
    if "sample_id" in merged.columns:
        merged = merged.drop_duplicates(subset=["sample_id"], keep="last")
    _atomic_write_parquet(out_parquet, merged)
    return len(merged)


def append_predictions_parquet(parquet_path: Path, rows: list[dict[str, Any]]) -> int:
    """Append rows via read-concat + atomic rewrite (SZSE resume fallback)."""
    if not rows:
        return row_count_parquet(parquet_path)
    new_df = pd.DataFrame(rows)
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    if parquet_path.is_file():
        try:
            old_df = pd.read_parquet(parquet_path)
            new_df = pd.concat([old_df, new_df], ignore_index=True)
        except Exception:
            bak = quarantine_corrupt_parquet(parquet_path)
            if bak:
                print(
                    f"[resume] append: quarantined corrupt file; writing {len(rows)} rows only",
                    file=sys.stderr,
                )
    if "sample_id" in new_df.columns:
        new_df = new_df.drop_duplicates(subset=["sample_id"], keep="last")
    _atomic_write_parquet(parquet_path, new_df)
    return len(new_df)
