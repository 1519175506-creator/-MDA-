#!/usr/bin/env python3
"""Audit readiness to extend HS300 narrative/Tail sample through 2025 report periods."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from interactive_factor.config import GUBA_DATA_DIR, MDA_DATA_DIR, THESIS_MARKET_DIR
from interactive_factor.narrative.align import normalize_scode, window_bounds
from interactive_factor.narrative.mda_io import _mda_xlsx_path, load_mda_year


ANATIMES_2025 = (
    pd.Timestamp("2025-06-30"),
    pd.Timestamp("2025-12-31"),
)

# Forward 63 trading days after typical July/Jan formation (approx calendar upper bound for market pull).
MARKET_NEEDED_BY = {
    "2025-06-30": 20251031,
    "2025-12-31": 20260430,
}


def _market_max_date() -> int | None:
    p = THESIS_MARKET_DIR / "daily_hfq_hs300.parquet"
    if not p.is_file():
        return None
    df = pd.read_parquet(p, columns=["trade_date"])
    return int(df["trade_date"].max())


def _guba_fast_audit_batch(scodes: list[str], anatimes: tuple[pd.Timestamp, ...], *, window_days: int = 90) -> list[dict]:
    """One CSV pass per stock; evaluate all anatime windows."""
    windows = []
    for anatime in anatimes:
        start, end = window_bounds(anatime, window_days=window_days)
        windows.append(
            {
                "anatime": str(anatime.date()),
                "window_start": str(start.date()),
                "window_end": str(end.date()),
                "start": start,
                "end": end,
                "n_files": 0,
                "n_max_ge_end": 0,
                "n_max_ge_start": 0,
                "max_dates": [],
            }
        )
    root = GUBA_DATA_DIR
    for scode in scodes:
        path = root / f"{scode}.csv"
        if not path.is_file():
            continue
        file_max: pd.Timestamp | None = None
        try:
            reader = pd.read_csv(
                path,
                chunksize=200_000,
                low_memory=False,
                usecols=lambda c: c in ("post_publish_time", "post_time"),
            )
            for chunk in reader:
                tcol = next((c for c in ("post_publish_time", "post_time") if c in chunk.columns), None)
                if tcol is None:
                    break
                ts = pd.to_datetime(chunk[tcol], errors="coerce")
                m = ts.max()
                if pd.notna(m) and (file_max is None or m > file_max):
                    file_max = m
        except Exception:
            continue
        if file_max is None:
            continue
        for w in windows:
            w["n_files"] += 1
            w["max_dates"].append(file_max)
            if file_max >= w["end"]:
                w["n_max_ge_end"] += 1
            if file_max >= w["start"]:
                w["n_max_ge_start"] += 1
    out: list[dict] = []
    for w in windows:
        n = w["n_files"]
        md = w["max_dates"]
        out.append(
            {
                "anatime": w["anatime"],
                "window_start": w["window_start"],
                "window_end": w["window_end"],
                "mode": "fast_max_date",
                "scodes_checked": len(scodes),
                "csv_files_found": n,
                "csv_max_date_ge_window_end": w["n_max_ge_end"],
                "csv_max_date_ge_window_start": w["n_max_ge_start"],
                "share_max_ge_window_end": round(w["n_max_ge_end"] / n, 4) if n else None,
                "median_file_max_date": str(pd.Series(md).median()) if md else None,
                "p10_file_max_date": str(pd.Series(md).quantile(0.10)) if md else None,
            }
        )
    return out


def _existing_guba_panel_stats(art: Path) -> dict:
    out: dict = {"panels": []}
    for name in (
        "guba_period_hs300_2015_2024.parquet",
        "guba_period_hs300.parquet",
    ):
        p = art / "artifacts" / name
        if not p.is_file():
            continue
        g = pd.read_parquet(p)
        if g.empty or "anatime" not in g.columns:
            continue
        g["anatime"] = pd.to_datetime(g["anatime"])
        out["panels"].append(
            {
                "file": name,
                "rows": int(len(g)),
                "anatime_max": str(g["anatime"].max()),
                "anatime_min": str(g["anatime"].min()),
                "years": g["anatime"].dt.year.value_counts().sort_index().to_dict(),
            }
        )
    return out


def _guba_file_max_date(path: Path) -> pd.Timestamp | None:
    file_max: pd.Timestamp | None = None
    try:
        reader = pd.read_csv(
            path,
            chunksize=200_000,
            low_memory=False,
            usecols=lambda c: c in ("post_publish_time", "post_time"),
        )
    except Exception:
        return None
    for chunk in reader:
        tcol = next((c for c in ("post_publish_time", "post_time") if c in chunk.columns), None)
        if tcol is None:
            return file_max
        ts = pd.to_datetime(chunk[tcol], errors="coerce")
        m = ts.max()
        if pd.notna(m) and (file_max is None or m > file_max):
            file_max = m
    return file_max


def _guba_fast_audit(scodes: list[str], anatime: pd.Timestamp, *, window_days: int = 90) -> dict:
    """Fast pass: max post date per CSV vs window bounds (no in-window post counts)."""
    start, end = window_bounds(anatime, window_days=window_days)
    root = GUBA_DATA_DIR
    n_files = n_max_covers_end = n_max_covers_start = 0
    max_dates: list[pd.Timestamp] = []
    for scode in scodes:
        path = root / f"{scode}.csv"
        if not path.is_file():
            continue
        n_files += 1
        file_max = _guba_file_max_date(path)
        if file_max is None:
            continue
        max_dates.append(file_max)
        if file_max >= end:
            n_max_covers_end += 1
        if file_max >= start:
            n_max_covers_start += 1
    return {
        "anatime": str(anatime.date()),
        "window_start": str(start.date()),
        "window_end": str(end.date()),
        "mode": "fast_max_date",
        "scodes_checked": len(scodes),
        "csv_files_found": n_files,
        "csv_max_date_ge_window_end": n_max_covers_end,
        "csv_max_date_ge_window_start": n_max_covers_start,
        "share_max_ge_window_end": round(n_max_covers_end / n_files, 4) if n_files else None,
        "median_file_max_date": str(pd.Series(max_dates).median()) if max_dates else None,
        "p10_file_max_date": str(pd.Series(max_dates).quantile(0.10)) if max_dates else None,
    }


def _guba_window_stats(scodes: list[str], anatime: pd.Timestamp, *, window_days: int = 90) -> dict:
    start, end = window_bounds(anatime, window_days=window_days)
    root = GUBA_DATA_DIR
    n_files = n_with_posts = n_any_in_window = 0
    post_counts: list[int] = []
    max_dates: list[pd.Timestamp] = []
    for scode in scodes:
        path = root / f"{scode}.csv"
        if not path.is_file():
            continue
        n_files += 1
        in_window = 0
        file_max: pd.Timestamp | None = None
        try:
            reader = pd.read_csv(
                path,
                chunksize=100_000,
                low_memory=False,
                usecols=lambda c: c in ("post_publish_time", "post_time", "content", "post_title"),
            )
        except Exception:
            continue
        for chunk in reader:
            tcol = next((c for c in ("post_publish_time", "post_time") if c in chunk.columns), None)
            if tcol is None:
                break
            ts = pd.to_datetime(chunk[tcol], errors="coerce")
            fm = ts.max()
            if pd.notna(fm) and (file_max is None or fm > file_max):
                file_max = fm
            mask = (ts >= start) & (ts <= end)
            in_window += int(mask.sum())
        if file_max is not None:
            max_dates.append(file_max)
        if in_window > 0:
            n_with_posts += 1
            post_counts.append(in_window)
        if file_max is not None and file_max >= start:
            n_any_in_window += 1
    return {
        "anatime": str(anatime.date()),
        "window_start": str(start.date()),
        "window_end": str(end.date()),
        "scodes_checked": len(scodes),
        "csv_files_found": n_files,
        "with_posts_in_window": n_with_posts,
        "csv_max_date_covers_window_start": n_any_in_window,
        "median_posts_in_window": float(pd.Series(post_counts).median()) if post_counts else None,
        "p25_posts_in_window": float(pd.Series(post_counts).quantile(0.25)) if post_counts else None,
        "median_file_max_date": str(pd.Series(max_dates).median()) if max_dates else None,
    }


def _szse_2025_stats(*, full: bool = False) -> dict:
    from interactive_factor.config import SZSE_THESIS_DATA_DIR

    ydir = SZSE_THESIS_DATA_DIR / "2025"
    if not ydir.is_dir():
        return {"exists": False, "path": str(ydir)}
    xlsx = list(ydir.glob("*.xlsx"))
    if not xlsx:
        return {"exists": True, "xlsx": 0, "path": str(ydir)}
    fp = xlsx[0]
    out: dict = {"exists": True, "path": str(fp), "size_mb": round(fp.stat().st_size / 1e6, 2)}
    if not full:
        return out
    try:
        df = pd.read_excel(fp, skiprows=1, usecols=lambda c: "时间" in str(c))
    except Exception:
        df = pd.read_excel(fp, skiprows=1)
    tcol = next((c for c in df.columns if "时间" in str(c)), None)
    out["rows"] = int(len(df))
    if tcol:
        ts = pd.to_datetime(df[tcol], errors="coerce")
        out["time_min"] = str(ts.min())
        out["time_max"] = str(ts.max())
        out["rows_2025"] = int((ts.dt.year == 2025).sum())
    return out


def _hs300_proxy_scodes(scope_path: Path, *, year: int = 2024) -> list[str]:
    scope = pd.read_parquet(scope_path)
    scope["scode"] = scope["scode"].map(normalize_scode)
    scope["anatime"] = pd.to_datetime(scope["anatime"])
    sub = scope.loc[scope["anatime"].dt.year == year, "scode"].dropna().astype(str)
    return sorted(sub.unique().tolist())


def main() -> None:
    ap = argparse.ArgumentParser(description="Audit 2025 sample extension readiness")
    ap.add_argument(
        "--scope",
        default="artifacts/mda_hs300_scope_2015_2024.parquet",
        help="HS300 MD&A scope parquet (proxy scodes from 2024)",
    )
    ap.add_argument(
        "--out",
        default="artifacts/diagnostics/sample_extend_2025_audit.json",
    )
    ap.add_argument("--guba-sample", type=int, default=0, help="HS300 proxy scodes to scan in raw CSV (0=skip raw scan)")
    ap.add_argument(
        "--guba-deep",
        action="store_true",
        help="Count posts inside each window (slow); default is fast max-date audit",
    )
    ap.add_argument("--full-szse", action="store_true", help="Read full SZSE 2025 xlsx for date range (slow)")
    args = ap.parse_args()

    art = Path(__file__).resolve().parents[1]
    scope_path = (art / args.scope).resolve() if not Path(args.scope).is_absolute() else Path(args.scope)
    out_path = (art / args.out).resolve() if not Path(args.out).is_absolute() else Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    mda_root = MDA_DATA_DIR
    mda_2025_xlsx = _mda_xlsx_path(mda_root, 2025)
    mda_2025_rows = 0
    if mda_2025_xlsx is not None:
        part = load_mda_year(mda_root, 2025)
        mda_2025_rows = int(len(part))

    market_max = _market_max_date()
    market_gap: dict[str, dict] = {}
    for anatime_str, need_by in MARKET_NEEDED_BY.items():
        ok = market_max is not None and market_max >= need_by
        market_gap[anatime_str] = {
            "needed_trade_date_lte": need_by,
            "current_max": market_max,
            "ok": ok,
        }

    scodes = _hs300_proxy_scodes(scope_path) if scope_path.is_file() else []
    if args.guba_sample > 0 and len(scodes) > args.guba_sample:
        import random

        rng = random.Random(42)
        scodes = sorted(rng.sample(scodes, args.guba_sample))

    if args.guba_sample > 0:
        if args.guba_deep:
            guba_by_anatime = [_guba_window_stats(scodes, t) for t in ANATIMES_2025]
        else:
            guba_by_anatime = _guba_fast_audit_batch(scodes, ANATIMES_2025)
    else:
        guba_by_anatime = []

    report: dict = {
        "mda": {
            "root": str(mda_root),
            "year_2025_xlsx": str(mda_2025_xlsx) if mda_2025_xlsx else None,
            "year_2025_rows": mda_2025_rows,
            "ready": mda_2025_rows > 0,
        },
        "market": {
            "path": str(THESIS_MARKET_DIR / "daily_hfq_hs300.parquet"),
            "max_trade_date": market_max,
            "by_anatime": market_gap,
        },
        "guba": {
            "root": str(GUBA_DATA_DIR),
            "existing_panels": _existing_guba_panel_stats(art),
            "raw_csv_scan": {
                "enabled": args.guba_sample > 0,
                "proxy_universe": f"{scope_path.name} scodes from 2024 (n={len(scodes)})",
                "by_anatime": guba_by_anatime,
            },
        },
        "interactive_szse_2025": _szse_2025_stats(full=args.full_szse),
        "next_steps": [],
    }

    if not report["mda"]["ready"]:
        report["next_steps"].append(
            "Download CSMAR 2025 MD&A → RawData/2002_2024_管理层讨论与分析/2025/ (or symlink new folder) "
            "then: python3 -c \"from pathlib import Path; from interactive_factor.narrative.mda_io import build_mda_period_panel; build_mda_period_panel(year_end=2025)\""
        )
    if not all(v["ok"] for v in market_gap.values()):
        report["next_steps"].append(
            "Run: python scripts/extend_market_to_2025.py --end-date 20260630 (or later)"
        )
    if args.guba_sample == 0:
        report["next_steps"].append(
            "Optional raw guba check: python3 scripts/audit_sample_extend_2025.py --guba-sample 30"
        )
    elif args.guba_deep and any(g.get("with_posts_in_window", 1) == 0 for g in guba_by_anatime):
        report["next_steps"].append("Guba: verify/update per-stock CSVs under GUBA_DATA_DIR")
    elif args.guba_sample > 0 and any((g.get("share_max_ge_window_end") or 0) < 0.5 for g in guba_by_anatime):
        report["next_steps"].append(
            "Guba: many CSV max dates before 2025 window end — refresh 2025 guba downloads"
        )
    else:
        report["next_steps"].append(
            "Guba raw CSV sample OK; after MDA 2025: python3 -m interactive_factor.cli guba-build --scope hs300"
        )
    report["next_steps"].append(
        "Full rebuild: bash scripts/run_extend_2025_sample.sh (after MDA 2025 on disk)"
    )

    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
