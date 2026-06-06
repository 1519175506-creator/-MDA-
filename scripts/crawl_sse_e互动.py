#!/usr/bin/env python3
"""Crawl SSE e互动 Q&A into RawData/上交所互动数据/SH.{scode}.csv (akshare)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from tqdm import tqdm

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from interactive_factor.config import SSE_DATA_DIR
from interactive_factor.crawl.sse_fetch import (
    SSE_CSV_COLUMNS,
    _warm_akshare_uid_map,
    fetch_sse_qa_akshare,
    merge_sse_csv,
    write_sse_csv,
)
from interactive_factor.crawl.targets import default_sse_codes, read_codes_file, sse_csv_path
from interactive_factor.scode import normalize_scode


def _resolve_codes(args: argparse.Namespace) -> list[str]:
    if args.codes_file:
        return read_codes_file(Path(args.codes_file))
    if args.codes:
        return [normalize_scode(c) for c in args.codes.split(",") if normalize_scode(c)]
    return default_sse_codes()


def _coerce_sse_schema(df: pd.DataFrame, scode: str) -> pd.DataFrame:
    """Force output schema to match existing SH.{scode}.csv format."""
    out = df.copy()
    for c in SSE_CSV_COLUMNS:
        if c not in out.columns:
            out[c] = ""
    out = out[SSE_CSV_COLUMNS]
    out["symbol"] = str(scode)
    for c in SSE_CSV_COLUMNS:
        out[c] = out[c].fillna("").astype(str)
    return out


def cmd_crawl(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir or SSE_DATA_DIR).resolve()
    warmup_error = ""
    if not getattr(args, "no_warm_cache", False):
        try:
            _warm_akshare_uid_map()
        except Exception as exc:
            warmup_error = f"{type(exc).__name__}: {exc}"
    codes = _resolve_codes(args)
    summary: list[dict[str, int | str]] = []
    failures: list[dict[str, str]] = []

    for scode in tqdm(codes, desc="sse e互动"):
        path = sse_csv_path(out_dir, scode)
        existing = pd.DataFrame(columns=SSE_CSV_COLUMNS)
        if path.is_file() and args.mode == "merge":
            try:
                existing = pd.read_csv(path, low_memory=False)
            except Exception:
                existing = pd.DataFrame(columns=SSE_CSV_COLUMNS)

        try:
            online = fetch_sse_qa_akshare(scode)
        except Exception as exc:
            failures.append({"scode": scode, "error": f"{type(exc).__name__}: {exc}"})
            continue
        if args.mode == "full":
            merged = online
        else:
            merged = merge_sse_csv(existing, online, scode=scode)
        merged = _coerce_sse_schema(merged, scode)
        write_sse_csv(path, merged)
        summary.append(
            {
                "scode": scode,
                "path": str(path),
                "before": int(len(existing)),
                "online": int(len(online)),
                "after": int(len(merged)),
            }
        )

    out = {"stocks": summary, "failures": failures, "n_failures": len(failures)}
    if warmup_error:
        out["warmup_error"] = warmup_error
    if failures and args.failures_out:
        fail_path = Path(args.failures_out)
        fail_path.parent.mkdir(parents=True, exist_ok=True)
        fail_path.write_text(json.dumps(failures, ensure_ascii=False, indent=2), encoding="utf-8")
        out["failures_out"] = str(fail_path)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Crawl SSE e互动 into SH.{scode}.csv (akshare stock_sns_sseinfo).",
        epilog=(
            "Then run LoRA infer for missing shards:\n"
            "  ifactor infer --source sse --exchange-scope hs300_sh --resume \\\n"
            "    --model-dir artifacts/model_lora --out artifacts/sse_predictions_hs300.parquet\n"
            "  ifactor merge-predictions\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--out-dir", type=str, default="")
    ap.add_argument("--codes", type=str, default="600000,600004,600009")
    ap.add_argument("--codes-file", type=str, default="")
    ap.add_argument(
        "--mode",
        choices=("merge", "full"),
        default="merge",
        help="merge=dedupe with existing CSV; full=replace",
    )
    ap.add_argument(
        "--no-warm-cache",
        action="store_true",
        help="Skip pre-loading akshare uid map (slower first stock)",
    )
    ap.add_argument(
        "--failures-out",
        type=str,
        default="artifacts/sse_crawl_failures.json",
        help="Write per-stock failures as JSON for retry/inspection",
    )
    ap.set_defaults(func=cmd_crawl)
    args = ap.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
