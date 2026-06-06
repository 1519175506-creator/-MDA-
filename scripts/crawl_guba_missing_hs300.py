#!/usr/bin/env python3
"""Crawl missing HS300 guba CSVs into RawData (East Money gbapi ArticleList)."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
from tqdm import tqdm

# Allow `python scripts/crawl_guba_missing_hs300.py` from repo root
_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from interactive_factor.config import ARTIFACTS_DIR, GUBA_DATA_DIR
from interactive_factor.crawl.guba_fetch import (
    GUBA_CSV_COLUMNS,
    crawl_guba_stock,
    merge_guba_csv,
    posts_to_dataframe,
)
from interactive_factor.crawl.http import make_session, sleep_jitter
from interactive_factor.crawl.state import load_state, save_state, stock_state
from interactive_factor.crawl.targets import (
    guba_csv_path,
    load_guba_backfill_hs300_scodes,
    load_hs300_missing_guba_scodes,
    read_codes_file,
    write_targets_txt,
)


def _parse_date(s: str) -> datetime:
    return datetime.strptime(s, "%Y-%m-%d")


def cmd_list_missing(args: argparse.Namespace) -> int:
    missing = load_hs300_missing_guba_scodes(
        guba_root=Path(args.guba_dir) if args.guba_dir else None,
    )
    out = Path(args.targets_out) if args.targets_out else ARTIFACTS_DIR / "crawl_targets_guba_hs300.txt"
    write_targets_txt(missing, out)
    print(
        json.dumps(
            {"missing_count": len(missing), "wrote": str(out), "sample": missing[:10]},
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def _resolve_scodes(args: argparse.Namespace) -> list[str]:
    if getattr(args, "backfill_hs300", False):
        scodes = load_guba_backfill_hs300_scodes(
            Path(args.diagnosis) if getattr(args, "diagnosis", "") else None
        )
        if args.max_stocks > 0:
            scodes = scodes[: args.max_stocks]
        return scodes
    if args.codes_file:
        return read_codes_file(Path(args.codes_file))
    if args.codes:
        from interactive_factor.scode import normalize_scode

        return [normalize_scode(c) for c in args.codes.split(",") if normalize_scode(c)]
    missing = load_hs300_missing_guba_scodes(
        guba_root=Path(args.guba_dir) if args.guba_dir else None,
    )
    if args.max_stocks > 0:
        missing = missing[: args.max_stocks]
    return missing


def cmd_crawl(args: argparse.Namespace) -> int:
    root = Path(args.guba_dir or GUBA_DATA_DIR).resolve()
    state_path = Path(args.state) if args.state else ARTIFACTS_DIR / "crawl_guba_state.json"
    state = load_state(state_path)
    scodes = _resolve_scodes(args)
    if not scodes:
        print(json.dumps({"message": "no scodes to crawl"}, ensure_ascii=False))
        return 0

    start = _parse_date(args.start_date)
    end = _parse_date(args.end_date) if args.end_date else datetime.now()
    session = make_session()

    errors: list[dict[str, str]] = []
    flush_state_every = max(1, int(getattr(args, "flush_state_every", 1)))

    for scode in tqdm(scodes, desc="guba crawl"):
        st = stock_state(state, scode)
        if args.resume and st.get("done") and not getattr(args, "force", False):
            continue
        out_path = guba_csv_path(root, scode)
        existing = pd.DataFrame(columns=GUBA_CSV_COLUMNS)
        if out_path.is_file():
            try:
                existing = pd.read_csv(out_path, low_memory=False)
            except Exception:
                existing = pd.DataFrame(columns=GUBA_CSV_COLUMNS)

        pages_since_flush = 0

        def on_page(page: int, n_items: int, n_posts: int, oldest=None, total=0) -> None:
            nonlocal pages_since_flush
            st["last_page"] = page
            st["rows"] = n_posts
            if oldest is not None:
                st["oldest_on_page"] = str(oldest)
            pages_since_flush += 1
            if pages_since_flush >= flush_state_every:
                st["done"] = False
                save_state(state_path, state)
                pages_since_flush = 0

        try:
            posts = crawl_guba_stock(
                session,
                scode,
                start_date=start,
                end_date=end,
                page_size=int(args.page_size),
                max_pages=int(args.max_pages),
                fetch_detail=bool(args.fetch_detail),
                on_page=on_page,
            )
            new_df = posts_to_dataframe(posts)
            merged = merge_guba_csv(existing, new_df)
            root.mkdir(parents=True, exist_ok=True)
            merged.to_csv(out_path, index=False, encoding="utf-8")
            st["done"] = True
            st["written_rows"] = int(len(merged))
            st["new_rows"] = int(len(new_df))
            st.pop("error", None)
        except Exception as exc:
            st["done"] = False
            st["error"] = str(exc)[:500]
            errors.append({"scode": scode, "error": str(exc)[:500]})
        save_state(state_path, state)
        sleep_jitter(0.5, 1.2)

    if errors:
        print(
            json.dumps(
                {"crawl_errors": len(errors), "sample": errors[:5]},
                ensure_ascii=False,
                indent=2,
            ),
            file=sys.stderr,
        )

    print(
        json.dumps(
            {
                "crawled": len(scodes),
                "guba_dir": str(root),
                "state": str(state_path),
                "errors": len(errors),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 1 if errors else 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Crawl missing HS300 guba CSVs (East Money gbapi).",
        epilog=(
            "After crawl:\n"
            "  ifactor guba-build --scope hs300 --resume\n"
            "  ifactor narrative-merge-guba\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = ap.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list-missing", help="Write HS300 scodes missing guba CSV")
    p_list.add_argument("--guba-dir", type=str, default="")
    p_list.add_argument(
        "--targets-out",
        type=str,
        default=str(ARTIFACTS_DIR / "crawl_targets_guba_hs300.txt"),
    )
    p_list.set_defaults(func=cmd_list_missing)

    p_crawl = sub.add_parser("crawl", help="Download guba posts for target scodes")
    p_crawl.add_argument("--guba-dir", type=str, default="")
    p_crawl.add_argument("--codes-file", type=str, default="")
    p_crawl.add_argument("--codes", type=str, default="", help="Comma-separated scodes")
    p_crawl.add_argument("--max-stocks", type=int, default=0)
    p_crawl.add_argument(
        "--start-date",
        type=str,
        default="2010-01-01",
        help="Keep paging until page oldest post is before this date (default 2010-01-01)",
    )
    p_crawl.add_argument("--end-date", type=str, default="")
    p_crawl.add_argument("--page-size", type=int, default=80)
    p_crawl.add_argument(
        "--max-pages",
        type=int,
        default=0,
        help="Safety cap per stock (0 = none). Backfill uses 0 by default.",
    )
    p_crawl.add_argument("--fetch-detail", action="store_true", help="Fetch each post HTML for body")
    p_crawl.add_argument(
        "--resume",
        action="store_true",
        help="Skip scodes marked done in state (use after interrupt; do not combine with --force)",
    )
    p_crawl.add_argument(
        "--force",
        action="store_true",
        help="Re-crawl even if state marks done (use for historical backfill)",
    )
    p_crawl.add_argument(
        "--backfill-hs300",
        action="store_true",
        help="Target 81 scodes from artifacts/guba_missing_hs300_diagnosis.csv",
    )
    p_crawl.add_argument(
        "--diagnosis",
        type=str,
        default="",
        help="Override diagnosis CSV for --backfill-hs300",
    )
    p_crawl.add_argument(
        "--state",
        type=str,
        default="",
        help="Default artifacts/crawl_guba_state.json; backfill may use crawl_guba_backfill_state.json",
    )
    p_crawl.add_argument(
        "--flush-state-every",
        type=int,
        default=10,
        help="Save state JSON every N pages (crash mid-stock loses in-RAM pages only)",
    )
    p_crawl.set_defaults(func=cmd_crawl)

    args = ap.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
