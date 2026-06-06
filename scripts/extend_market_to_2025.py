"""Incrementally extend HS300 market parquet/CSV through MARKET_END_DATE (default 2025)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from interactive_factor.config import (
    HS300_INDEX_CODE,
    HS300_WEIGHT_DIR,
    MARKET_END_DATE,
    MARKET_START_DATE,
    THESIS_MARKET_DIR,
)
from interactive_factor.market.tushare_download import (
    _sleep,
    _universe_from_weight,
    get_pro,
)


def _weight_path() -> Path:
    candidates = sorted(HS300_WEIGHT_DIR.glob("hs300_index_weight_*.csv"))
    if not candidates:
        raise FileNotFoundError(f"No hs300_index_weight_*.csv under {HS300_WEIGHT_DIR}")
    return candidates[-1]


def _merge_parquet(path: Path, new_df: pd.DataFrame, keys: list[str]) -> None:
    if path.is_file():
        old = pd.read_parquet(path)
        merged = pd.concat([old, new_df], ignore_index=True)
        merged = merged.drop_duplicates(subset=keys, keep="last")
    else:
        merged = new_df
    merged.to_parquet(path, index=False)


def extend_trade_cal(pro, market_dir: Path, end_date: str) -> dict:
    out = market_dir / "trade_cal_sse.csv"
    df = pro.trade_cal(exchange="SSE", start_date=MARKET_START_DATE, end_date=end_date)
    df.to_csv(out, index=False, encoding="utf-8-sig")
    _sleep()
    open_days = df.loc[df["is_open"] == 1, "cal_date"].astype(int)
    return {"path": str(out), "max_open": int(open_days.max()) if len(open_days) else None}


def _normalize_trade_date(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").astype("Int64")


def extend_index_daily(pro, market_dir: Path, end_date: str) -> dict:
    out = market_dir / "index_daily_000300.csv"
    if out.is_file():
        old = pd.read_csv(out)
        old["trade_date"] = _normalize_trade_date(old["trade_date"])
        start = str(int(old["trade_date"].max()) + 1)
        if start > end_date:
            return {"path": str(out), "appended": 0, "max": int(old["trade_date"].max())}
        df = pro.index_daily(ts_code=HS300_INDEX_CODE, start_date=start, end_date=end_date)
        if df is None or df.empty:
            return {"path": str(out), "appended": 0, "max": int(old["trade_date"].max())}
        df["trade_date"] = _normalize_trade_date(df["trade_date"])
        merged = pd.concat([old, df], ignore_index=True).drop_duplicates("trade_date", keep="last")
        merged = merged.sort_values("trade_date")
        merged.to_csv(out, index=False, encoding="utf-8-sig")
        _sleep()
        return {"path": str(out), "appended": len(df), "max": int(merged["trade_date"].max())}
    df = pro.index_daily(ts_code=HS300_INDEX_CODE, start_date=MARKET_START_DATE, end_date=end_date)
    df["trade_date"] = _normalize_trade_date(df["trade_date"])
    df = df.sort_values("trade_date")
    df.to_csv(out, index=False, encoding="utf-8-sig")
    _sleep()
    return {"path": str(out), "appended": len(df), "max": int(df["trade_date"].max())}


def extend_daily_hfq(pro, market_dir: Path, ts_codes: list[str], end_date: str) -> dict:
    out = market_dir / "daily_hfq_hs300.parquet"
    max_old = None
    if out.is_file():
        old_dates = pd.read_parquet(out, columns=["trade_date"])["trade_date"].astype(int)
        max_old = int(old_dates.max())
        start = str(max_old + 1)
    else:
        start = MARKET_START_DATE
    if start > end_date:
        return {"path": str(out), "appended_rows": 0, "max": max_old}

    parts: list[pd.DataFrame] = []
    for code in tqdm(ts_codes, desc="daily_hfq_extend"):
        try:
            daily = pro.daily(ts_code=code, start_date=start, end_date=end_date)
            adj = pro.adj_factor(ts_code=code, start_date=start, end_date=end_date)
        except Exception as exc:
            tqdm.write(f"skip {code}: {exc}")
            _sleep(1.0)
            continue
        if daily is None or daily.empty:
            _sleep()
            continue
        daily = daily.sort_values("trade_date")
        if adj is not None and not adj.empty:
            adj = adj.sort_values("trade_date")
            daily = daily.merge(adj[["trade_date", "adj_factor"]], on="trade_date", how="left")
            daily["adj_factor"] = daily["adj_factor"].ffill().bfill()
            daily["close_hfq"] = daily["close"] * daily["adj_factor"]
        else:
            daily["close_hfq"] = daily["close"]
        daily["ret"] = daily["close_hfq"].pct_change()
        parts.append(daily)
        _sleep()

    if not parts:
        return {"path": str(out), "appended_rows": 0, "max": max_old}

    new_df = pd.concat(parts, ignore_index=True)
    _merge_parquet(out, new_df, ["ts_code", "trade_date"])
    max_new = int(pd.read_parquet(out, columns=["trade_date"])["trade_date"].max())
    return {"path": str(out), "appended_rows": len(new_df), "max": max_new}


def extend_daily_basic(
    pro,
    market_dir: Path,
    open_days: list[str],
    end_date: str,
    *,
    sample_every: int = 5,
) -> dict:
    """Extend daily_basic (Size/BM controls) with same every-N-day sampling as initial P1 download."""
    out = market_dir / "daily_basic_hs300.parquet"
    max_old = None
    if out.is_file():
        old_dates = pd.read_parquet(out, columns=["trade_date"])["trade_date"].astype(int)
        max_old = int(old_dates.max())
        start = str(max_old + 1)
        candidate = [d for d in open_days if d >= start and d <= end_date]
        trade_dates = candidate[::sample_every]
    else:
        candidate = [d for d in open_days if MARKET_START_DATE <= d <= end_date]
        trade_dates = candidate[::sample_every]

    if not trade_dates:
        return {"path": str(out), "appended_rows": 0, "max": max_old, "n_dates": 0}

    parts: list[pd.DataFrame] = []
    for d in tqdm(trade_dates, desc="daily_basic_extend"):
        try:
            df = pro.daily_basic(
                trade_date=d,
                fields="ts_code,trade_date,close,turnover_rate,pe_ttm,pb,total_mv,circ_mv",
            )
        except Exception as exc:
            tqdm.write(f"skip {d}: {exc}")
            _sleep(1.0)
            continue
        if df is not None and not df.empty:
            parts.append(df)
        _sleep()

    if not parts:
        return {"path": str(out), "appended_rows": 0, "max": max_old, "n_dates": len(trade_dates)}

    new_df = pd.concat(parts, ignore_index=True)
    _merge_parquet(out, new_df, ["ts_code", "trade_date"])
    max_new = int(pd.read_parquet(out, columns=["trade_date"])["trade_date"].max())
    return {
        "path": str(out),
        "appended_rows": len(new_df),
        "n_dates": len(trade_dates),
        "max": max_new,
    }


def extend_suspend_d(pro, market_dir: Path, ts_codes: list[str], end_date: str) -> dict:
    out = market_dir / "suspend_d_hs300.parquet"
    start = MARKET_START_DATE
    if out.is_file():
        old_dates = pd.read_parquet(out, columns=["trade_date"])["trade_date"].astype(int)
        start = str(int(old_dates.max()) + 1)
    if start > end_date:
        return {"path": str(out), "appended_rows": 0}

    parts: list[pd.DataFrame] = []
    for code in tqdm(ts_codes, desc="suspend_extend"):
        try:
            df = pro.suspend_d(ts_code=code, start_date=start, end_date=end_date)
        except Exception as exc:
            tqdm.write(f"skip {code}: {exc}")
            _sleep(1.0)
            continue
        if df is not None and not df.empty:
            parts.append(df)
        _sleep()

    if not parts:
        return {"path": str(out), "appended_rows": 0}
    new_df = pd.concat(parts, ignore_index=True)
    _merge_parquet(out, new_df, ["ts_code", "trade_date", "suspend_type"])
    return {"path": str(out), "appended_rows": len(new_df)}


def extend_stk_limit(pro, market_dir: Path, open_days: list[str], end_date: str) -> dict:
    out = market_dir / "stk_limit_hs300.parquet"
    if out.is_file():
        old_dates = pd.read_parquet(out, columns=["trade_date"])["trade_date"].astype(int)
        trade_dates = [d for d in open_days if str(d) >= str(int(old_dates.max()) + 1) and d <= end_date]
    else:
        trade_dates = [d for d in open_days if MARKET_START_DATE <= d <= end_date]

    if not trade_dates:
        return {"path": str(out), "appended_rows": 0}

    parts: list[pd.DataFrame] = []
    for d in tqdm(trade_dates, desc="stk_limit_extend"):
        try:
            df = pro.stk_limit(trade_date=d)
        except Exception as exc:
            tqdm.write(f"skip {d}: {exc}")
            _sleep(1.0)
            continue
        if df is not None and not df.empty:
            parts.append(df)
        _sleep()

    if not parts:
        return {"path": str(out), "appended_rows": 0}
    new_df = pd.concat(parts, ignore_index=True)
    _merge_parquet(out, new_df, ["ts_code", "trade_date"])
    return {"path": str(out), "appended_rows": len(new_df)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--end-date", default=MARKET_END_DATE, help="YYYYMMDD, default from env/config")
    parser.add_argument(
        "--skip-daily-basic",
        action="store_true",
        help="Skip daily_basic extend (Size/BM controls)",
    )
    parser.add_argument(
        "--only-daily-basic",
        action="store_true",
        help="Only extend daily_basic (use when hfq already running)",
    )
    args = parser.parse_args()
    end_date = str(args.end_date)

    market_dir = THESIS_MARKET_DIR
    market_dir.mkdir(parents=True, exist_ok=True)
    pro = get_pro()
    codes = _universe_from_weight(_weight_path())

    report: dict = {"end_date": end_date, "n_codes": len(codes)}
    report["trade_cal"] = extend_trade_cal(pro, market_dir, end_date)
    cal = pd.read_csv(market_dir / "trade_cal_sse.csv")
    open_days = cal.loc[cal["is_open"] == 1, "cal_date"].astype(str).tolist()

    if args.only_daily_basic:
        report["daily_basic"] = extend_daily_basic(pro, market_dir, open_days, end_date)
    else:
        report["index_daily"] = extend_index_daily(pro, market_dir, end_date)
        report["daily_hfq"] = extend_daily_hfq(pro, market_dir, codes, end_date)
        report["suspend_d"] = extend_suspend_d(pro, market_dir, codes, end_date)
        report["stk_limit"] = extend_stk_limit(pro, market_dir, open_days, end_date)
        if not args.skip_daily_basic:
            report["daily_basic"] = extend_daily_basic(pro, market_dir, open_days, end_date)

    manifest = market_dir / "extend_market_manifest.json"
    manifest.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
