"""TuShare Pro client and P0/P1 market data download."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import pandas as pd
from tqdm import tqdm

from interactive_factor.config import (
    HS300_INDEX_CODE,
    HS300_WEIGHT_DIR,
    MARKET_END_DATE,
    MARKET_START_DATE,
    THESIS_MARKET_DIR,
    TUSHARE_TOKEN,
)


def _sleep(seconds: float = 0.35) -> None:
    time.sleep(seconds)


def get_pro():
    if not TUSHARE_TOKEN:
        raise RuntimeError(
            "TUSHARE_TOKEN is not set. Add it to interactive_factor/.env "
            "(register at https://tushare.pro/register)."
        )
    import tushare as ts

    ts.set_token(TUSHARE_TOKEN)
    return ts.pro_api()


def _ensure_dirs() -> tuple[Path, Path]:
    market = THESIS_MARKET_DIR
    weight = HS300_WEIGHT_DIR
    market.mkdir(parents=True, exist_ok=True)
    weight.mkdir(parents=True, exist_ok=True)
    return market, weight


def _month_end_trade_dates(pro, start: str, end: str) -> list[str]:
    cal = pro.trade_cal(exchange="SSE", start_date=start, end_date=end, is_open="1")
    cal = cal.sort_values("cal_date")
    cal["cal_date"] = cal["cal_date"].astype(str)
    cal["ym"] = cal["cal_date"].str.slice(0, 6)
    month_ends = cal.groupby("ym", as_index=False)["cal_date"].max()
    return month_ends["cal_date"].tolist()


def download_trade_cal(pro, market_dir: Path) -> Path:
    out = market_dir / "trade_cal_sse.csv"
    if out.is_file():
        return out
    df = pro.trade_cal(exchange="SSE", start_date=MARKET_START_DATE, end_date=MARKET_END_DATE)
    df.to_csv(out, index=False, encoding="utf-8-sig")
    _sleep()
    return out


def download_index_daily(pro, market_dir: Path) -> Path:
    out = market_dir / "index_daily_000300.csv"
    if out.is_file():
        return out
    df = pro.index_daily(ts_code=HS300_INDEX_CODE, start_date=MARKET_START_DATE, end_date=MARKET_END_DATE)
    df = df.sort_values("trade_date")
    df.to_csv(out, index=False, encoding="utf-8-sig")
    _sleep()
    return out


def download_index_weight(
    pro,
    weight_dir: Path,
    *,
    force: bool = False,
    start_date: str = "20100101",
) -> Path:
    start_date = str(start_date)
    end_date = MARKET_END_DATE
    out = weight_dir / f"hs300_index_weight_{start_date[:6]}_{end_date[:6]}.csv"
    if out.is_file() and not force:
        return out
    dates = _month_end_trade_dates(pro, start_date, end_date)
    parts: list[pd.DataFrame] = []
    for d in tqdm(dates, desc="index_weight"):
        try:
            df = pro.index_weight(index_code=HS300_INDEX_CODE, trade_date=d)
        except Exception as exc:
            tqdm.write(f"skip {d}: {exc}")
            _sleep(1.0)
            continue
        if df is not None and not df.empty:
            parts.append(df)
        _sleep()
    if not parts:
        raise RuntimeError("index_weight returned no rows; check TUSHARE_TOKEN permissions.")
    all_df = pd.concat(parts, ignore_index=True).drop_duplicates(
        subset=["index_code", "con_code", "trade_date"], keep="last"
    )
    all_df.to_csv(out, index=False, encoding="utf-8-sig")
    rebalance = (
        all_df.groupby("trade_date", as_index=False)
        .agg(n=("con_code", "nunique"), total_weight=("weight", "sum"))
        .sort_values("trade_date")
    )
    rebalance.to_csv(weight_dir / "hs300_rebalance_dates.csv", index=False, encoding="utf-8-sig")
    return out


def download_stock_basic(pro, market_dir: Path) -> Path:
    out = market_dir / "stock_basic.csv"
    if out.is_file():
        return out
    df = pro.stock_basic(
        exchange="",
        list_status="L,D,P",
        fields="ts_code,symbol,name,area,industry,list_date,delist_date,market",
    )
    df.to_csv(out, index=False, encoding="utf-8-sig")
    _sleep()
    return out


def _universe_from_weight(weight_path: Path) -> list[str]:
    df = pd.read_csv(weight_path)
    return sorted(df["con_code"].dropna().astype(str).unique().tolist())


def download_daily_hfq(pro, market_dir: Path, ts_codes: list[str], *, force: bool = False) -> Path:
    out = market_dir / "daily_hfq_hs300.parquet"
    if out.is_file() and not force:
        return out
    parts: list[pd.DataFrame] = []
    for code in tqdm(ts_codes, desc="daily+adj"):
        try:
            daily = pro.daily(ts_code=code, start_date=MARKET_START_DATE, end_date=MARKET_END_DATE)
            adj = pro.adj_factor(ts_code=code, start_date=MARKET_START_DATE, end_date=MARKET_END_DATE)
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
        raise RuntimeError("daily download returned no rows.")
    all_df = pd.concat(parts, ignore_index=True)
    all_df.to_parquet(out, index=False)
    return out


def download_daily_basic(pro, market_dir: Path, trade_dates: list[str] | None = None) -> Path:
    out = market_dir / "daily_basic_hs300.parquet"
    if out.is_file():
        return out
    if trade_dates is None:
        cal = pd.read_csv(market_dir / "trade_cal_sse.csv")
        open_days = cal.loc[cal["is_open"] == 1, "cal_date"].astype(str).tolist()
        trade_dates = [d for d in open_days if MARKET_START_DATE <= d <= MARKET_END_DATE]
        trade_dates = trade_dates[::5]
    parts: list[pd.DataFrame] = []
    for d in tqdm(trade_dates, desc="daily_basic"):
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
        raise RuntimeError("daily_basic returned no rows.")
    pd.concat(parts, ignore_index=True).to_parquet(out, index=False)
    return out


def download_suspend_d(pro, market_dir: Path, ts_codes: list[str]) -> Path:
    out = market_dir / "suspend_d_hs300.parquet"
    if out.is_file():
        return out
    parts: list[pd.DataFrame] = []
    for code in tqdm(ts_codes, desc="suspend_d"):
        try:
            df = pro.suspend_d(ts_code=code, start_date=MARKET_START_DATE, end_date=MARKET_END_DATE)
        except Exception as exc:
            tqdm.write(f"skip {code}: {exc}")
            _sleep(1.0)
            continue
        if df is not None and not df.empty:
            parts.append(df)
        _sleep()
    if parts:
        pd.concat(parts, ignore_index=True).to_parquet(out, index=False)
    else:
        pd.DataFrame(columns=["ts_code", "suspend_date", "resume_date", "suspend_type"]).to_parquet(out)
    return out


def download_stk_limit(pro, market_dir: Path, trade_dates: list[str] | None = None) -> Path:
    out = market_dir / "stk_limit_hs300.parquet"
    if out.is_file():
        return out
    if trade_dates is None:
        cal = pd.read_csv(market_dir / "trade_cal_sse.csv")
        open_days = cal.loc[cal["is_open"] == 1, "cal_date"].astype(str).tolist()
        trade_dates = [d for d in open_days if MARKET_START_DATE <= d <= MARKET_END_DATE]
        trade_dates = trade_dates[::5]
    parts: list[pd.DataFrame] = []
    for d in tqdm(trade_dates, desc="stk_limit"):
        try:
            df = pro.stk_limit(trade_date=d)
        except Exception as exc:
            tqdm.write(f"skip {d}: {exc}")
            _sleep(1.0)
            continue
        if df is not None and not df.empty:
            parts.append(df)
        _sleep()
    if parts:
        pd.concat(parts, ignore_index=True).to_parquet(out, index=False)
    else:
        pd.DataFrame(columns=["ts_code", "trade_date", "up_limit", "down_limit"]).to_parquet(out)
    return out


def download_fina_indicator(pro, market_dir: Path, ts_codes: list[str], *, force: bool = False) -> Path:
    out = market_dir / "fina_indicator_hs300.parquet"
    if out.is_file() and not force:
        return out
    parts: list[pd.DataFrame] = []
    for code in tqdm(ts_codes, desc="fina_indicator"):
        try:
            df = pro.fina_indicator(ts_code=code, start_date=MARKET_START_DATE, end_date=MARKET_END_DATE)
        except Exception as exc:
            tqdm.write(f"skip {code}: {exc}")
            _sleep(1.0)
            continue
        if df is not None and not df.empty:
            parts.append(df)
        _sleep()
    if not parts:
        raise RuntimeError("fina_indicator returned no rows.")
    pd.concat(parts, ignore_index=True).to_parquet(out, index=False)
    return out


def download_balancesheet(pro, market_dir: Path, ts_codes: list[str], *, force: bool = False) -> Path:
    out = market_dir / "balancesheet_hs300.parquet"
    if out.is_file() and not force:
        return out
    parts: list[pd.DataFrame] = []
    fields = "ts_code,ann_date,end_date,total_assets,total_liab,update_flag"
    for code in tqdm(ts_codes, desc="balancesheet"):
        try:
            df = pro.balancesheet(
                ts_code=code,
                start_date=MARKET_START_DATE,
                end_date=MARKET_END_DATE,
                fields=fields,
            )
        except Exception as exc:
            tqdm.write(f"skip {code}: {exc}")
            _sleep(1.0)
            continue
        if df is not None and not df.empty:
            parts.append(df)
        _sleep()
    if not parts:
        raise RuntimeError("balancesheet returned no rows.")
    pd.concat(parts, ignore_index=True).to_parquet(out, index=False)
    return out


def download_mda_fundamentals(*, force: bool = False) -> dict[str, Any]:
    """Download report-period control variables for MD&A abnormal-tone regression."""
    if not TUSHARE_TOKEN:
        raise RuntimeError("TUSHARE_TOKEN is required for mda fundamentals download")
    market_dir, weight_dir = _ensure_dirs()
    pro = get_pro()
    weight_path = next(
        (
            p
            for p in (
                weight_dir / f"hs300_index_weight_{MARKET_START_DATE[:6]}_{MARKET_END_DATE[:6]}.csv",
                weight_dir / "hs300_index_weight_201001_202512.csv",
                weight_dir / "hs300_index_weight_201906_202512.csv",
            )
            if p.is_file()
        ),
        None,
    )
    if weight_path is None:
        weight_path = download_index_weight(pro, weight_dir, force=force, start_date="20100101")
    codes = _universe_from_weight(weight_path)
    stock_basic = download_stock_basic(pro, market_dir)
    fina = download_fina_indicator(pro, market_dir, codes, force=force)
    bs = download_balancesheet(pro, market_dir, codes, force=force)
    manifest = {
        "paths": {"stock_basic": str(stock_basic), "fina_indicator": str(fina), "balancesheet": str(bs)},
        "n_ts_codes": len(codes),
    }
    (market_dir / "download_mda_fundamentals_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return manifest


def download_market_p0(*, force: bool = False) -> dict[str, Any]:
    """P0: trade_cal, index_daily, index_weight, daily_hfq for HS300 universe."""
    if not TUSHARE_TOKEN:
        from interactive_factor.market.akshare_fallback import download_market_p0_akshare

        return download_market_p0_akshare(force=force)
    market_dir, weight_dir = _ensure_dirs()
    pro = get_pro()
    paths: dict[str, str] = {}
    paths["trade_cal"] = str(download_trade_cal(pro, market_dir))
    paths["index_daily"] = str(download_index_daily(pro, market_dir))
    paths["index_weight"] = str(download_index_weight(pro, weight_dir, force=force))
    codes = _universe_from_weight(Path(paths["index_weight"]))
    paths["stock_basic"] = str(download_stock_basic(pro, market_dir))
    paths["daily_hfq"] = str(download_daily_hfq(pro, market_dir, codes, force=force))
    manifest = {"paths": paths, "n_ts_codes": len(codes)}
    (market_dir / "download_p0_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest


def download_market_p1(*, force: bool = False) -> dict[str, Any]:
    """P1: daily_basic, suspend_d, stk_limit (requires P0 index_weight)."""
    if not TUSHARE_TOKEN:
        market_dir, _ = _ensure_dirs()
        manifest = {"paths": {}, "note": "P1 skipped without TUSHARE_TOKEN; regression uses gap-only or cached daily_basic"}
        (market_dir / "download_p1_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return manifest
    market_dir, weight_dir = _ensure_dirs()
    pro = get_pro()
    weight_path = weight_dir / "hs300_index_weight_201906_202512.csv"
    if not weight_path.is_file():
        download_index_weight(pro, weight_dir, force=force)
    codes = _universe_from_weight(weight_path)
    if not (market_dir / "trade_cal_sse.csv").is_file():
        download_trade_cal(pro, market_dir)
    paths: dict[str, str] = {}
    paths["daily_basic"] = str(download_daily_basic(pro, market_dir))
    paths["suspend_d"] = str(download_suspend_d(pro, market_dir, codes))
    paths["stk_limit"] = str(download_stk_limit(pro, market_dir))
    manifest = {"paths": paths, "n_ts_codes": len(codes)}
    (market_dir / "download_p1_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest
