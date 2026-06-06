"""AkShare fallback when TUSHARE_TOKEN is unavailable (dev / bootstrap only)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pandas as pd
from tqdm import tqdm

from interactive_factor.config import (
    HS300_WEIGHT_DIR,
    MARKET_END_DATE,
    MARKET_START_DATE,
    THESIS_MARKET_DIR,
)
from interactive_factor.market.hs300_io import scode_to_ts_code


def _ensure_dirs() -> tuple[Path, Path]:
    market = THESIS_MARKET_DIR
    weight = HS300_WEIGHT_DIR
    market.mkdir(parents=True, exist_ok=True)
    weight.mkdir(parents=True, exist_ok=True)
    return market, weight


def download_market_p0_akshare(*, force: bool = False) -> dict[str, Any]:
    import akshare as ak

    market_dir, weight_dir = _ensure_dirs()
    paths: dict[str, str] = {}

    cal_out = market_dir / "trade_cal_sse.csv"
    if force or not cal_out.is_file():
        cal = ak.tool_trade_date_hist_sina()
        cal = cal.rename(columns={"trade_date": "cal_date"})
        cal["cal_date"] = pd.to_datetime(cal["cal_date"]).dt.strftime("%Y%m%d")
        cal = cal.loc[(cal["cal_date"] >= MARKET_START_DATE) & (cal["cal_date"] <= MARKET_END_DATE)]
        out_cal = pd.DataFrame({"exchange": "SSE", "cal_date": cal["cal_date"], "is_open": 1})
        out_cal.to_csv(cal_out, index=False, encoding="utf-8-sig")
    paths["trade_cal"] = str(cal_out)

    idx_out = market_dir / "index_daily_000300.csv"
    if force or not idx_out.is_file():
        idx = ak.stock_zh_index_daily(symbol="sh000300")
        idx = idx.reset_index().rename(columns={"date": "trade_date"})
        idx["trade_date"] = pd.to_datetime(idx["trade_date"]).dt.strftime("%Y%m%d")
        idx = idx.loc[(idx["trade_date"] >= MARKET_START_DATE) & (idx["trade_date"] <= MARKET_END_DATE)]
        idx.to_csv(idx_out, index=False, encoding="utf-8-sig")
    paths["index_daily"] = str(idx_out)

    w_out = weight_dir / "hs300_index_weight_201906_202512.csv"
    if force or not w_out.is_file():
        from interactive_factor.market.matrix_weight import build_index_weight_from_matrix

        build_index_weight_from_matrix(out_path=w_out)
        try:
            cons = ak.index_stock_cons_weight_csindex(symbol="000300")
            if cons is not None and not cons.empty:
                snap_date = int(pd.to_datetime(cons["日期"].iloc[0]).strftime("%Y%m%d"))
                extra_rows = []
                for _, r in cons.iterrows():
                    raw = str(r["成分券代码"]).split(".")[0].zfill(6)
                    extra_rows.append(
                        {
                            "index_code": "000300.SH",
                            "con_code": scode_to_ts_code(raw),
                            "trade_date": snap_date,
                            "weight": float(r["权重"]),
                        }
                    )
                base = pd.read_csv(w_out)
                pd.concat([base, pd.DataFrame(extra_rows)], ignore_index=True).drop_duplicates(
                    subset=["con_code", "trade_date"], keep="last"
                ).to_csv(w_out, index=False, encoding="utf-8-sig")
        except Exception:
            pass
    paths["index_weight"] = str(w_out)

    weight_df = pd.read_csv(w_out)
    codes = sorted(weight_df["con_code"].dropna().astype(str).unique())

    basic_out = market_dir / "stock_basic.csv"
    if force or not basic_out.is_file():
        info = ak.stock_info_a_code_name()
        info = info.rename(columns={"code": "symbol", "name": "name"})
        info["ts_code"] = info["symbol"].astype(str).str.zfill(6).apply(
            lambda s: f"{s}.SH" if s.startswith(("6", "9")) else f"{s}.SZ"
        )
        info.to_csv(basic_out, index=False, encoding="utf-8-sig")
    paths["stock_basic"] = str(basic_out)

    daily_out = market_dir / "daily_hfq_hs300.parquet"
    if force or not daily_out.is_file():
        parts: list[pd.DataFrame] = []
        start = f"{MARKET_START_DATE[:4]}-{MARKET_START_DATE[4:6]}-{MARKET_START_DATE[6:8]}"
        end = f"{MARKET_END_DATE[:4]}-{MARKET_END_DATE[4:6]}-{MARKET_END_DATE[6:8]}"
        for tc in tqdm(codes, desc="akshare daily hfq"):
            sym = tc.split(".")[0]
            try:
                hist = ak.stock_zh_a_hist(
                    symbol=sym,
                    period="daily",
                    start_date=start,
                    end_date=end,
                    adjust="hfq",
                )
            except Exception as exc:
                tqdm.write(f"skip {tc}: {exc}")
                time.sleep(0.5)
                continue
            if hist is None or hist.empty:
                continue
            hist = hist.rename(columns={"日期": "trade_date", "收盘": "close_hfq", "涨跌幅": "pct_chg"})
            hist["trade_date"] = pd.to_datetime(hist["trade_date"]).dt.strftime("%Y%m%d")
            hist["ts_code"] = tc
            hist["ret"] = pd.to_numeric(hist["pct_chg"], errors="coerce") / 100.0
            parts.append(hist[["ts_code", "trade_date", "close_hfq", "ret"]])
            time.sleep(0.2)
        if not parts:
            raise RuntimeError("akshare daily download returned no rows.")
        pd.concat(parts, ignore_index=True).to_parquet(daily_out, index=False)
    paths["daily_hfq"] = str(daily_out)

    manifest = {"paths": paths, "n_ts_codes": len(codes), "source": "akshare_fallback"}
    (market_dir / "download_p0_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest
