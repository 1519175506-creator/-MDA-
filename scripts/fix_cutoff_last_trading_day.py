#!/usr/bin/env python3
"""将 Excel「截止日」改为当月 A 股（上交所日历 XSHG）最后一个交易日，格式 YYYYMMDD 整数。"""
from __future__ import annotations

import argparse
import calendar
import shutil
import sys
from pathlib import Path

import exchange_calendars as ec
import pandas as pd

_COL = "截止日"


def _month_bounds(year: int, month: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    _, last_d = calendar.monthrange(year, month)
    start = pd.Timestamp(year=year, month=month, day=1)
    end = pd.Timestamp(year=year, month=month, day=last_d)
    return start, end


def last_trading_day_ymd(cal, year: int, month: int) -> int:
    start, end = _month_bounds(year, month)
    sessions = cal.sessions_in_range(start, end)
    if len(sessions) == 0:
        raise RuntimeError(f"No XSHG trading sessions in calendar month {year}-{month:02d}")
    d = sessions[-1]
    if isinstance(d, pd.Timestamp):
        return int(d.strftime("%Y%m%d"))
    return int(pd.Timestamp(d).strftime("%Y%m%d"))


_PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--input",
        type=Path,
        default=_PROJECT_ROOT / "data" / "深交所互动文本因子.xlsx",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=None,
        help="默认覆盖 --input（会先备份 .xlsx.bak）",
    )
    p.add_argument("--sheet", type=str, default=0, help="工作表名或下标，默认第一个")
    args = p.parse_args()

    inp = args.input.expanduser().resolve()
    if not inp.is_file():
        print(f"File not found: {inp}", file=sys.stderr)
        sys.exit(1)

    out = args.output.expanduser().resolve() if args.output else inp
    if out == inp:
        bak = inp.with_suffix(inp.suffix + ".bak")
        shutil.copy2(inp, bak)
        print(f"Backup: {bak}", file=sys.stderr)

    cal = ec.get_calendar("XSHG")
    cache: dict[tuple[int, int], int] = {}

    def to_ymd(v: object) -> int:
        ts = pd.to_datetime(v, errors="coerce")
        if pd.isna(ts):
            raise ValueError(f"Unparseable date: {v!r}")
        y, m = int(ts.year), int(ts.month)
        key = (y, m)
        if key not in cache:
            cache[key] = last_trading_day_ymd(cal, y, m)
        return cache[key]

    df = pd.read_excel(inp, sheet_name=args.sheet)
    if _COL not in df.columns:
        print(f"Missing column {_COL!r}. Columns: {list(df.columns)}", file=sys.stderr)
        sys.exit(1)

    raw: list[object] = []
    for x in df[_COL]:
        if pd.isna(x) or x is None or (isinstance(x, str) and not str(x).strip()):
            raw.append(pd.NA)
            continue
        try:
            raw.append(to_ymd(x))
        except ValueError as e:
            print(e, file=sys.stderr)
            sys.exit(1)
    df[_COL] = pd.array(raw, dtype=pd.Int64Dtype())

    df.to_excel(out, index=False)
    print(f"Wrote {out}  (column {_COL} = last XSHG session of that calendar month, YYYYMMDD)")


if __name__ == "__main__":
    main()
