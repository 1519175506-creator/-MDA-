"""Six-digit A-share stock code normalization."""

from __future__ import annotations

from typing import Any

import pandas as pd


def normalize_scode(value: Any) -> str | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    s = str(value).strip()
    if not s:
        return None
    if s.upper().startswith("SH."):
        s = s[3:]
    if "." in s:
        s = s.split(".")[0]
    digits = "".join(ch for ch in s if ch.isdigit())
    if not digits:
        return None
    if len(digits) > 6:
        digits = digits[-6:]
    return digits.zfill(6)
