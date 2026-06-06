"""JSON crawl state for resume."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_state(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_state(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)
    tmp.replace(path)


def stock_state(state: dict[str, Any], scode: str) -> dict[str, Any]:
    stocks = state.setdefault("stocks", {})
    return stocks.setdefault(
        scode,
        {"done": False, "last_page": 0, "post_ids": []},
    )
