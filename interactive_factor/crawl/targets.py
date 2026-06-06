"""Target scode lists for HS300 guba / SSE crawls."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from interactive_factor.config import ARTIFACTS_DIR, GUBA_DATA_DIR, SSE_DATA_DIR
from interactive_factor.market.filter_panel import build_hs300_narrative_scope
from interactive_factor.scode import normalize_scode


def guba_csv_path(root: Path, scode: str) -> Path:
    return root / f"{normalize_scode(scode)}.csv"


def sse_csv_path(root: Path, scode: str) -> Path:
    sc = normalize_scode(scode)
    return root / f"SH.{sc}.csv"


def _guba_stems_on_disk(root: Path) -> set[str]:
    out: set[str] = set()
    for p in root.glob("*.csv"):
        stem = p.stem.split("(")[0].strip()
        sc = normalize_scode(stem)
        if sc:
            out.add(sc)
    return out


def load_hs300_scope_scodes(
    *,
    mda_path: Path | None = None,
    interactive_path: Path | None = None,
) -> list[str]:
    art = ARTIFACTS_DIR
    mda_path = mda_path or (art / "mda_period.parquet")
    interactive_path = interactive_path or (art / "interactive_period.parquet")
    mda = pd.read_parquet(mda_path)
    interactive = pd.read_parquet(interactive_path)
    scope = build_hs300_narrative_scope(mda, interactive)
    return sorted({normalize_scode(s) for s in scope["scode"].dropna() if normalize_scode(s)})


def load_hs300_missing_guba_scodes(
    *,
    guba_root: Path | None = None,
    mda_path: Path | None = None,
    interactive_path: Path | None = None,
) -> list[str]:
    root = (guba_root or GUBA_DATA_DIR).resolve()
    need = set(load_hs300_scope_scodes(mda_path=mda_path, interactive_path=interactive_path))
    have = _guba_stems_on_disk(root)
    return sorted(need - have)


def write_targets_txt(scodes: list[str], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(scodes) + ("\n" if scodes else ""), encoding="utf-8")
    return path


def read_codes_file(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    codes: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        part = line.split(",")[0].strip()
        sc = normalize_scode(part)
        if sc:
            codes.append(sc)
    return codes


def default_sse_codes() -> list[str]:
    return ["600000", "600004", "600009"]


def load_guba_backfill_hs300_scodes(
    diagnosis_path: Path | None = None,
) -> list[str]:
    """Scodes with CSV but zero posts in HS300 report windows (see diagnosis export)."""
    path = diagnosis_path or (ARTIFACTS_DIR / "guba_missing_hs300_diagnosis.csv")
    if not path.is_file():
        return []
    df = pd.read_csv(path)
    if "scode" not in df.columns:
        return []
    return sorted({normalize_scode(s) for s in df["scode"].dropna() if normalize_scode(s)})
