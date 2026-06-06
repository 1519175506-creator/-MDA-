"""Human validation workflow: CSV export from labels, subsample, score vs human."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from interactive_factor.config import LABELS

# 与 DeepSeek 提示词、labeling.py 一致：0–3 → 中文类名（人工可填数字或中文）
_HUMAN_CODE_TO_LABEL: dict[str, str] = {
    "0": "无效",
    "1": "基本面",
    "2": "投机",
    "3": "风险",
}


def _normalize_human_label(raw: str) -> str:
    """Accept 基本面/… 或 0–3（含 Excel 1.0、全角数字），统一为中文类名。"""
    s = str(raw).strip()
    if s in LABELS:
        return s
    trans = str.maketrans("０１２３", "0123")
    s2 = s.translate(trans)
    if s2 in _HUMAN_CODE_TO_LABEL:
        return _HUMAN_CODE_TO_LABEL[s2]
    try:
        v = float(s2)
        if v == int(v):
            k = str(int(v))
            if k in _HUMAN_CODE_TO_LABEL:
                return _HUMAN_CODE_TO_LABEL[k]
    except ValueError:
        pass
    return s


def labels_jsonl_to_csv(labels_jsonl: Path, out_csv: Path) -> Path:
    rows: list[dict[str, Any]] = []
    with labels_jsonl.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    if not rows:
        raise RuntimeError(f"No rows in {labels_jsonl}")
    df = pd.DataFrame(rows)
    out_csv = out_csv.expanduser().resolve()
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    return out_csv


def _read_labeled_table(path: Path) -> pd.DataFrame:
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    suf = path.suffix.lower()
    if suf == ".csv":
        df = pd.read_csv(path, encoding="utf-8-sig")
    elif suf in (".xlsx", ".xls"):
        engine = "openpyxl" if suf == ".xlsx" else None
        df = pd.read_excel(path, engine=engine)
    elif suf == ".jsonl":
        rows = []
        with path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        df = pd.DataFrame(rows)
    else:
        raise ValueError(f"Unsupported format: {path} (use .csv, .xlsx, .xls, or .jsonl)")
    df.columns = [str(c).strip() for c in df.columns]
    return df


def export_validation_sample(
    from_path: Path,
    out_csv: Path,
    *,
    n: int,
    seed: int,
    pred_col: str = "label",
) -> Path:
    """Random n rows for manual audit; adds empty human_label / notes columns."""
    df = _read_labeled_table(from_path)
    if pred_col not in df.columns:
        raise ValueError(f"Missing column {pred_col!r}; have {list(df.columns)}")
    if len(df) < n:
        raise ValueError(f"Need at least {n} rows, got {len(df)}")
    sample = df.sample(n=n, random_state=seed).copy()
    if "human_label" not in sample.columns:
        sample["human_label"] = ""
    if "notes" not in sample.columns:
        sample["notes"] = ""
    out_csv = out_csv.expanduser().resolve()
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(out_csv, index=False, encoding="utf-8-sig")
    return out_csv


def score_human_validation(
    path: Path,
    *,
    pred_col: str = "label",
    human_col: str = "human_label",
    pass_threshold: float = 0.8,
) -> dict[str, Any]:
    """Compare pred_col to human_col. human may be Chinese LABELS or digits 0-3. Empty skipped."""
    df = _read_labeled_table(path)
    for c in (pred_col, human_col):
        if c not in df.columns:
            raise ValueError(f"Missing column {c!r}; have {list(df.columns)}")
    sub = df.copy()
    sub[pred_col] = sub[pred_col].astype(str).str.strip()
    sub["_human_norm"] = sub[human_col].map(lambda x: _normalize_human_label(str(x).strip()) if str(x).strip() != "" else "")
    sub = sub[sub["_human_norm"] != ""]
    if sub.empty:
        raise RuntimeError(f"No non-empty rows in {human_col!r}; fill human labels first.")
    bad_human = ~sub["_human_norm"].isin(LABELS)
    if bad_human.any():
        bad = sub.loc[bad_human, human_col].unique().tolist()
        raise ValueError(
            f"human_label 须为中文四类之一，或数字 0–3（0=无效,1=基本面,2=投机,3=风险）。无法识别: {bad}"
        )
    ok = sub[pred_col] == sub["_human_norm"]
    n = len(sub)
    acc = float(ok.sum() / n) if n else 0.0
    passed = acc >= pass_threshold
    wrong = sub.loc[~ok, [pred_col, human_col]].copy()
    wrong.rename(columns={pred_col: "pred_label", human_col: "human_raw"}, inplace=True)
    wrong["human_normalized"] = sub.loc[~ok, "_human_norm"].values
    if "sample_id" in sub.columns:
        wrong.insert(0, "sample_id", sub.loc[~ok, "sample_id"].values)
    if "qsubj" in sub.columns:
        wrong["qsubj"] = sub.loc[~ok, "qsubj"].values
    result = {
        "n_scored": n,
        "n_skipped_empty_human": int(len(df) - n),
        "accuracy": acc,
        "pass_threshold": pass_threshold,
        "passed": passed,
        "verdict": "通过，可进入阶段四（微调/全量推理）" if passed else "未通过：请分析错例、改提示词后重新 label",
    }
    return {"summary": result, "wrong_rows_preview": wrong.head(50).to_dict(orient="records")}
