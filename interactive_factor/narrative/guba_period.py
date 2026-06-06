"""Sample guba posts in MD&A windows and aggregate narrative scores."""

from __future__ import annotations

import random
from collections import defaultdict
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from interactive_factor.config import (
    ARTIFACTS_DIR,
    GUBA_DATA_DIR,
    GUBA_MAX_POSTS_PER_WINDOW,
    NARRATIVE_WINDOW_DAYS,
    RANDOM_SEED,
)
from interactive_factor.narrative.align import normalize_scode, window_bounds
from interactive_factor.narrative.classify import classify_texts_factor_c

_POS_WORDS = frozenset(
    "增长 盈利 改善 提升 突破 创新 领先 优势 稳健 向好 复苏 超预期 高增 分红 回购".split()
)
_NEG_WORDS = frozenset(
    "下滑 亏损 下降 风险 减持 质押 诉讼 处罚 退市 暴雷 逾期 减值 警示 调查 违规".split()
)


def _lexicon_tone(texts: list[str]) -> float:
    pos = neg = 0
    for text in texts:
        for w in _POS_WORDS:
            if w in text:
                pos += 1
        for w in _NEG_WORDS:
            if w in text:
                neg += 1
    return (pos - neg) / (pos + neg + 1)


def _guba_csv_path(root: Path, scode: str) -> Path:
    return root / f"{scode}.csv"


def _collect_guba_by_scode(
    work: pd.DataFrame,
    root: Path,
    *,
    window_days: int,
) -> dict[str, list[tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]]]:
    """Map scode -> list of (anatime, window_start, window_end)."""
    by_scode: dict[str, list[tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]]] = defaultdict(list)
    for rec in work.itertuples(index=False):
        scode = normalize_scode(getattr(rec, "scode"))
        anatime = pd.Timestamp(getattr(rec, "anatime"))
        if scode is None:
            continue
        start, end = window_bounds(anatime, window_days=window_days)
        by_scode[scode].append((anatime, start, end))
    return dict(by_scode)


def _stream_guba_into_windows(
    path: Path,
    windows: list[tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]],
) -> dict[pd.Timestamp, list[tuple[pd.Timestamp, str]]]:
    """One CSV pass; bucket posts into each report-period window for this scode."""
    buckets: dict[pd.Timestamp, list[tuple[pd.Timestamp, str]]] = {w[0]: [] for w in windows}
    if not path.is_file() or not windows:
        return buckets
    global_start = min(w[1] for w in windows)
    global_end = max(w[2] for w in windows)
    try:
        usecols = ["post_publish_time", "content", "post_title"]
        reader = pd.read_csv(path, chunksize=50_000, low_memory=False, usecols=lambda c: c in usecols)
    except ValueError:
        reader = pd.read_csv(path, chunksize=50_000, low_memory=False)
    try:
        for chunk in reader:
            if "post_publish_time" not in chunk.columns:
                return buckets
            chunk["post_publish_time"] = pd.to_datetime(chunk["post_publish_time"], errors="coerce")
            chunk = chunk.dropna(subset=["post_publish_time"])
            chunk = chunk.loc[
                (chunk["post_publish_time"] >= global_start) & (chunk["post_publish_time"] <= global_end)
            ]
            for _, row in chunk.iterrows():
                ts = row["post_publish_time"]
                text = str(row.get("content") or row.get("post_title") or "").strip()
                if len(text) < 2:
                    continue
                for anatime, start, end in windows:
                    if start <= ts <= end:
                        buckets[anatime].append((ts, text))
    except Exception:
        return buckets
    return buckets


def _sample_and_score(
    in_window: list[tuple[pd.Timestamp, str]],
    *,
    max_posts: int,
    rng: random.Random,
    use_lora: bool,
    model_path: Path | None,
    model_bundle,
) -> tuple[float, int, int]:
    total = len(in_window)
    if total == 0:
        return float("nan"), 0, 0
    if total <= max_posts:
        texts = [t for _, t in in_window]
    else:
        texts = [t for _, t in rng.sample(in_window, max_posts)]
    if use_lora and model_path is not None and texts:
        scores = classify_texts_factor_c(texts, model_path, _model_bundle=model_bundle)
        return float(scores.mean()), total, len(texts)
    if texts:
        return _lexicon_tone(texts), total, len(texts)
    return float("nan"), total, len(texts)


def _load_resume_keys(path: Path) -> set[tuple[str, pd.Timestamp]]:
    if not path.is_file():
        return set()
    prev = pd.read_parquet(path)
    if prev.empty:
        return set()
    prev["scode"] = prev["scode"].map(normalize_scode)
    prev["anatime"] = pd.to_datetime(prev["anatime"])
    return {(str(r.scode), pd.Timestamp(r.anatime)) for r in prev.itertuples(index=False)}


def _flush_rows(rows: list[dict], out_parquet: Path) -> None:
    if not rows:
        return
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    chunk = pd.DataFrame(rows)
    if out_parquet.is_file():
        old = pd.read_parquet(out_parquet)
        chunk = pd.concat([old, chunk], ignore_index=True)
        chunk = chunk.drop_duplicates(subset=["scode", "anatime"], keep="last")
    chunk.to_parquet(out_parquet, index=False)


def build_guba_period_panel(
    mda_period: pd.DataFrame,
    *,
    scope: pd.DataFrame | None = None,
    guba_root: Path | None = None,
    model_dir: Path | None = None,
    window_days: int = NARRATIVE_WINDOW_DAYS,
    max_posts: int = GUBA_MAX_POSTS_PER_WINDOW,
    seed: int = RANDOM_SEED,
    use_lora: bool = True,
    out_parquet: Path | None = None,
    resume: bool = True,
    flush_every: int = 5,
) -> pd.DataFrame:
    root = (guba_root or GUBA_DATA_DIR).resolve()
    rng = random.Random(seed)
    batch: list[dict] = []
    model_path = model_dir.resolve() if model_dir else None
    if out_parquet is None:
        out_parquet = ARTIFACTS_DIR / "guba_period.parquet"
    out_parquet = out_parquet.resolve()

    work = mda_period.copy()
    if scope is not None and not scope.empty:
        scope = scope.copy()
        scope["scode"] = scope["scode"].map(normalize_scode)
        scope["anatime"] = pd.to_datetime(scope["anatime"])
        work["scode"] = work["scode"].map(normalize_scode)
        work["anatime"] = pd.to_datetime(work["anatime"])
        work = work.merge(scope[["scode", "anatime"]].drop_duplicates(), on=["scode", "anatime"], how="inner")

    by_scode = _collect_guba_by_scode(work, root, window_days=window_days)
    done_keys = _load_resume_keys(out_parquet) if resume else set()

    model_bundle = None
    if use_lora and model_path is not None:
        from interactive_factor.infer import _load_model

        model_bundle = _load_model(model_path)

    stocks_done = 0
    for scode, windows in tqdm(by_scode.items(), total=len(by_scode), desc="guba stocks"):
        pending = [
            (anatime, start, end)
            for anatime, start, end in windows
            if (str(scode), pd.Timestamp(anatime)) not in done_keys
        ]
        if not pending:
            continue
        buckets = _stream_guba_into_windows(_guba_csv_path(root, scode), pending)
        for anatime, start, end in pending:
            in_window = buckets.get(anatime, [])
            guba_narrative, total, scored = _sample_and_score(
                in_window,
                max_posts=max_posts,
                rng=rng,
                use_lora=use_lora,
                model_path=model_path,
                model_bundle=model_bundle,
            )
            if total == 0:
                continue
            batch.append(
                {
                    "scode": scode,
                    "anatime": anatime,
                    "window_start": start,
                    "window_end": end,
                    "guba_post_count": int(total),
                    "guba_posts_scored": scored,
                    "guba_narrative": guba_narrative,
                }
            )
            done_keys.add((str(scode), pd.Timestamp(anatime)))

        stocks_done += 1
        if batch and stocks_done % max(1, int(flush_every)) == 0:
            _flush_rows(batch, out_parquet)
            batch.clear()

    if batch:
        _flush_rows(batch, out_parquet)

    if out_parquet.is_file():
        return pd.read_parquet(out_parquet)
    return pd.DataFrame()
