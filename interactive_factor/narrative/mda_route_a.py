"""Route A features for MD&A: abnormal tone, readability, and year-over-year similarity."""

from __future__ import annotations

import json
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from interactive_factor.config import ARTIFACTS_DIR, MDA_SIM_BLEND_ALPHA, MDA_SIM_EMBED_MODEL, MDA_SIM_PRIMARY
from interactive_factor.market.fundamentals import attach_event_fundamentals, load_mda_fundamentals
from interactive_factor.narrative.align import normalize_scode


_SENT_SPLIT_RE = re.compile(r"[。！？!?；;\n\r]+")
_TOKEN_RE = re.compile(r"[A-Za-z0-9]+|[\u4e00-\u9fff]+")
_DIGIT_RE = re.compile(r"\d+")
_SPACE_RE = re.compile(r"\s+")
_TEMPLATE_LINE_RE = re.compile(
    r"(董事会|本公司及董事会|公司董事会|重大风险提示|本报告期内|本报告期公司|前瞻性陈述|敬请投资者|特别提示|声明)",
    re.IGNORECASE,
)


def _infer_report_type(anatime: pd.Series) -> pd.Series:
    t = pd.to_datetime(anatime, errors="coerce")
    return t.dt.strftime("%m-%d").fillna("UNK")


def _strip_template_lines(text: str) -> str:
    lines = [ln.strip() for ln in (text or "").splitlines()]
    kept = [ln for ln in lines if ln and not _TEMPLATE_LINE_RE.search(ln)]
    return "\n".join(kept)


def _normalize_similarity_text(text: str) -> str:
    txt = (text or "").lower()
    txt = _strip_template_lines(txt)
    txt = _DIGIT_RE.sub(" NUM ", txt)
    txt = txt.replace("人民币", " cny ").replace("亿元", " yi ").replace("万元", " wan ")
    txt = _SPACE_RE.sub(" ", txt)
    return txt.strip()


def _safe_read_text(path: str | Path | None, *, max_chars: int = 50_000) -> str:
    if not path:
        return ""
    fp = Path(path)
    if not fp.is_file():
        return ""
    text = fp.read_text(encoding="utf-8", errors="ignore")
    return text[:max_chars]


def _fog_index_from_text(text: str, *, default_sent: float = np.nan, default_word: float = np.nan) -> float:
    txt = (text or "").strip()
    if not txt:
        if pd.notna(default_sent) and pd.notna(default_word) and float(default_sent) > 0:
            avg = float(default_word) / float(default_sent)
            return float(0.4 * avg)
        return float("nan")
    sents = [s.strip() for s in _SENT_SPLIT_RE.split(txt) if s.strip()]
    if not sents:
        return float("nan")
    tokens: list[str] = []
    for s in sents:
        tokens.extend(_TOKEN_RE.findall(s))
    if not tokens:
        return float("nan")
    n_sent = len(sents)
    n_tok = len(tokens)
    n_complex = sum(1 for t in tokens if len(t) >= 3)
    avg_len = n_tok / max(n_sent, 1)
    complex_rate = n_complex / max(n_tok, 1)
    return float(0.4 * (avg_len + 100.0 * complex_rate))


def _winsorize_series(s: pd.Series, q: float = 0.01) -> pd.Series:
    if s.dropna().empty:
        return s
    lo = s.quantile(q)
    hi = s.quantile(1 - q)
    return s.clip(lower=lo, upper=hi)


def _abnormal_tone(df: pd.DataFrame) -> pd.Series:
    use = df.copy()
    if "year" not in use.columns:
        use["year"] = pd.to_datetime(use["anatime"]).dt.year
    if "industry" not in use.columns:
        use["industry"] = "UNK"
    for c in ("mda_tone", "roa", "ln_assets", "leverage"):
        if c not in use.columns:
            use[c] = np.nan
    use["mda_tone_w"] = _winsorize_series(pd.to_numeric(use["mda_tone"], errors="coerce"))
    use["roa"] = _winsorize_series(pd.to_numeric(use["roa"], errors="coerce"))
    use["ln_assets"] = _winsorize_series(pd.to_numeric(use["ln_assets"], errors="coerce"))
    use["leverage"] = _winsorize_series(pd.to_numeric(use["leverage"], errors="coerce"))

    reg = use[["mda_tone_w", "roa", "ln_assets", "leverage", "industry", "year"]].copy()
    reg["industry"] = reg["industry"].fillna("UNK").astype(str)
    reg["year"] = reg["year"].fillna(-1).astype(int).astype(str)
    x = pd.concat(
        [
            reg[["roa", "ln_assets", "leverage"]].fillna(reg[["roa", "ln_assets", "leverage"]].median()),
            pd.get_dummies(reg["industry"], prefix="ind", drop_first=True),
            pd.get_dummies(reg["year"], prefix="yr", drop_first=True),
        ],
        axis=1,
    )
    if x.empty:
        return use["mda_tone_w"] - use["mda_tone_w"].median()
    x = x.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    x.insert(0, "const", 1.0)
    y = reg["mda_tone_w"].astype(float)
    valid = y.notna() & np.isfinite(y)
    valid = valid & np.isfinite(x).all(axis=1)
    if int(valid.sum()) < 30:
        return use["mda_tone_w"] - use.groupby("year")["mda_tone_w"].transform("median")
    x_valid = x.loc[valid].astype(float)
    y_valid = y.loc[valid].astype(float)
    try:
        beta, *_ = np.linalg.lstsq(x_valid.to_numpy(), y_valid.to_numpy(), rcond=None)
    except np.linalg.LinAlgError:
        beta = np.linalg.pinv(x_valid.to_numpy()).dot(y_valid.to_numpy())
    fitted = pd.Series(np.dot(x.astype(float).to_numpy(), beta), index=use.index, dtype=float)
    return use["mda_tone_w"] - fitted


def _abnormal_novelty(df: pd.DataFrame, novelty_col: str = "mda_novelty_yoy") -> pd.Series:
    if novelty_col not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype=float)
    use = df.copy()
    use["report_year"] = pd.to_numeric(use.get("report_year"), errors="coerce")
    use["industry"] = use.get("industry", "UNK")
    use["ln_len"] = np.log1p(pd.to_numeric(use.get("mda_length_chars"), errors="coerce"))
    use["novelty"] = pd.to_numeric(use[novelty_col], errors="coerce")
    reg = use[["novelty", "ln_len", "industry", "report_year"]].copy()
    reg["industry"] = reg["industry"].fillna("UNK").astype(str)
    reg["report_year"] = reg["report_year"].fillna(-1).astype(int).astype(str)
    x = pd.concat(
        [
            reg[["ln_len"]].fillna(reg[["ln_len"]].median()),
            pd.get_dummies(reg["industry"], prefix="ind", drop_first=True),
            pd.get_dummies(reg["report_year"], prefix="yr", drop_first=True),
        ],
        axis=1,
    )
    if x.empty:
        return reg["novelty"] - reg["novelty"].median()
    x = x.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    x.insert(0, "const", 1.0)
    y = reg["novelty"].astype(float)
    valid = y.notna() & np.isfinite(y) & np.isfinite(x).all(axis=1)
    if int(valid.sum()) < 30:
        return y - y.groupby(reg["report_year"]).transform("median")
    x_valid = x.loc[valid].astype(float)
    y_valid = y.loc[valid].astype(float)
    try:
        beta, *_ = np.linalg.lstsq(x_valid.to_numpy(), y_valid.to_numpy(), rcond=None)
    except np.linalg.LinAlgError:
        beta = np.linalg.pinv(x_valid.to_numpy()).dot(y_valid.to_numpy())
    fitted = pd.Series(np.dot(x.astype(float).to_numpy(), beta), index=use.index, dtype=float)
    return y - fitted


_EMBED_MODEL: SentenceTransformer | None = None
_EMBED_LOAD_FAILED = False


def _get_embed_model() -> SentenceTransformer | None:
    global _EMBED_MODEL, _EMBED_LOAD_FAILED
    if _EMBED_MODEL is not None:
        return _EMBED_MODEL
    if _EMBED_LOAD_FAILED:
        return None
    try:
        _EMBED_MODEL = SentenceTransformer(MDA_SIM_EMBED_MODEL)
        return _EMBED_MODEL
    except Exception as exc:  # noqa: BLE001
        _EMBED_LOAD_FAILED = True
        warnings.warn(f"failed to load embedding model {MDA_SIM_EMBED_MODEL}: {exc}", RuntimeWarning, stacklevel=2)
        return None


def _compute_yoy_similarity(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(
        {
            "mda_sim_tfidf_yoy": pd.Series(np.nan, index=df.index, dtype=float),
            "mda_sim_embed_yoy": pd.Series(np.nan, index=df.index, dtype=float),
            "mda_sim_blend_yoy": pd.Series(np.nan, index=df.index, dtype=float),
            "mda_sim_yoy": pd.Series(np.nan, index=df.index, dtype=float),
            "mda_novelty_yoy": pd.Series(np.nan, index=df.index, dtype=float),
        }
    )
    work = df.copy()
    work["report_year"] = pd.to_numeric(work["report_year"], errors="coerce").astype("Int64")
    work["report_type"] = _infer_report_type(work.get("anatime", pd.Series(index=work.index, dtype=object)))
    model = _get_embed_model()
    alpha = float(np.clip(MDA_SIM_BLEND_ALPHA, 0.0, 1.0))
    primary = str(MDA_SIM_PRIMARY).strip().lower()
    for (_, _), grp in work.groupby(["scode", "report_type"], dropna=False):
        sub = grp.sort_values(["report_year", "anatime"] if "anatime" in grp.columns else ["report_year"])
        texts = sub["mda_text_clean"].fillna("").astype(str).tolist()
        if len(texts) < 2:
            continue
        vec = TfidfVectorizer(min_df=1, max_features=20_000)
        try:
            mat = vec.fit_transform(texts)
        except ValueError:
            continue
        tfidf_sims = [np.nan]
        for i in range(1, mat.shape[0]):
            sim = cosine_similarity(mat[i], mat[i - 1])[0, 0]
            tfidf_sims.append(float(sim))

        embed_sims: list[float] = [np.nan] * len(texts)
        if model is not None:
            try:
                emb = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
                for i in range(1, len(texts)):
                    embed_sims[i] = float(np.dot(emb[i], emb[i - 1]))
            except Exception:  # noqa: BLE001
                embed_sims = [np.nan] * len(texts)
        if model is None or np.isnan(pd.Series(embed_sims, dtype=float)).all():
            # Offline-safe fallback: char n-gram cosine as a semantic proxy.
            cvec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=1, max_features=30_000)
            try:
                cmat = cvec.fit_transform(texts)
                for i in range(1, cmat.shape[0]):
                    embed_sims[i] = float(cosine_similarity(cmat[i], cmat[i - 1])[0, 0])
            except Exception:  # noqa: BLE001
                pass

        blend_sims: list[float] = [np.nan] * len(texts)
        for i in range(len(texts)):
            a = tfidf_sims[i]
            b = embed_sims[i]
            if pd.notna(a) and pd.notna(b):
                blend_sims[i] = float(alpha * a + (1.0 - alpha) * b)
            elif pd.notna(a):
                blend_sims[i] = float(a)
            elif pd.notna(b):
                blend_sims[i] = float(b)

        main_sims: list[float] = [np.nan] * len(texts)
        for i in range(len(texts)):
            a = tfidf_sims[i]
            b = embed_sims[i]
            if primary == "embed":
                if pd.notna(b):
                    main_sims[i] = float(b)
                elif pd.notna(a):
                    main_sims[i] = float(a)
            elif primary == "tfidf":
                if pd.notna(a):
                    main_sims[i] = float(a)
                elif pd.notna(b):
                    main_sims[i] = float(b)
            else:
                # fallback to blend when explicitly requested
                if pd.notna(a) and pd.notna(b):
                    main_sims[i] = float(alpha * a + (1.0 - alpha) * b)
                elif pd.notna(a):
                    main_sims[i] = float(a)
                elif pd.notna(b):
                    main_sims[i] = float(b)

        out.loc[sub.index, "mda_sim_tfidf_yoy"] = tfidf_sims
        out.loc[sub.index, "mda_sim_embed_yoy"] = embed_sims
        out.loc[sub.index, "mda_sim_blend_yoy"] = blend_sims
        out.loc[sub.index, "mda_sim_yoy"] = main_sims

    out["mda_novelty_yoy"] = 1.0 - pd.to_numeric(out["mda_sim_yoy"], errors="coerce")
    return out


def build_mda_route_a_features(
    scope_df: pd.DataFrame | None = None,
    *,
    scope_path: Path | None = None,
    fundamentals_fina_path: Path | None = None,
    fundamentals_bs_path: Path | None = None,
    stock_basic_path: Path | None = None,
    out_parquet: Path | None = None,
    out_qc_json: Path | None = None,
) -> tuple[pd.DataFrame, dict]:
    if scope_df is None:
        path = scope_path or (ARTIFACTS_DIR / "mda_hs300_scope.parquet")
        scope_df = pd.read_parquet(path)
    df = scope_df.copy()
    df["scode"] = df["scode"].map(normalize_scode)
    df["anatime"] = pd.to_datetime(df["anatime"], errors="coerce")
    df = df.dropna(subset=["scode", "anatime"]).copy()
    if "report_year" not in df.columns:
        df["report_year"] = df["anatime"].dt.year

    df["mda_text"] = [
        _safe_read_text(p, max_chars=50_000) for p in df.get("mda_text_path", pd.Series(index=df.index, dtype=object))
    ]
    df["mda_text_clean"] = df["mda_text"].map(_normalize_similarity_text)
    df["mda_report_type"] = _infer_report_type(df["anatime"])
    df["mda_length_chars"] = df["mda_text"].str.len().astype(float)
    if "charnum" in df.columns:
        df["mda_length_chars"] = df["mda_length_chars"].where(df["mda_length_chars"] > 0, pd.to_numeric(df["charnum"], errors="coerce"))

    sent_default = pd.to_numeric(df.get("sentnum"), errors="coerce") if "sentnum" in df.columns else pd.Series(np.nan, index=df.index)
    word_default = pd.to_numeric(df.get("wordnum"), errors="coerce") if "wordnum" in df.columns else pd.Series(np.nan, index=df.index)
    df["fog_index"] = [
        _fog_index_from_text(txt, default_sent=float(s) if pd.notna(s) else np.nan, default_word=float(w) if pd.notna(w) else np.nan)
        for txt, s, w in zip(df["mda_text"], sent_default, word_default)
    ]

    fundamentals = load_mda_fundamentals(
        fina_path=fundamentals_fina_path,
        balancesheet_path=fundamentals_bs_path,
        stock_basic_path=stock_basic_path,
    )
    df = attach_event_fundamentals(df, fundamentals)
    df["mda_tone_abnormal"] = _abnormal_tone(df)
    sim_df = _compute_yoy_similarity(df)
    df = pd.concat([df, sim_df], axis=1)
    df["mda_novelty_abn"] = _abnormal_novelty(df, "mda_novelty_yoy")

    keep_cols = [
        "scode",
        "anatime",
        "mda_report_type",
        "mda_tone_abnormal",
        "fog_index",
        "mda_length_chars",
        "mda_sim_tfidf_yoy",
        "mda_sim_embed_yoy",
        "mda_sim_blend_yoy",
        "mda_sim_yoy",
        "mda_novelty_yoy",
        "mda_novelty_abn",
        "roa",
        "ln_assets",
        "leverage",
        "industry",
    ]
    feat = df[[c for c in keep_cols if c in df.columns]].copy()

    if out_parquet is None:
        out_parquet = ARTIFACTS_DIR / "mda_route_a_features.parquet"
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    feat.to_parquet(out_parquet, index=False)

    qc = {
        "n_rows": int(len(feat)),
        "missing_share": {c: float(feat[c].isna().mean()) for c in feat.columns if c not in ("scode", "anatime")},
        "corr_with_mda_tone": {},
        "out_parquet": str(out_parquet),
        "sim_blend_alpha": float(MDA_SIM_BLEND_ALPHA),
        "sim_primary": MDA_SIM_PRIMARY,
        "embed_model": MDA_SIM_EMBED_MODEL,
    }
    if "mda_tone" in df.columns:
        for col in ("mda_tone_abnormal", "fog_index", "mda_sim_tfidf_yoy", "mda_sim_embed_yoy", "mda_sim_blend_yoy", "mda_sim_yoy", "mda_novelty_yoy", "mda_novelty_abn"):
            if col in feat.columns:
                corr = pd.to_numeric(df[col], errors="coerce").corr(pd.to_numeric(df["mda_tone"], errors="coerce"))
                qc["corr_with_mda_tone"][col] = float(corr) if pd.notna(corr) else float("nan")
    if "fog_index" in feat.columns and "mda_length_chars" in feat.columns:
        corr = pd.to_numeric(feat["fog_index"], errors="coerce").corr(pd.to_numeric(feat["mda_length_chars"], errors="coerce"))
        qc["corr_fog_length"] = float(corr) if pd.notna(corr) else float("nan")

    if out_qc_json is None:
        out_qc_json = ARTIFACTS_DIR / "mda_route_a_qc.json"
    out_qc_json.parent.mkdir(parents=True, exist_ok=True)
    out_qc_json.write_text(json.dumps(qc, ensure_ascii=False, indent=2), encoding="utf-8")
    return feat, qc
