from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from interactive_factor.config import (
    ARTIFACTS_DIR,
    DATA_DIR,
    DATA_WORK_DIR,
    DEFAULT_BASE_MODEL,
    RANDOM_SEED,
    SSE_DATA_DIR,
)
from interactive_factor.hf_cache import default_hub_cache_dir

# Columns needed for label/train; drop Excel extras (e.g. words1) to avoid mixed-type Parquet errors.
_SAMPLE_PARQUET_COLS = ("sample_id", "scode", "qtm", "qsubj", "source_relpath", "excel_row")
from interactive_factor.data_io import (
    dedupe_dataframe,
    reservoir_sample_rows,
    sample_rows_per_year,
    write_data_stats,
)
from interactive_factor.infer import infer_corpus_to_parquet
from interactive_factor.infer_checkpoint import salvage_sse_parquet_to_shards
from interactive_factor.predictions_merge import merge_dual_exchange_predictions
from interactive_factor.labeling import label_sample_file
from interactive_factor.panel import build_monthly_panel
from interactive_factor.shard_corpus import shard_interactive_xlsx_corpus
from interactive_factor.train_lora import run_training
from interactive_factor.narrative.align import alignment_spec_dict
from interactive_factor.narrative.gap_panel import build_narrative_gap_panel
from interactive_factor.narrative.guba_period import build_guba_period_panel
from interactive_factor.narrative.interactive_period import build_interactive_period_panel
from interactive_factor.narrative.mda_merge_enriched import merge_mda_enriched
from interactive_factor.narrative.ann_io import load_ann_catalog, write_ann_catalog_qc
from interactive_factor.narrative.ann_period import build_ann_period_panel
from interactive_factor.narrative.ann_llm_labeling import label_ann_llm
from interactive_factor.narrative.ann_merge_enriched import merge_ann_enriched
from interactive_factor.narrative.mda_io import build_mda_period_panel
from interactive_factor.narrative.mda_hs300_scope import build_mda_hs300_scope
from interactive_factor.narrative.mda_llm_labeling import label_mda_llm
from interactive_factor.narrative.mda_qc import build_mda_ab_qc
from interactive_factor.narrative.mda_route_a import build_mda_route_a_features
from interactive_factor.narrative.qc_report import build_narrative_qc_report
from interactive_factor.market.backtest_portfolio import run_portfolio_backtest
from interactive_factor.market.backtest_regression import run_regression_backtest
from interactive_factor.export.hs300_factor_table import (
    export_hs300_factor_table,
    export_hs300_monthly_factor_table,
)
from interactive_factor.market.filter_panel import build_hs300_gap_panel, build_hs300_narrative_scope
from interactive_factor.market.hs300_constituents import export_semiannual_constituents
from interactive_factor.market.hs300_constituents_merge import export_merged_constituents_2010_2025
from interactive_factor.market.tushare_download import download_index_weight, download_mda_fundamentals, get_pro
from interactive_factor.market.tushare_download import download_market_p0, download_market_p1
from interactive_factor.validation import (
    export_validation_sample,
    labels_jsonl_to_csv,
    score_human_validation,
)


def _artifacts() -> Path:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    return ARTIFACTS_DIR


def cmd_prepare(args: argparse.Namespace) -> int:
    mf = int(args.max_files) if args.max_files else None
    out = write_data_stats(
        data_dir=Path(args.data_dir),
        out_path=Path(args.out) if args.out else None,
        max_files=mf,
        sort_by_size=bool(args.smallest_first),
    )
    print(json.dumps({"wrote": str(out)}, ensure_ascii=False))
    return 0


def cmd_sample(args: argparse.Namespace) -> int:
    import sys

    root = Path(args.data_dir)
    if args.strategy == "per_year":
        per = int(args.per_year_rows)
        rows = sample_rows_per_year(
            per_year_rows=per if per > 0 else None,
            total_n=int(args.n),
            seed=int(args.seed),
            data_dir=root,
            show_progress=not bool(args.no_progress),
        )
    else:
        mf = int(args.max_files) if args.max_files else None
        mr = int(args.max_rows_per_file) if args.max_rows_per_file else None
        if mf is None and mr is None:
            print(
                "提示：full_reservoir 会对全部 xlsx 逐行扫描（全库均匀），"
                "可能需数十分钟；下方会显示进度条。改用默认 per_year 可大幅加速。",
                file=sys.stderr,
            )
        rows = reservoir_sample_rows(
            int(args.n),
            seed=int(args.seed),
            data_dir=root,
            max_files=mf,
            max_rows_per_file=mr,
            sort_files_by_size=bool(args.smallest_first),
            show_progress=not bool(args.no_progress),
        )
    df = pd.DataFrame(rows)
    cols = [c for c in _SAMPLE_PARQUET_COLS if c in df.columns]
    df = df[cols]
    if not df.empty and "qtm" in df.columns:
        df["qtm"] = pd.to_datetime(df["qtm"])
    if args.dedupe:
        df = dedupe_dataframe(df)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(json.dumps({"rows": len(df), "wrote": str(out)}, ensure_ascii=False))
    return 0


def cmd_label(args: argparse.Namespace) -> int:
    summary = label_sample_file(
        Path(args.sample),
        Path(args.out),
        max_retries=int(args.retries),
        fail_on_error=bool(args.fail_on_error),
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 1 if summary.get("remaining", 0) > 0 else 0


def cmd_prefetch_model(args: argparse.Namespace) -> int:
    """Download base model into HF hub cache (run when network is stable)."""
    from huggingface_hub import snapshot_download

    repo_id = (args.model or DEFAULT_BASE_MODEL).strip()
    print(
        f"Prefetching {repo_id} into Hugging Face cache (incomplete downloads resume automatically). "
        f"Default cache root: {default_hub_cache_dir()}",
        flush=True,
    )
    path = snapshot_download(repo_id=repo_id)
    print(
        json.dumps(
            {"repo_id": repo_id, "snapshot_path": path, "hub_cache": default_hub_cache_dir()},
            ensure_ascii=False,
        )
    )
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    base_model = args.base_model or DEFAULT_BASE_MODEL
    metrics = run_training(
        Path(args.labels),
        Path(args.out),
        base_model=base_model,
        max_length=int(args.max_length),
        train_frac=float(args.train_frac),
        epochs=int(args.epochs),
        batch_size=int(args.batch_size),
        lr=float(args.lr),
        logging_steps=int(args.logging_steps),
    )
    print(json.dumps({"metrics": metrics, "model_dir": str(Path(args.out))}, ensure_ascii=False, indent=2))
    return 0


def cmd_shard_corpus(args: argparse.Namespace) -> int:
    mf = int(args.max_files) if args.max_files else None
    summary = shard_interactive_xlsx_corpus(
        data_dir=Path(args.data_dir),
        out_dir=Path(args.out_dir),
        rows_per_shard=int(args.rows_per_shard),
        max_files=mf,
        smallest_first=bool(args.smallest_first),
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def cmd_infer(args: argparse.Namespace) -> int:
    mf = int(args.max_files) if args.max_files else None
    source = str(args.source).lower()
    data_dir = Path(args.data_dir) if args.data_dir else None
    if data_dir is None:
        data_dir = SSE_DATA_DIR if source == "sse" else DATA_DIR
    codes_file = Path(args.codes_file) if getattr(args, "codes_file", "") else None
    p = infer_corpus_to_parquet(
        Path(args.model_dir),
        Path(args.out),
        data_dir=data_dir,
        source=source,  # type: ignore[arg-type]
        exchange_scope=str(args.exchange_scope or ""),  # type: ignore[arg-type]
        codes_file=codes_file,
        batch_size=int(args.batch_size),
        flush_every=int(args.flush_every),
        max_files=mf,
        smallest_first=bool(args.smallest_first),
        resume=bool(args.resume),
    )
    print(
        json.dumps(
            {
                "wrote": str(p),
                "source": source,
                "exchange_scope": args.exchange_scope or "",
                "resume": bool(args.resume),
            },
            ensure_ascii=False,
        )
    )
    return 0


def cmd_salvage_sse_shards(args: argparse.Namespace) -> int:
    summary = salvage_sse_parquet_to_shards(
        Path(args.src),
        Path(args.shard_dir) if args.shard_dir else None,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def cmd_merge_predictions(args: argparse.Namespace) -> int:
    summary = merge_dual_exchange_predictions(
        Path(args.szse_predictions),
        Path(args.sse_predictions),
        Path(args.out),
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def cmd_panel(args: argparse.Namespace) -> int:
    p = build_monthly_panel(Path(args.predictions), Path(args.out))
    print(json.dumps({"wrote": str(p)}, ensure_ascii=False))
    return 0


def cmd_labels_to_csv(args: argparse.Namespace) -> int:
    p = labels_jsonl_to_csv(Path(args.in_path), Path(args.out))
    print(json.dumps({"wrote": str(p)}, ensure_ascii=False))
    return 0


def cmd_export_validation(args: argparse.Namespace) -> int:
    p = export_validation_sample(
        Path(args.from_path),
        Path(args.out),
        n=int(args.n),
        seed=int(args.seed),
        pred_col=args.pred_col,
    )
    print(json.dumps({"wrote": str(p), "n": int(args.n)}, ensure_ascii=False))
    return 0


def cmd_narrative_build(args: argparse.Namespace) -> int:
    """Build MD&A + interactive + guba narrative gap panel (multi-source thesis pipeline)."""
    art = _artifacts()
    spec_path = art / "narrative_alignment_spec.json"
    spec_path.write_text(json.dumps(alignment_spec_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    mda_path = Path(args.mda_out) if args.mda_out else art / "mda_period.parquet"
    if getattr(args, "mda", ""):
        mda_path = Path(args.mda)
        mda = pd.read_parquet(mda_path)
    else:
        mda = build_mda_period_panel(
            mda_root=Path(args.mda_dir) if args.mda_dir else None,
            year_start=int(args.year_start),
            year_end=int(args.year_end),
            out_parquet=mda_path,
        )

    monthly = pd.read_parquet(Path(args.monthly_panel))
    ip_path = Path(args.interactive_out) if args.interactive_out else art / "interactive_period.parquet"
    interactive = build_interactive_period_panel(
        mda,
        monthly,
        window_days=int(args.window_days),
        min_questions=int(args.min_questions),
        out_parquet=ip_path,
    )

    guba_path = Path(args.guba_out) if args.guba_out else art / "guba_period.parquet"
    guba = pd.DataFrame()
    if not args.skip_guba:
        guba_scope = interactive
        if getattr(args, "guba_scope", "") == "hs300":
            guba_scope = build_hs300_narrative_scope(mda, interactive)
        guba = build_guba_period_panel(
            mda,
            scope=guba_scope,
            guba_root=Path(args.guba_dir) if args.guba_dir else None,
            model_dir=Path(args.model_dir) if args.model_dir else None,
            window_days=int(args.window_days),
            max_posts=int(args.guba_max_posts),
            use_lora=not args.no_lora,
            out_parquet=guba_path,
            resume=not getattr(args, "no_guba_resume", False),
        )

    gap_path = Path(args.out) if args.out else art / "narrative_gap_panel.parquet"
    xlsx_path = Path(args.out_xlsx) if args.out_xlsx else art / "narrative_gap_panel.xlsx"
    gap = build_narrative_gap_panel(
        mda,
        interactive,
        guba if not guba.empty else None,
        out_parquet=gap_path,
        out_xlsx=xlsx_path,
    )

    qc = build_narrative_qc_report(gap, mda, monthly_panel=monthly, out_dir=art, top_n=int(args.qc_top_n))
    print(
        json.dumps(
            {
                "mda_rows": len(mda),
                "interactive_rows": len(interactive),
                "guba_rows": len(guba),
                "gap_rows": len(gap),
                "qc": qc,
                "wrote": {
                    "mda": str(mda_path),
                    "interactive": str(ip_path),
                    "guba": str(guba_path) if not args.skip_guba else None,
                    "gap_parquet": str(gap_path),
                    "gap_xlsx": str(xlsx_path),
                    "alignment_spec": str(spec_path),
                },
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def cmd_market_download(args: argparse.Namespace) -> int:
    out: dict = {}
    if not args.p1_only:
        out["p0"] = download_market_p0(force=bool(args.force))
    if args.p1 or args.p1_only:
        out["p1"] = download_market_p1(force=bool(args.force))
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


def cmd_mda_hs300_scope(args: argparse.Namespace) -> int:
    art = _artifacts()
    scope_path = Path(args.out) if args.out else art / "mda_hs300_scope.parquet"
    qc_path = Path(args.qc_out) if args.qc_out else art / "mda_hs300_scope_qc.json"
    scope, qc = build_mda_hs300_scope(
        mda_path=Path(args.mda) if args.mda else None,
        weight_path=Path(args.weight) if args.weight else None,
        out_parquet=scope_path,
        out_qc_json=qc_path,
        year_start=int(args.year_start),
        year_end=int(args.year_end),
        reference_gap_path=Path(args.reference_gap) if args.reference_gap else None,
    )
    print(
        json.dumps(
            {
                "rows": int(len(scope)),
                "stocks": int(scope["scode"].nunique()) if not scope.empty else 0,
                "wrote": {"scope": str(scope_path), "qc": str(qc_path)},
                "qc": qc,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def cmd_mda_download_fundamentals(args: argparse.Namespace) -> int:
    summary = download_mda_fundamentals(force=bool(args.force))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def cmd_mda_enrich_a(args: argparse.Namespace) -> int:
    art = _artifacts()
    feats, qc = build_mda_route_a_features(
        scope_path=Path(args.scope) if args.scope else None,
        fundamentals_fina_path=Path(args.fina) if args.fina else None,
        fundamentals_bs_path=Path(args.balancesheet) if args.balancesheet else None,
        stock_basic_path=Path(args.stock_basic) if args.stock_basic else None,
        out_parquet=Path(args.out) if args.out else art / "mda_route_a_features.parquet",
        out_qc_json=Path(args.qc_out) if args.qc_out else art / "mda_route_a_qc.json",
    )
    print(json.dumps({"rows": len(feats), "qc": qc}, ensure_ascii=False, indent=2))
    return 0


def cmd_mda_label_llm(args: argparse.Namespace) -> int:
    summary = label_mda_llm(
        scope_path=Path(args.scope) if args.scope else None,
        out_jsonl=Path(args.out) if args.out else None,
        max_retries=int(args.retries),
        fail_on_error=bool(args.fail_on_error),
        model=args.model or None,
        max_rows=int(args.max_rows),
        workers=int(args.workers),
        request_timeout_sec=float(args.request_timeout_sec),
        heartbeat_sec=float(args.heartbeat_sec),
        max_stall_sec=float(args.max_stall_sec),
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 1 if summary.get("remaining", 0) > 0 else 0


def cmd_mda_merge_enriched(args: argparse.Namespace) -> int:
    art = _artifacts()
    enriched, qc = merge_mda_enriched(
        scope_path=Path(args.scope) if args.scope else None,
        route_a_path=Path(args.route_a) if args.route_a else None,
        llm_jsonl_path=Path(args.llm_jsonl) if args.llm_jsonl else None,
        out_parquet=Path(args.out) if args.out else art / "mda_hs300_enriched.parquet",
        out_qc_json=Path(args.qc_out) if args.qc_out else art / "mda_hs300_enriched_qc.json",
    )
    print(json.dumps({"rows": len(enriched), "qc": qc}, ensure_ascii=False, indent=2))
    return 0


def cmd_ann_build_catalog(args: argparse.Namespace) -> int:
    art = _artifacts()
    catalog = load_ann_catalog(
        index_path=Path(args.index) if args.index else None,
        txt_root=Path(args.txt_root) if args.txt_root else None,
        min_chars=int(args.min_chars),
        out_parquet=Path(args.out) if args.out else art / "ann_catalog.parquet",
    )
    qc = write_ann_catalog_qc(catalog, Path(args.qc_out) if args.qc_out else art / "ann_catalog_qc.json")
    print(json.dumps({"rows": len(catalog), "qc": qc}, ensure_ascii=False, indent=2))
    return 0


def cmd_ann_build_period(args: argparse.Namespace) -> int:
    from interactive_factor.narrative.align import filter_anatime_years

    art = _artifacts()
    mda = pd.read_parquet(Path(args.mda) if args.mda else art / "mda_hs300_enriched_2015_2024.parquet")
    mda = filter_anatime_years(mda, year_start=int(args.year_start), year_end=int(args.year_end))
    catalog = pd.read_parquet(Path(args.catalog) if args.catalog else art / "ann_catalog.parquet")
    panel = build_ann_period_panel(
        mda,
        catalog,
        window_days=int(args.window_days),
        min_announcements=int(args.min_announcements),
        max_docs_per_window=int(args.max_docs),
        llm_max_chars=int(args.llm_max_chars),
        out_parquet=Path(args.out) if args.out else art / "ann_period.parquet",
    )
    print(json.dumps({"rows": len(panel), "out": args.out or str(art / "ann_period.parquet")}, ensure_ascii=False))
    return 0


def cmd_ann_label_llm(args: argparse.Namespace) -> int:
    art = _artifacts()
    summary = label_ann_llm(
        scope_path=Path(args.scope) if args.scope else art / "ann_period.parquet",
        out_jsonl=Path(args.out) if args.out else art / "labels_ann_llm.jsonl",
        max_retries=int(args.retries),
        fail_on_error=bool(args.fail_on_error),
        model=args.model or None,
        max_rows=int(args.max_rows),
        workers=int(args.workers),
        request_timeout_sec=float(args.request_timeout_sec),
        heartbeat_sec=float(args.heartbeat_sec),
        max_stall_sec=float(args.max_stall_sec),
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def cmd_ann_merge_enriched(args: argparse.Namespace) -> int:
    art = _artifacts()
    enriched, qc = merge_ann_enriched(
        mda_enriched_path=Path(args.mda) if args.mda else art / "mda_hs300_enriched_2015_2024.parquet",
        ann_period_path=Path(args.ann_period) if args.ann_period else art / "ann_period.parquet",
        llm_jsonl_path=Path(args.llm_jsonl) if args.llm_jsonl else art / "labels_ann_llm.jsonl",
        out_parquet=Path(args.out) if args.out else art / "mda_hs300_enriched_with_ann.parquet",
        out_qc_json=Path(args.qc_out) if args.qc_out else art / "mda_hs300_enriched_with_ann_qc.json",
    )
    print(json.dumps({"rows": len(enriched), "qc": qc}, ensure_ascii=False, indent=2))
    return 0


def cmd_mda_qc_ab(args: argparse.Namespace) -> int:
    art = _artifacts()
    qc = build_mda_ab_qc(
        enriched_path=Path(args.enriched) if args.enriched else None,
        out_json=Path(args.out) if args.out else art / "mda_ab_qc_summary.json",
        out_corr_csv=Path(args.corr_out) if args.corr_out else art / "mda_ab_corr_matrix.csv",
        out_note_md=Path(args.note_out) if args.note_out else art / "mda_ab_qc_note.md",
    )
    print(json.dumps(qc, ensure_ascii=False, indent=2))
    return 0


def _resolve_guba_scope(
    args: argparse.Namespace,
    mda: pd.DataFrame,
    art: Path,
) -> pd.DataFrame:
    scope_name = getattr(args, "scope", "hs300")
    if scope_name == "hs300":
        ip_path = Path(args.interactive) if getattr(args, "interactive", "") else art / "interactive_period.parquet"
        interactive = pd.read_parquet(ip_path)
        return build_hs300_narrative_scope(mda, interactive)
    if scope_name == "interactive":
        ip_path = Path(args.interactive) if getattr(args, "interactive", "") else art / "interactive_period.parquet"
        ip = pd.read_parquet(ip_path)
        return ip[["scode", "anatime"]].drop_duplicates()
    scope_path = Path(getattr(args, "scope_path", "") or "")
    if not scope_path.is_file():
        raise FileNotFoundError(f"scope parquet not found: {scope_path}")
    return pd.read_parquet(scope_path)[["scode", "anatime"]].drop_duplicates()


def cmd_guba_build(args: argparse.Namespace) -> int:
    """Build guba_period for a scoped (scode, anatime) universe (default: HS300 PIT)."""
    import os

    # Avoid HuggingFace Hub timeouts during LoRA load (use local cache only unless HF_FORCE_ONLINE=1).
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_LOCAL_FILES_ONLY", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    art = _artifacts()
    mda_path = Path(args.mda) if args.mda else art / "mda_period.parquet"
    mda = pd.read_parquet(mda_path)
    scope = _resolve_guba_scope(args, mda, art)
    guba_path = Path(args.out) if args.out else art / "guba_period_hs300.parquet"
    guba = build_guba_period_panel(
        mda,
        scope=scope,
        guba_root=Path(args.guba_dir) if args.guba_dir else None,
        model_dir=Path(args.model_dir) if args.model_dir else None,
        window_days=int(args.window_days),
        max_posts=int(args.guba_max_posts),
        use_lora=not args.no_lora,
        out_parquet=guba_path,
        resume=not args.no_resume,
        flush_every=int(args.flush_every),
    )
    print(
        json.dumps(
            {
                "scope": getattr(args, "scope", "hs300"),
                "scope_rows": int(len(scope)),
                "scope_stocks": int(scope["scode"].nunique()),
                "guba_rows": int(len(guba)),
                "guba_stocks": int(guba["scode"].nunique()) if not guba.empty else 0,
                "wrote": str(guba_path),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def cmd_narrative_merge_guba(args: argparse.Namespace) -> int:
    """Re-merge MD&A + interactive + guba into narrative_gap_panel; refresh HS300 subset."""
    art = _artifacts()
    mda = pd.read_parquet(Path(args.mda) if args.mda else art / "mda_period.parquet")
    interactive = pd.read_parquet(Path(args.interactive) if args.interactive else art / "interactive_period.parquet")
    guba_path = Path(args.guba) if args.guba else art / "guba_period_hs300.parquet"
    guba = pd.read_parquet(guba_path) if guba_path.is_file() else pd.DataFrame()

    gap_path = Path(args.out) if args.out else art / "narrative_gap_panel.parquet"
    xlsx_path = Path(args.out_xlsx) if args.out_xlsx else art / "narrative_gap_panel.xlsx"
    gap = build_narrative_gap_panel(
        mda,
        interactive,
        guba if not guba.empty else None,
        out_parquet=gap_path,
        out_xlsx=xlsx_path,
    )
    hs300_path = Path(args.hs300_out) if getattr(args, "hs300_out", "") else art / "narrative_gap_hs300.parquet"
    hs300 = build_hs300_gap_panel(gap_panel=gap, out_parquet=hs300_path)
    monthly = pd.read_parquet(Path(args.monthly_panel) if args.monthly_panel else art / "monthly_factor_panel.parquet")
    qc = build_narrative_qc_report(gap, mda, monthly_panel=monthly, out_dir=art, top_n=int(args.qc_top_n))
    print(
        json.dumps(
            {
                "guba_rows": len(guba),
                "gap_rows": len(gap),
                "hs300_rows": len(hs300),
                "qc": qc,
                "wrote": {
                    "gap_parquet": str(gap_path),
                    "gap_xlsx": str(xlsx_path),
                    "hs300": str(hs300_path),
                },
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def cmd_download_hs300_weight(args: argparse.Namespace) -> int:
    from interactive_factor.config import HS300_WEIGHT_DIR

    pro = get_pro()
    path = download_index_weight(
        pro,
        HS300_WEIGHT_DIR,
        force=args.force,
        start_date=str(args.start_date),
    )
    print(json.dumps({"wrote": str(path)}, ensure_ascii=False))
    return 0


def cmd_merge_hs300_constituents(args: argparse.Namespace) -> int:
    from pathlib import Path as _P

    ext = _P(args.external) if args.external else None
    if ext is None or not ext.is_file():
        for cand in (
            _P("/Users/dori/Documents/毕业论文/RawData/HS300_Constituents/2010-2015沪深300.xlsx"),
            _artifacts() / "incoming" / "2010-2015沪深300.xlsx",
            _P(
                "/Users/dori/Library/Containers/com.tencent.xinWeChat/Data/Documents/"
                "xwechat_files/wxid_t7s5kn82o9v922_f1c2/msg/file/2026-05/2010-2015沪深300.xlsx"
            ),
        ):
            if cand.is_file():
                ext = cand
                break
    if ext is None or not ext.is_file():
        print("error: 2010-2015 xlsx not found; use --external or copy to artifacts/incoming/", flush=True)
        return 1
    df, path, qc = export_merged_constituents_2010_2025(
        ext,
        year_start=int(args.year_start),
        year_end=int(args.year_end),
        out_csv=_P(args.out) if args.out else None,
    )
    print(json.dumps({"rows": len(df), "wrote": str(path)}, ensure_ascii=False, indent=2))
    return 0


def cmd_export_hs300_constituents(args: argparse.Namespace) -> int:
    df, csv_path, qc = export_semiannual_constituents(
        year_start=int(args.year_start),
        year_end=int(args.year_end),
        out_csv=Path(args.out) if args.out else None,
        matrix_fallback=not args.no_matrix_fallback,
    )
    print(
        json.dumps(
            {"rows": len(df), "wrote_csv": str(csv_path), "by_period": qc.get("by_period")},
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def cmd_export_hs300_monthly_factor_table(args: argparse.Namespace) -> int:
    df, csv_path, qc = export_hs300_monthly_factor_table(
        monthly_panel_path=Path(args.monthly_panel),
        year_start=int(args.year_start),
        year_end=int(args.year_end),
        weight_path=Path(args.weight) if args.weight else None,
        out_csv=Path(args.out) if args.out else None,
        pit_skeleton=not args.no_pit_skeleton,
    )
    print(
        json.dumps(
            {
                "rows": len(df),
                "wrote_csv": str(csv_path),
                "wrote_xlsx": str(csv_path.with_suffix(".xlsx")),
                "qc": {k: qc[k] for k in ("n_output_rows", "factor_c_nonnull_share", "export_type")},
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def cmd_export_hs300_factor_table(args: argparse.Namespace) -> int:
    df, csv_path, qc = export_hs300_factor_table(
        monthly_panel_path=Path(args.monthly_panel),
        year_start=int(args.year_start),
        year_end=int(args.year_end),
        window_days=int(args.window_days),
        min_questions=int(args.min_questions),
        weight_path=Path(args.weight) if args.weight else None,
        out_csv=Path(args.out) if args.out else None,
        out_xlsx=Path(args.out_xlsx) if args.out_xlsx else None,
        write_wide_sheet=not args.no_wide_sheet,
    )
    print(
        json.dumps(
            {
                "rows": len(df),
                "wrote_csv": str(csv_path),
                "wrote_xlsx": str(csv_path.with_suffix(".xlsx")),
                "qc": {k: qc[k] for k in ("n_skeleton_rows", "n_output_rows", "factor_c_nonnull_share", "note_2015_2018")},
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def cmd_filter_hs300(args: argparse.Namespace) -> int:
    df = build_hs300_gap_panel(
        gap_path=Path(args.gap) if args.gap else None,
        weight_path=Path(args.weight) if args.weight else None,
        out_parquet=Path(args.out) if args.out else None,
    )
    print(json.dumps({"rows": len(df), "wrote": args.out or str(_artifacts() / "narrative_gap_hs300.parquet")}, ensure_ascii=False))
    return 0


def cmd_backtest_narrative(args: argparse.Namespace) -> int:
    panel_path = Path(args.panel) if args.panel else _artifacts() / "narrative_gap_hs300.parquet"
    if not panel_path.is_file():
        print(f"error: panel not found: {panel_path}", flush=True)
        print("  run: ifactor filter-hs300", flush=True)
        return 1
    apply_filter = not getattr(args, "no_trade_filter", False)
    print(f"backtest-narrative: panel={panel_path} trade_filter={apply_filter}", flush=True)
    print("  [1/2] portfolio sort (forward returns + HS300 excess)...", flush=True)
    port = run_portfolio_backtest(panel_path=panel_path, apply_trade_filter=apply_filter, gap_col=str(args.gap_col))
    print("  [2/2] panel regression...", flush=True)
    reg = run_regression_backtest(
        panel_path=panel_path,
        gap_col=str(args.gap_col),
        ret_col=args.ret_col,
        apply_trade_filter=apply_filter,
    )
    print("done. wrote artifacts/backtest_portfolio_* and backtest_regression_*", flush=True)
    print(json.dumps({"portfolio": port, "regression": reg}, ensure_ascii=False, indent=2))
    return 0 if "error" not in reg else 0


def cmd_score_validation(args: argparse.Namespace) -> int:
    r = score_human_validation(
        Path(args.file),
        pred_col=args.pred_col,
        human_col=args.human_col,
        pass_threshold=float(args.threshold),
    )
    print(json.dumps(r, ensure_ascii=False, indent=2, default=str))
    return 0 if r["summary"]["passed"] else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="A-share interactive Q&A factor pipeline (SZSE 互动易 + SSE e互动)"
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    ap = sub.add_parser("prepare", help="Scan xlsx and write cleaned row counts per file")
    ap.add_argument("--data-dir", type=str, default=str(DATA_DIR))
    ap.add_argument("--max-files", type=int, default=0, help="If >0, only scan the first N xlsx files (sorted paths)")
    ap.add_argument("--smallest-first", action="store_true", help="Order files by ascending size before applying --max-files")
    ap.add_argument("--out", type=str, default="")
    ap.set_defaults(func=cmd_prepare)

    ap = sub.add_parser(
        "sample",
        help="Sample cleaned questions: default per calendar-year folder (fast); optional full-reservoir over all rows",
    )
    ap.add_argument("--data-dir", type=str, default=str(DATA_DIR))
    ap.add_argument(
        "--strategy",
        type=str,
        choices=("per_year", "full_reservoir"),
        default="per_year",
        help="per_year: each year folder take --per-year-rows then stop (fast). full_reservoir: uniform over entire corpus (slow).",
    )
    ap.add_argument(
        "--per-year-rows",
        type=int,
        default=170,
        help="With per_year: rows per year folder; use 0 to split --n evenly across years instead",
    )
    ap.add_argument("--n", type=int, default=1000, help="full_reservoir: reservoir size. per_year with --per-year-rows 0: total rows to split across years")
    ap.add_argument("--seed", type=int, default=RANDOM_SEED)
    ap.add_argument("--dedupe", action="store_true")
    ap.add_argument("--max-files", type=int, default=0, help="full_reservoir only: scan at most N xlsx files")
    ap.add_argument(
        "--max-rows-per-file",
        type=int,
        default=0,
        help="full_reservoir only: stop each file after this many cleaned rows (biased)",
    )
    ap.add_argument(
        "--smallest-first",
        action="store_true",
        help="full_reservoir only: process xlsx in ascending file-size order",
    )
    ap.add_argument("--no-progress", action="store_true", help="Disable tqdm progress bars")
    ap.add_argument("--out", type=str, default=str(_artifacts() / "sample_1000.parquet"))
    ap.set_defaults(func=cmd_sample)

    ap = sub.add_parser("label", help="Weak-label sample parquet via DeepSeek API (resumable jsonl)")
    ap.add_argument("--sample", type=str, default=str(_artifacts() / "sample_1000.parquet"))
    ap.add_argument("--out", type=str, default=str(_artifacts() / "labels.jsonl"))
    ap.add_argument("--retries", type=int, default=5)
    ap.add_argument(
        "--fail-on-error",
        action="store_true",
        help="Stop entire run on first sample failure after retries (default: log and continue)",
    )
    ap.set_defaults(func=cmd_label)

    ap = sub.add_parser(
        "prefetch-model",
        help="Download FinBERT2 (or --model) into HF cache; use when VPN is stable, then infer/train work offline-first",
    )
    ap.add_argument(
        "--model",
        type=str,
        default="",
        help=f"Hub repo id (default: {DEFAULT_BASE_MODEL})",
    )
    ap.set_defaults(func=cmd_prefetch_model)

    ap = sub.add_parser("train", help="LoRA fine-tune sequence classifier on labels.jsonl")
    ap.add_argument("--labels", type=str, default=str(_artifacts() / "labels.jsonl"))
    ap.add_argument("--out", type=str, default=str(_artifacts() / "model_lora"))
    ap.add_argument("--base-model", type=str, default="")
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--train-frac", type=float, default=0.8)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument(
        "--logging-steps",
        type=int,
        default=0,
        help="Trainer log interval in optimizer steps; 0=auto (~15 loss logs per epoch on stderr)",
    )
    ap.set_defaults(func=cmd_train)

    ap = sub.add_parser(
        "shard-corpus",
        help="Split each 用户与公司问答*.xlsx into smaller xlsx (same columns); use --data-dir on infer for finer tqdm / easier retry",
    )
    ap.add_argument("--data-dir", type=str, default=str(DATA_DIR), help="Source tree (original xlsx)")
    ap.add_argument(
        "--out-dir",
        type=str,
        required=True,
        help="Output root (must be outside --data-dir); mirrors year subfolders",
    )
    ap.add_argument(
        "--rows-per-shard",
        type=int,
        default=50_000,
        help="Max data rows per output file (excluding header row)",
    )
    ap.add_argument("--max-files", type=int, default=0, help="If >0, only split the first N source xlsx")
    ap.add_argument(
        "--smallest-first",
        action="store_true",
        help="Process smallest source files first (faster feedback)",
    )
    ap.set_defaults(func=cmd_shard_corpus)

    ap = sub.add_parser("infer", help="Score cleaned corpus (SZSE xlsx or SSE e互动 csv)")
    ap.add_argument("--model-dir", type=str, default=str(_artifacts() / "model_lora"))
    ap.add_argument("--data-dir", type=str, default="", help="Default: DATA_DIR (szse) or SSE_DATA_DIR (sse)")
    ap.add_argument(
        "--source",
        type=str,
        choices=("szse", "sse"),
        default="szse",
        help="szse=互动易 xlsx; sse=上交所 SH.*.csv (e互动)",
    )
    ap.add_argument(
        "--exchange-scope",
        type=str,
        choices=("", "hs300_sh"),
        default="",
        help="sse only: limit to HS300 Shanghai listings (~290 SH.*.csv)",
    )
    ap.add_argument(
        "--codes-file",
        type=str,
        default="",
        help="sse only: one scode per line; limits infer to those SH.*.csv (overrides --exchange-scope filter)",
    )
    ap.add_argument("--out", type=str, default=str(_artifacts() / "full_predictions.parquet"))
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--flush-every", type=int, default=4096)
    ap.add_argument(
        "--max-files",
        type=int,
        default=0,
        help="If >0, process at most N source files (after --resume skips completed SSE csv)",
    )
    ap.add_argument(
        "--smallest-first",
        action="store_true",
        help="Sort source files by ascending size before scanning",
    )
    ap.add_argument(
        "--resume",
        action="store_true",
        help="Skip scodes already in --out; SSE writes valid parquet after each csv (safe retry)",
    )
    ap.set_defaults(func=cmd_infer)

    ap = sub.add_parser(
        "salvage-sse-shards",
        help="Split a damaged sse_predictions_hs300.parquet into per-scode shards for --resume",
    )
    ap.add_argument(
        "--src",
        type=str,
        default=str(_artifacts() / "sse_predictions_hs300.parquet"),
    )
    ap.add_argument("--shard-dir", type=str, default="")
    ap.set_defaults(func=cmd_salvage_sse_shards)

    ap = sub.add_parser(
        "merge-predictions",
        help="Merge SZSE predictions (drop SH rows) + SSE predictions -> merged_predictions.parquet",
    )
    ap.add_argument(
        "--szse-predictions",
        type=str,
        default=str(_artifacts() / "full_predictions.parquet"),
    )
    ap.add_argument(
        "--sse-predictions",
        type=str,
        default=str(_artifacts() / "sse_predictions_hs300.parquet"),
    )
    ap.add_argument("--out", type=str, default=str(_artifacts() / "merged_predictions.parquet"))
    ap.set_defaults(func=cmd_merge_predictions)

    ap = sub.add_parser("panel", help="Aggregate predictions to monthly stock panel")
    ap.add_argument("--predictions", type=str, default=str(_artifacts() / "merged_predictions.parquet"))
    ap.add_argument("--out", type=str, default=str(_artifacts() / "monthly_factor_panel.parquet"))
    ap.set_defaults(func=cmd_panel)

    ap = sub.add_parser(
        "narrative-build",
        help="Build narrative gap panel: MD&A tone vs interactive/guba (thesis multi-source pipeline)",
    )
    ap.add_argument("--mda", type=str, default="", help="Use prebuilt mda parquet (e.g., mda_hs300_enriched.parquet)")
    ap.add_argument("--mda-dir", type=str, default="", help="MD&A root (default: THESIS RawData MD&A folder)")
    ap.add_argument("--guba-dir", type=str, default="", help="Guba CSV root")
    ap.add_argument(
        "--monthly-panel",
        type=str,
        default=str(_artifacts() / "monthly_factor_panel.parquet"),
    )
    ap.add_argument("--model-dir", type=str, default=str(_artifacts() / "model_lora_v2"))
    ap.add_argument("--year-start", type=int, default=2020)
    ap.add_argument("--year-end", type=int, default=2024)
    ap.add_argument("--window-days", type=int, default=90)
    ap.add_argument("--min-questions", type=int, default=5)
    ap.add_argument("--guba-max-posts", type=int, default=500)
    ap.add_argument("--skip-guba", action="store_true", help="Skip guba sampling (faster)")
    ap.add_argument(
        "--guba-scope",
        type=str,
        default="",
        choices=["", "hs300", "interactive"],
        help="Limit guba to scope: hs300=PIT HS300 keys; interactive=full interactive_period keys",
    )
    ap.add_argument("--no-guba-resume", action="store_true", help="Do not resume partial guba parquet")
    ap.add_argument("--no-lora", action="store_true", help="Skip LoRA scoring on guba posts")
    ap.add_argument("--mda-out", type=str, default="")
    ap.add_argument("--interactive-out", type=str, default="")
    ap.add_argument("--guba-out", type=str, default="")
    ap.add_argument("--out", type=str, default="")
    ap.add_argument("--out-xlsx", type=str, default="")
    ap.add_argument("--qc-top-n", type=int, default=20)
    ap.set_defaults(func=cmd_narrative_build)

    ap = sub.add_parser(
        "guba-build",
        help="Build guba_period.parquet for scoped stock-periods (default: HS300 PIT, 2020-2024)",
    )
    ap.add_argument("--scope", type=str, default="hs300", choices=["hs300", "interactive", "file"])
    ap.add_argument("--scope-path", type=str, default="", help="Parquet with scode, anatime when --scope file")
    ap.add_argument("--mda", type=str, default="")
    ap.add_argument("--interactive", type=str, default="")
    ap.add_argument("--guba-dir", type=str, default="")
    ap.add_argument("--model-dir", type=str, default=str(_artifacts() / "model_lora_v2"))
    ap.add_argument("--window-days", type=int, default=90)
    ap.add_argument("--guba-max-posts", type=int, default=500)
    ap.add_argument("--no-lora", action="store_true", help="Lexicon tone only (faster)")
    ap.add_argument("--no-resume", action="store_true", help="Restart guba output from scratch")
    ap.add_argument("--flush-every", type=int, default=5, help="Flush parquet every N stocks")
    ap.add_argument("--out", type=str, default="")
    ap.set_defaults(func=cmd_guba_build)

    ap = sub.add_parser(
        "narrative-merge-guba",
        help="Merge existing mda/interactive/guba into narrative_gap_panel and refresh HS300 subset",
    )
    ap.add_argument("--mda", type=str, default="")
    ap.add_argument("--interactive", type=str, default="")
    ap.add_argument("--guba", type=str, default="")
    ap.add_argument("--monthly-panel", type=str, default=str(_artifacts() / "monthly_factor_panel.parquet"))
    ap.add_argument("--out", type=str, default="")
    ap.add_argument("--out-xlsx", type=str, default="")
    ap.add_argument("--hs300-out", type=str, default="")
    ap.add_argument("--qc-top-n", type=int, default=20)
    ap.set_defaults(func=cmd_narrative_merge_guba)

    ap = sub.add_parser("market-download", help="Download TuShare P0/P1 market data for HS300 backtest")
    ap.add_argument("--p1", action="store_true", help="Also download P1 (daily_basic, suspend, limits)")
    ap.add_argument("--p1-only", action="store_true", help="Download P1 only (skip P0)")
    ap.add_argument("--force", action="store_true", help="Re-download even if cached files exist")
    ap.set_defaults(func=cmd_market_download)

    ap = sub.add_parser(
        "mda-hs300-scope",
        help="Build HS300 PIT MD&A scope table (scode, anatime keyed)",
    )
    ap.add_argument("--mda", type=str, default="", help="Input mda_period parquet (default: artifacts/mda_period.parquet)")
    ap.add_argument("--weight", type=str, default="", help="HS300 index_weight CSV (default auto-detect)")
    ap.add_argument("--year-start", type=int, default=2020)
    ap.add_argument("--year-end", type=int, default=2024)
    ap.add_argument("--reference-gap", type=str, default="", help="Optional narrative_gap_hs300 parquet for overlap QC")
    ap.add_argument("--out", type=str, default="")
    ap.add_argument("--qc-out", type=str, default="")
    ap.set_defaults(func=cmd_mda_hs300_scope)

    ap = sub.add_parser(
        "mda-download-fundamentals",
        help="Download TuShare fundamentals for MD&A route A controls",
    )
    ap.add_argument("--force", action="store_true")
    ap.set_defaults(func=cmd_mda_download_fundamentals)

    ap = sub.add_parser(
        "mda-enrich-a",
        help="Build route A MD&A features: abnormal tone, readability, yoy similarity",
    )
    ap.add_argument("--scope", type=str, default="", help="Input mda_hs300_scope parquet")
    ap.add_argument("--fina", type=str, default="", help="fina_indicator parquet")
    ap.add_argument("--balancesheet", type=str, default="", help="balancesheet parquet")
    ap.add_argument("--stock-basic", type=str, default="", help="stock_basic.csv for industry")
    ap.add_argument("--out", type=str, default="")
    ap.add_argument("--qc-out", type=str, default="")
    ap.set_defaults(func=cmd_mda_enrich_a)

    ap = sub.add_parser(
        "mda-label-llm",
        help="Label MD&A full text with DeepSeek 5-dimension scores (resumable jsonl)",
    )
    ap.add_argument("--scope", type=str, default="", help="Input mda_hs300_scope parquet")
    ap.add_argument("--out", type=str, default=str(_artifacts() / "labels_mda_llm.jsonl"))
    ap.add_argument("--model", type=str, default="")
    ap.add_argument("--retries", type=int, default=5)
    ap.add_argument("--max-rows", type=int, default=0, help="If >0, label only first N scope rows (smoke test)")
    ap.add_argument("--workers", type=int, default=0, help="Parallel workers; 0 uses number of API keys")
    ap.add_argument("--request-timeout-sec", type=float, default=120.0)
    ap.add_argument("--heartbeat-sec", type=float, default=20.0)
    ap.add_argument(
        "--max-stall-sec",
        type=float,
        default=900.0,
        help="Abort run if no task completes for this many seconds",
    )
    ap.add_argument("--fail-on-error", action="store_true")
    ap.set_defaults(func=cmd_mda_label_llm)

    ap = sub.add_parser(
        "mda-merge-enriched",
        help="Merge MD&A scope + route A + route B outputs",
    )
    ap.add_argument("--scope", type=str, default="")
    ap.add_argument("--route-a", type=str, default="")
    ap.add_argument("--llm-jsonl", type=str, default="")
    ap.add_argument("--out", type=str, default="")
    ap.add_argument("--qc-out", type=str, default="")
    ap.set_defaults(func=cmd_mda_merge_enriched)

    ap = sub.add_parser("ann-build-catalog", help="Build announcement txt catalog from index parquet")
    ap.add_argument("--index", type=str, default="", help="announcements_txt_index.parquet")
    ap.add_argument("--txt-root", type=str, default="", help="ANN txt root (default ANN_DATA_DIR/txt)")
    ap.add_argument("--min-chars", type=int, default=50)
    ap.add_argument("--out", type=str, default="")
    ap.add_argument("--qc-out", type=str, default="")
    ap.set_defaults(func=cmd_ann_build_catalog)

    ap = sub.add_parser(
        "ann-build-period",
        help="Aggregate announcements into MD&A windows (scode, anatime)",
    )
    ap.add_argument("--mda", type=str, default="", help="MD&A enriched parquet defining periods")
    ap.add_argument("--catalog", type=str, default="", help="ann_catalog.parquet")
    ap.add_argument("--window-days", type=int, default=90)
    ap.add_argument("--min-announcements", type=int, default=1)
    ap.add_argument("--max-docs", type=int, default=20, help="Max announcements concatenated per window")
    ap.add_argument("--llm-max-chars", type=int, default=12000)
    ap.add_argument("--year-start", type=int, default=2017)
    ap.add_argument("--year-end", type=int, default=2024)
    ap.add_argument("--out", type=str, default="")
    ap.set_defaults(func=cmd_ann_build_period)

    ap = sub.add_parser(
        "ann-label-llm",
        help="Label announcement-window text with DeepSeek (resumable jsonl; needs network)",
    )
    ap.add_argument("--scope", type=str, default="", help="ann_period.parquet")
    ap.add_argument("--out", type=str, default=str(_artifacts() / "labels_ann_llm.jsonl"))
    ap.add_argument("--model", type=str, default="")
    ap.add_argument("--retries", type=int, default=5)
    ap.add_argument("--max-rows", type=int, default=0)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--request-timeout-sec", type=float, default=120.0)
    ap.add_argument("--heartbeat-sec", type=float, default=20.0)
    ap.add_argument("--max-stall-sec", type=float, default=900.0)
    ap.add_argument("--fail-on-error", action="store_true")
    ap.set_defaults(func=cmd_ann_label_llm)

    ap = sub.add_parser(
        "ann-merge-enriched",
        help="Merge announcement period + LLM labels into MD&A enriched panel",
    )
    ap.add_argument("--mda", type=str, default="")
    ap.add_argument("--ann-period", type=str, default="")
    ap.add_argument("--llm-jsonl", type=str, default="")
    ap.add_argument("--out", type=str, default="")
    ap.add_argument("--qc-out", type=str, default="")
    ap.set_defaults(func=cmd_ann_merge_enriched)

    ap = sub.add_parser(
        "mda-qc-ab",
        help="Generate QC summary/correlation matrix for MD&A A+B enriched panel",
    )
    ap.add_argument("--enriched", type=str, default="")
    ap.add_argument("--out", type=str, default="")
    ap.add_argument("--corr-out", type=str, default="")
    ap.add_argument("--note-out", type=str, default="")
    ap.set_defaults(func=cmd_mda_qc_ab)

    ap = sub.add_parser(
        "download-hs300-weight",
        help="Download TuShare index_weight month-ends (default from 2010-01)",
    )
    ap.add_argument("--start-date", type=str, default="20100101")
    ap.add_argument("--force", action="store_true")
    ap.set_defaults(func=cmd_download_hs300_weight)

    ap = sub.add_parser(
        "merge-hs300-constituents",
        help="Merge external 2010-2015 xlsx + TuShare 2016-2025 semi-annual constituents",
    )
    ap.add_argument("--external", type=str, default="", help="Path to 2010-2015沪深300.xlsx")
    ap.add_argument("--year-start", type=int, default=2010)
    ap.add_argument("--year-end", type=int, default=2025)
    ap.add_argument("--out", type=str, default="")
    ap.set_defaults(func=cmd_merge_hs300_constituents)

    ap = sub.add_parser(
        "export-hs300-constituents",
        help="Semi-annual HS300 constituent pool CSV (2010–2025, TuShare + matrix fallback)",
    )
    ap.add_argument("--year-start", type=int, default=2010)
    ap.add_argument("--year-end", type=int, default=2025)
    ap.add_argument("--out", type=str, default="")
    ap.add_argument(
        "--no-matrix-fallback",
        action="store_true",
        help="TuShare only; early periods may be empty",
    )
    ap.set_defaults(func=cmd_export_hs300_constituents)

    ap = sub.add_parser(
        "export-hs300-monthly-factor-table",
        help="HS300 PIT × calendar months: monthly_factor_panel 2020–2024 (NaN-filled)",
    )
    ap.add_argument(
        "--monthly-panel",
        type=str,
        default=str(_artifacts() / "monthly_factor_panel.parquet"),
    )
    ap.add_argument("--year-start", type=int, default=2020)
    ap.add_argument("--year-end", type=int, default=2024)
    ap.add_argument("--weight", type=str, default="")
    ap.add_argument("--out", type=str, default="")
    ap.add_argument(
        "--no-pit-skeleton",
        action="store_true",
        help="Export only rows present in monthly panel (no HS300 NaN grid)",
    )
    ap.set_defaults(func=cmd_export_hs300_monthly_factor_table)

    ap = sub.add_parser(
        "export-hs300-factor-table",
        help="HS300 PIT × fixed semi-annual periods interactive factor table (NaN-filled)",
    )
    ap.add_argument(
        "--monthly-panel",
        type=str,
        default=str(_artifacts() / "monthly_factor_panel.parquet"),
    )
    ap.add_argument("--year-start", type=int, default=2015)
    ap.add_argument("--year-end", type=int, default=2023)
    ap.add_argument("--window-days", type=int, default=90)
    ap.add_argument("--min-questions", type=int, default=5)
    ap.add_argument("--weight", type=str, default="", help="TuShare index_weight CSV (default: HS300_WEIGHT_DIR)")
    ap.add_argument("--out", type=str, default="")
    ap.add_argument("--out-xlsx", type=str, default="")
    ap.add_argument("--no-wide-sheet", action="store_true", help="Skip factor_c wide sheet in xlsx")
    ap.set_defaults(func=cmd_export_hs300_factor_table)

    ap = sub.add_parser("filter-hs300", help="PIT-filter narrative_gap_panel to HS300 constituents")
    ap.add_argument("--gap", type=str, default="")
    ap.add_argument("--weight", type=str, default="")
    ap.add_argument("--out", type=str, default="")
    ap.set_defaults(func=cmd_filter_hs300)

    ap = sub.add_parser("backtest-narrative", help="Portfolio sort + panel regression on narrative_gap_hs300")
    ap.add_argument("--panel", type=str, default="")
    ap.add_argument(
        "--gap-col",
        type=str,
        default="narrative_gap_interactive",
        help="Gap column to sort/regress on (e.g., gap_abnormal, gap_llm_optimism)",
    )
    ap.add_argument(
        "--ret-col",
        type=str,
        default="ret_fwd_3m_excess",
        help="Dependent variable (default: HS300 excess forward return)",
    )
    ap.add_argument(
        "--no-trade-filter",
        action="store_true",
        help="Disable suspend / limit-up-down filter on formation day",
    )
    ap.set_defaults(func=cmd_backtest_narrative)

    ap = sub.add_parser("labels-to-csv", help="Convert artifacts/labels.jsonl to CSV for Excel / validation")
    ap.add_argument("--in", dest="in_path", type=str, default=str(ARTIFACTS_DIR / "labels.jsonl"))
    ap.add_argument("--out", type=str, default=str(DATA_WORK_DIR / "labeled_1000.csv"))
    ap.set_defaults(func=cmd_labels_to_csv)

    ap = sub.add_parser(
        "export-validation",
        help="Random sample N rows from labeled CSV/JSONL for human audit (adds human_label, notes)",
    )
    ap.add_argument("--from", dest="from_path", type=str, default=str(DATA_WORK_DIR / "labeled_1000.csv"))
    ap.add_argument("--out", type=str, default=str(DATA_WORK_DIR / "validation_100.csv"))
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=RANDOM_SEED)
    ap.add_argument("--pred-col", type=str, default="label")
    ap.set_defaults(func=cmd_export_validation)

    ap = sub.add_parser(
        "score-validation",
        help="Accuracy of pred vs human_label in validation CSV (default pass if >= 0.8)",
    )
    ap.add_argument("--file", type=str, default=str(DATA_WORK_DIR / "validation_100.csv"))
    ap.add_argument("--pred-col", type=str, default="label")
    ap.add_argument("--human-col", type=str, default="human_label")
    ap.add_argument("--threshold", type=float, default=0.8)
    ap.set_defaults(func=cmd_score_validation)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
