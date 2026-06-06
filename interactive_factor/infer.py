from __future__ import annotations

import json
import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from interactive_factor.config import DATA_DIR, ID2LABEL, LABEL2ID, SSE_DATA_DIR
from interactive_factor.data_io import (
    discover_sse_csv_files,
    discover_xlsx_files,
    iter_clean_rows_from_sse_csv,
    iter_clean_rows_from_xlsx,
)
from interactive_factor.devices import pick_torch_device
from interactive_factor.crawl.targets import read_codes_file
from interactive_factor.exchange import (
    interactive_exchange,
    load_hs300_sse_scodes,
    scode_from_sse_csv_path,
    sse_csv_paths_for_scodes,
)
from interactive_factor.hf_cache import from_pretrained_prefer_cache
from interactive_factor.infer_checkpoint import (
    append_predictions_parquet,
    merge_shards_to_parquet,
    quarantine_corrupt_parquet,
    read_completed_scodes,
    read_completed_scodes_from_shards,
    row_count_parquet,
    sse_shard_dir,
    write_scode_shard,
)
from interactive_factor.scode import normalize_scode

InferSource = Literal["szse", "sse"]
ExchangeScope = Literal["", "hs300_sh"]


def _force_hub_online() -> bool:
    return os.environ.get("HF_FORCE_ONLINE", "").lower() in ("1", "true", "yes")


@contextmanager
def _hub_offline_for_infer_run() -> Iterator[None]:
    """Block Hub HTTP for the whole infer run.

    PEFT's `load_peft_weights` reads `huggingface_hub.constants.HF_HUB_OFFLINE`, which is
    normally fixed at import time. Only setting os.environ is not enough; we must patch
    the module global so `file_exists()` / httpx are not used when adapter files are resolved.
    """
    if _force_hub_online():
        yield
        return
    import huggingface_hub.constants as hf_hub_constants

    prev_env = os.environ.get("HF_HUB_OFFLINE")
    os.environ["HF_HUB_OFFLINE"] = "1"
    prev_const = hf_hub_constants.HF_HUB_OFFLINE
    hf_hub_constants.HF_HUB_OFFLINE = True
    try:
        yield
    finally:
        hf_hub_constants.HF_HUB_OFFLINE = prev_const
        if prev_env is None:
            os.environ.pop("HF_HUB_OFFLINE", None)
        else:
            os.environ["HF_HUB_OFFLINE"] = prev_env


def _load_model(model_dir: Path) -> tuple[Any, Any, dict[str, Any]]:
    """Load LoRA adapter + tokenizer; default offline (local HF cache only)."""
    with _hub_offline_for_infer_run():
        return _load_model_impl(model_dir)


def _load_model_impl(model_dir: Path) -> tuple[Any, Any, dict[str, Any]]:
    model_dir = model_dir.resolve()
    meta_path = model_dir / "training_meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        base_model = meta["base_model"]
        max_length = int(meta.get("max_length", 256))
    else:
        from interactive_factor.config import DEFAULT_BASE_MODEL

        base_model = DEFAULT_BASE_MODEL
        max_length = 256

    try:
        tokenizer = AutoTokenizer.from_pretrained(
            str(model_dir), trust_remote_code=True, local_files_only=True
        )
    except OSError:
        tokenizer = from_pretrained_prefer_cache(
            AutoTokenizer, base_model, trust_remote_code=True
        )
    base = from_pretrained_prefer_cache(
        AutoModelForSequenceClassification,
        base_model,
        num_labels=len(LABEL2ID),
        id2label={int(k): v for k, v in ID2LABEL.items()},
        label2id=LABEL2ID,
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(
        base,
        str(model_dir),
        local_files_only=True,
    )
    model.eval()
    device = pick_torch_device()
    model.to(device)
    meta = {"base_model": base_model, "max_length": max_length, "device": str(device)}
    return model, tokenizer, meta


def _softmax_np(logits: np.ndarray) -> np.ndarray:
    m = logits.max(axis=-1, keepdims=True)
    x = np.exp(logits - m)
    return x / x.sum(axis=-1, keepdims=True)


def _default_data_dir(source: InferSource) -> Path:
    return SSE_DATA_DIR if source == "sse" else DATA_DIR


def _resolve_source_files(
    source: InferSource,
    root: Path,
    *,
    max_files: int | None,
    smallest_first: bool,
    exchange_scope: ExchangeScope,
    codes_file: Path | None = None,
) -> list[Path]:
    if source == "szse":
        files = discover_xlsx_files(root, sort_by_size=smallest_first)
    else:
        if codes_file is not None:
            scodes = set(read_codes_file(codes_file))
            files = sse_csv_paths_for_scodes(scodes, root)
        elif exchange_scope == "hs300_sh":
            scodes = load_hs300_sse_scodes()
            files = sse_csv_paths_for_scodes(scodes, root)
        else:
            files = discover_sse_csv_files(root, sort_by_size=smallest_first)
    if smallest_first and source == "szse":
        files = sorted(files, key=lambda p: p.stat().st_size)
    return files


def _iter_corpus_rows(
    source: InferSource,
    path: Path,
    root: Path,
) -> Iterator[dict[str, Any]]:
    if source == "szse":
        yield from iter_clean_rows_from_xlsx(path, root)
        return
    yield from iter_clean_rows_from_sse_csv(path, root)


def _hs300_sse_allowed() -> set[str]:
    return load_hs300_sse_scodes()


def _meta_row_from_clean(row: dict[str, Any], source: InferSource) -> dict[str, Any]:
    exchange = row.get("exchange") or ("SSE" if source == "sse" else "SZSE")
    return {
        "sample_id": row["sample_id"],
        "scode": row["scode"],
        "qtm": pd.Timestamp(row["qtm"]),
        "qsubj": str(row["qsubj"]),
        "source_relpath": row["source_relpath"],
        "excel_row": int(row["excel_row"]),
        "exchange": exchange,
    }


def infer_corpus_to_parquet(
    model_dir: Path,
    out_parquet: Path,
    *,
    data_dir: Path | None = None,
    source: InferSource = "szse",
    exchange_scope: ExchangeScope = "",
    codes_file: Path | None = None,
    batch_size: int = 32,
    flush_every: int = 4096,
    max_files: int | None = None,
    smallest_first: bool = False,
    resume: bool = False,
) -> Path:
    """Stream cleaned rows from SZSE xlsx or SSE csv, write predictions Parquet."""
    model, tokenizer, meta = _load_model(model_dir)
    device = torch.device(meta["device"])
    max_length = int(meta["max_length"])

    out_parquet = out_parquet.resolve()
    out_parquet.parent.mkdir(parents=True, exist_ok=True)

    use_sse_shards = resume and source == "sse"
    shard_dir = sse_shard_dir(out_parquet) if use_sse_shards else None

    completed_scodes: set[str] = set()
    if resume:
        quarantine_corrupt_parquet(out_parquet)
        if use_sse_shards and shard_dir is not None:
            completed_scodes = read_completed_scodes_from_shards(shard_dir)
            if not completed_scodes and out_parquet.is_file():
                completed_scodes = read_completed_scodes(out_parquet)
            n_shards = len(list(shard_dir.glob("*.parquet"))) if shard_dir.is_dir() else 0
            print(
                f"[resume] {len(completed_scodes)} scodes done ({n_shards} shards in {shard_dir.name}/)",
                file=sys.stderr,
            )
        else:
            completed_scodes = read_completed_scodes(out_parquet)
            n_rows = row_count_parquet(out_parquet)
            print(
                f"[resume] {len(completed_scodes)} scodes, {n_rows} rows in {out_parquet.name}",
                file=sys.stderr,
            )

    use_append_flush = resume and not use_sse_shards
    current_sse_scode: str | None = None
    writer: pq.ParquetWriter | None = None
    buffer: list[dict[str, Any]] = []

    def flush(*, sse_scode: str | None = None) -> None:
        nonlocal writer, buffer, current_sse_scode
        if not buffer:
            return
        if use_sse_shards and shard_dir is not None:
            sc = normalize_scode(sse_scode or current_sse_scode or buffer[0].get("scode"))
            if sc:
                write_scode_shard(shard_dir, sc, buffer)
                completed_scodes.add(sc)
            buffer.clear()
            return
        if use_append_flush:
            append_predictions_parquet(out_parquet, buffer)
            for row in buffer:
                sc = normalize_scode(row.get("scode"))
                if sc:
                    completed_scodes.add(sc)
            buffer.clear()
            return
        df = pd.DataFrame(buffer)
        table = pa.Table.from_pandas(df, preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(str(out_parquet), table.schema)
        writer.write_table(table)
        buffer.clear()

    texts: list[str] = []
    meta_rows: list[dict[str, Any]] = []

    root = (data_dir or _default_data_dir(source)).resolve()

    def run_batch() -> None:
        nonlocal texts, meta_rows
        if not texts:
            return
        enc = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            if device.type == "cuda":
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    logits = model(**enc, return_dict=True).logits
            elif device.type == "mps":
                with torch.autocast(device_type="mps", dtype=torch.float16):
                    logits = model(**enc, return_dict=True).logits
            else:
                logits = model(**enc, return_dict=True).logits
        probs = _softmax_np(logits.float().cpu().numpy())
        pred = probs.argmax(axis=-1)
        for i, mr in enumerate(meta_rows):
            row = {
                **mr,
                "pred_id": int(pred[i]),
                "pred_label": ID2LABEL[int(pred[i])],
            }
            for j in range(probs.shape[1]):
                row[f"prob_{j}"] = float(probs[i, j])
            buffer.append(row)
        texts.clear()
        meta_rows.clear()
        if len(buffer) >= flush_every:
            flush()

    files = _resolve_source_files(
        source,
        root,
        max_files=max_files,
        smallest_first=smallest_first,
        exchange_scope=exchange_scope,
        codes_file=codes_file,
    )
    hs300_sse: set[str] | None = None
    if source == "sse" and exchange_scope == "hs300_sh" and codes_file is None:
        hs300_sse = _hs300_sse_allowed()
    codes_file_scodes: set[str] | None = None
    if source == "sse" and codes_file is not None:
        codes_file_scodes = set(read_codes_file(codes_file))

    if resume and source == "sse":
        before = len(files)
        files = [f for f in files if scode_from_sse_csv_path(f) not in completed_scodes]
        skipped = before - len(files)
        if skipped:
            print(f"[resume] skip {skipped}/{before} SSE csv (scode already in output)", file=sys.stderr)

    if max_files is not None:
        files = files[: max(0, int(max_files))]

    def row_ok(row: dict[str, Any]) -> bool:
        scode = str(row.get("scode", ""))
        sc = normalize_scode(scode)
        if resume and sc and sc in completed_scodes:
            return False
        route = interactive_exchange(scode)
        if source == "szse":
            return route == "SZSE"
        if route != "SSE":
            return False
        if hs300_sse is not None:
            return sc in hs300_sse if sc else False
        if codes_file_scodes is not None:
            return sc in codes_file_scodes if sc else False
        return True

    checkpoint_per_file = use_sse_shards or (resume and source == "sse")

    desc = "sse files" if source == "sse" else "files"
    pbar = tqdm(files, desc=desc)
    for path in pbar:
        pbar.set_postfix_str(path.name[:48], refresh=True)
        if use_sse_shards:
            current_sse_scode = scode_from_sse_csv_path(path)
        for row in _iter_corpus_rows(source, path, root):
            if not row_ok(row):
                continue
            texts.append(str(row["qsubj"]))
            meta_rows.append(_meta_row_from_clean(row, source))
            if len(texts) >= batch_size:
                run_batch()
        run_batch()
        if checkpoint_per_file:
            flush(sse_scode=scode_from_sse_csv_path(path) if use_sse_shards else None)
            sc = scode_from_sse_csv_path(path)
            if sc:
                completed_scodes.add(sc)

    flush()
    if writer is not None:
        writer.close()
    if use_sse_shards and shard_dir is not None:
        n = merge_shards_to_parquet(shard_dir, out_parquet)
        print(f"[resume] merged {n} rows from {shard_dir.name}/ -> {out_parquet.name}", file=sys.stderr)
    return out_parquet
