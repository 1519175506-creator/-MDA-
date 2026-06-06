from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import inspect

import numpy as np
import torch
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

from interactive_factor.config import (
    DEFAULT_BASE_MODEL,
    ID2LABEL,
    LABEL2ID,
    RANDOM_SEED,
)
from interactive_factor.hf_cache import from_pretrained_prefer_cache
from interactive_factor.devices import device_label, pick_torch_device


class _EpochBannerCallback(TrainerCallback):
    """Print a clear line when each training epoch starts (stderr)."""

    def __init__(self) -> None:
        self._epoch_idx = 0

    def on_epoch_begin(self, args, state, control, **kwargs):
        self._epoch_idx += 1
        total = int(args.num_train_epochs)
        print(
            f"\n[train] ========== epoch {self._epoch_idx}/{total} ==========",
            file=sys.stderr,
            flush=True,
        )


def _resolve_logging_steps(
    n_train: int,
    batch_size: int,
    *,
    logging_steps: int,
) -> int:
    """How often Trainer logs loss (and triggers on_log). logging_steps<=0 => ~15 logs per epoch."""
    if logging_steps > 0:
        return logging_steps
    steps_per_epoch = max(1, math.ceil(n_train / max(batch_size, 1)))
    return max(1, steps_per_epoch // 15)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def run_training(
    labels_jsonl: Path,
    output_dir: Path,
    *,
    base_model: str = DEFAULT_BASE_MODEL,
    max_length: int = 256,
    train_frac: float = 0.8,
    epochs: int = 6,
    batch_size: int = 8,
    lr: float = 2e-4,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    logging_steps: int = 0,
) -> dict[str, float]:
    labels_jsonl = labels_jsonl.expanduser().resolve()
    if not labels_jsonl.is_file():
        raise FileNotFoundError(
            f"找不到标注文件: {labels_jsonl}\n"
            "请先完成弱标注（会生成该路径）:\n"
            "  ifactor sample --n 1000\n"
            "  ifactor label\n"
            "若文件在别处，请使用: ifactor train --labels /你的路径/labels.jsonl"
        )
    rows = _read_jsonl(labels_jsonl)
    texts: list[str] = []
    labels: list[int] = []
    for r in rows:
        lab = r.get("label")
        if lab not in LABEL2ID:
            continue
        q = str(r.get("qsubj", "")).strip()
        if not q:
            continue
        texts.append(q)
        labels.append(LABEL2ID[str(lab)])

    if len(texts) < 32:
        raise RuntimeError(f"Need at least 32 labeled rows for stable training, got {len(texts)}")

    idx = np.arange(len(texts))
    strat = np.array(labels)
    train_idx, val_idx = train_test_split(
        idx,
        test_size=1 - train_frac,
        random_state=RANDOM_SEED,
        stratify=strat,
    )
    train_texts = [texts[i] for i in train_idx]
    train_labels = [labels[i] for i in train_idx]
    val_texts = [texts[i] for i in val_idx]
    val_labels = [labels[i] for i in val_idx]

    tokenizer = from_pretrained_prefer_cache(
        AutoTokenizer,
        base_model,
        trust_remote_code=True,
    )
    model = from_pretrained_prefer_cache(
        AutoModelForSequenceClassification,
        base_model,
        num_labels=len(LABEL2ID),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        trust_remote_code=True,
    )

    peft_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        inference_mode=False,
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        target_modules=["query", "value"],
    )
    model = get_peft_model(model, peft_config)

    def tok(batch: dict[str, list]) -> dict[str, Any]:
        enc = tokenizer(
            batch["text"],
            truncation=True,
            max_length=max_length,
            padding=False,
        )
        enc["labels"] = batch["label"]
        return enc

    ds_tr = Dataset.from_dict({"text": train_texts, "label": train_labels}).map(
        tok,
        batched=True,
        batch_size=256,
        remove_columns=["text", "label"],
        desc="Tokenizing train",
    )
    ds_va = Dataset.from_dict({"text": val_texts, "label": val_labels}).map(
        tok,
        batched=True,
        batch_size=256,
        remove_columns=["text", "label"],
        desc="Tokenizing val",
    )

    collator = DataCollatorWithPadding(tokenizer=tokenizer)

    dev = pick_torch_device()
    use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()
    use_fp16 = dev.type == "cuda" and not use_bf16

    ta_params = set(inspect.signature(TrainingArguments.__init__).parameters)
    log_every = _resolve_logging_steps(len(train_texts), batch_size, logging_steps=logging_steps)

    ta_kwargs: dict[str, Any] = {
        "output_dir": str(output_dir),
        "learning_rate": lr,
        "per_device_train_batch_size": batch_size,
        "per_device_eval_batch_size": batch_size,
        "num_train_epochs": epochs,
        "weight_decay": 0.01,
        "warmup_ratio": 0.06,
        "logging_steps": log_every,
        "logging_first_step": True,
        "log_level": "info",
        "eval_strategy": "epoch",
        "save_strategy": "epoch",
        "save_total_limit": 2,
        "load_best_model_at_end": True,
        "metric_for_best_model": "f1_macro",
        "greater_is_better": True,
        "seed": RANDOM_SEED,
        "fp16": use_fp16,
        "bf16": use_bf16,
        "report_to": [],
    }
    if dev.type == "mps" and "use_mps_device" in ta_params:
        ta_kwargs["use_mps_device"] = True

    training_args = TrainingArguments(**ta_kwargs)

    print(
        f"[train] device={device_label(dev)}  train_rows={len(train_texts)}  "
        f"log_every_n_steps={log_every}  (set --logging-steps to override auto)",
        file=sys.stderr,
        flush=True,
    )

    def compute_metrics(eval_pred):
        logits, lab = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {
            "accuracy": float(accuracy_score(lab, preds)),
            "f1_macro": float(f1_score(lab, preds, average="macro")),
        }

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=ds_tr,
        eval_dataset=ds_va,
        data_collator=collator,
        compute_metrics=compute_metrics,
        callbacks=[_EpochBannerCallback()],
    )
    trainer.train()
    metrics = trainer.evaluate()

    # 验证集：每类 precision / recall / F1
    label_order = list(range(len(LABEL2ID)))
    target_names = [ID2LABEL[i] for i in label_order]
    pred_out = trainer.predict(ds_va)
    logits = pred_out.predictions
    y_pred = np.argmax(logits, axis=-1)
    y_true = pred_out.label_ids
    report_txt = classification_report(
        y_true,
        y_pred,
        labels=label_order,
        target_names=target_names,
        digits=4,
        zero_division=0,
    )
    print("\n[train] 验证集 每类 precision / recall / F1 (support=条数)\n" + report_txt)
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=label_order,
        target_names=target_names,
        output_dict=True,
        zero_division=0,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    meta = {
        "base_model": base_model,
        "label2id": LABEL2ID,
        "max_length": max_length,
        "train_device": device_label(dev),
        "metrics": {k: float(v) if isinstance(v, (float, int)) and not isinstance(v, bool) else v for k, v in metrics.items()},
        "val_per_class_report": report_dict,
    }
    (output_dir / "training_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    return {k: float(v) for k, v in metrics.items() if isinstance(v, (float, int)) and not isinstance(v, bool)}
