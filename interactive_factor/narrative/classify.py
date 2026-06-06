"""Batch text classification with trained LoRA (same label space as infer)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from interactive_factor.config import ID2LABEL, LABEL2ID
from interactive_factor.infer import _load_model


def classify_texts_factor_c(
    texts: list[str],
    model_dir: Path,
    *,
    batch_size: int = 32,
    _model_bundle: tuple[Any, Any, dict] | None = None,
) -> np.ndarray:
    """Return factor_c-style score per text: mean P(基本面) - mean P(投机) after softmax."""
    if not texts:
        return np.array([], dtype=np.float64)
    if _model_bundle is None:
        model, tokenizer, meta = _load_model(model_dir.resolve())
    else:
        model, tokenizer, meta = _model_bundle
    device = torch.device(meta["device"])
    max_length = int(meta["max_length"])
    fid = int(LABEL2ID["基本面"])
    sid = int(LABEL2ID["投机"])
    scores: list[float] = []
    model.eval()
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        enc = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            if device.type == "mps":
                with torch.autocast(device_type="mps", dtype=torch.float16):
                    logits = model(**enc, return_dict=True).logits
            elif device.type == "cuda":
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    logits = model(**enc, return_dict=True).logits
            else:
                logits = model(**enc, return_dict=True).logits
        probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
        for p in probs:
            scores.append(float(p[fid] - p[sid]))
    return np.array(scores, dtype=np.float64)
