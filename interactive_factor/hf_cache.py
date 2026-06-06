"""Prefer loading Hugging Face models from disk cache to avoid SSL errors when infer/train."""

from __future__ import annotations

import os
from typing import Any, TypeVar

T = TypeVar("T")


def _force_online() -> bool:
    return os.environ.get("HF_FORCE_ONLINE", "").lower() in ("1", "true", "yes")


def _local_only_enforced() -> bool:
    return os.environ.get("HF_LOCAL_FILES_ONLY", "").lower() in ("1", "true", "yes")


def from_pretrained_prefer_cache(
    model_cls: type[T],
    model_id: str,
    **kwargs: Any,
) -> T:
    """Try local_files_only=True first (uses ~/.cache/huggingface); on failure contact Hub."""
    if _force_online():
        return model_cls.from_pretrained(model_id, local_files_only=False, **kwargs)
    if _local_only_enforced():
        return model_cls.from_pretrained(model_id, local_files_only=True, **kwargs)
    try:
        return model_cls.from_pretrained(model_id, local_files_only=True, **kwargs)
    except Exception:
        return model_cls.from_pretrained(model_id, local_files_only=False, **kwargs)


def default_hub_cache_dir() -> str:
    return os.environ.get("HF_HUB_CACHE", os.path.expanduser("~/.cache/huggingface/hub"))
