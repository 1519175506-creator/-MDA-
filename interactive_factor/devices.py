"""Pick compute device: NVIDIA CUDA, Apple MPS, or CPU."""

from __future__ import annotations

import torch


def pick_torch_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def device_label(dev: torch.device) -> str:
    if dev.type == "cuda":
        return "cuda"
    if dev.type == "mps":
        return "mps (Apple Silicon)"
    return "cpu"
