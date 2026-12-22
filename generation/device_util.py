"""Shared device helpers for CPU / CUDA training."""
from __future__ import annotations

import torch


def resolve_device(name: str = "auto") -> torch.device:
    if name in (None, "", "auto"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
    return device


def move_batch(data, device: torch.device):
    return tuple(tensor.to(device) for tensor in data)


def device_report(device: torch.device) -> dict:
    info = {"device": str(device), "cuda_available": torch.cuda.is_available()}
    if device.type == "cuda":
        info.update(
            name=torch.cuda.get_device_name(device),
            capability=list(torch.cuda.get_device_capability(device)),
            memory_total_mb=round(torch.cuda.get_device_properties(device).total_memory / 1e6, 1),
        )
    return info
