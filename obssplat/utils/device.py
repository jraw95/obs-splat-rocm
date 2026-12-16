# SPDX-License-Identifier: Apache-2.0
"""Device helpers separating NVIDIA-specific (Gluon/TMA/cp.async) dispatch from portable GPU Triton paths."""

from __future__ import annotations

import torch


def is_rocm(device: torch.device | str | int | None = None) -> bool:
    """True when running on AMD ROCm/HIP (and ``device``, if given, is a CUDA/HIP device)."""
    if getattr(torch.version, "hip", None) is None:
        return False
    if device is None:
        return True
    if isinstance(device, int):
        return True
    dev = torch.device(device)
    return dev.type == "cuda"


def nvidia_capability(device: torch.device | str | int | None = None) -> tuple[int, int] | None:
    """CUDA compute capability on NVIDIA GPUs, or ``None`` on AMD ROCm.

    AMD RDNA 4 (e.g. ``gfx1201`` / Radeon AI PRO R9700) reports capability ``(12, 0)``,
    which collides with NVIDIA Blackwell ``sm_120``. Use this helper before dispatching
    NVIDIA-only Gluon / TMA / ``cp.async`` kernels.
    """
    if is_rocm(device):
        return None
    return torch.cuda.get_device_capability(device)


def is_modern_gpu(device: torch.device | str | int | None = None) -> bool:
    """True on AMD ROCm or NVIDIA Ampere/Ada/Hopper/Blackwell for portable Triton fast paths."""
    if is_rocm(device):
        return True
    return torch.cuda.get_device_capability(device) in ((8, 0), (8, 6), (8, 9), (9, 0), (12, 0))
