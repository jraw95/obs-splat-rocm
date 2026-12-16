# SPDX-License-Identifier: Apache-2.0
"""Convex upsampling of the final RAFT flow, without an expanded FP32 mask."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torchvision.models.optical_flow.raft import upsample_flow
from triton.language.extra import libdevice


def convex_reference(flow: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    with torch.autocast(flow.device.type, enabled=False):
        return upsample_flow(flow, mask.float())


@triton.jit
def _convex(
    F, MASK, OUT, H: tl.constexpr, W: tl.constexpr, FS: tl.constexpr, MS: tl.constexpr, K: tl.constexpr
):
    b = tl.program_id(1)
    k = tl.arange(0, K)
    p = tl.program_id(0) * (K // 64) + k // 64
    y, x = p // W, p % W
    sub = k % 64
    t = tl.arange(0, 16)
    mi = (b * MS[0] + y * MS[2] + x * MS[3] + sub * MS[1])[None, :] + (64 * MS[1] * t)[:, None]
    logits = tl.load(MASK + mi, (t < 9)[:, None] & (p < H * W)[None, :], -float("inf")).to(tl.float32)
    a = libdevice.exp(logits - tl.max(logits, axis=0)[None, :])
    a = tl.div_rn(a, tl.sum(a, axis=0)[None, :])
    iy = y[None, :] + (t // 3 - 1)[:, None]
    ix = x[None, :] + (t % 3 - 1)[:, None]
    valid = (t < 9)[:, None] & (iy >= 0) & (iy < H) & (ix >= 0) & (ix < W)
    base = b * FS[0] + iy * FS[2] + ix * FS[3]
    for c in tl.static_range(2):
        f = tl.load(F + base + c * FS[1], valid, 0.0)
        out = tl.sum(a * (8.0 * f), axis=0)
        j = ((b.to(tl.int64) * 2 + c) * H * 8 + y * 8 + sub // 8) * W * 8 + x * 8 + sub % 8
        tl.store(OUT + j, out, p < H * W)


@torch.library.custom_op("obssplat::raft_convex_flow", mutates_args=(), device_types="cuda")
def convex_flow(flow: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    n, c, h, w = flow.shape
    if (
        c != 2
        or flow.dtype != torch.float32
        or mask.shape != (n, 576, h, w)
        or mask.dtype not in (torch.bfloat16, torch.float32)
        or flow.device != mask.device
    ):
        raise ValueError("invalid convex flow/mask")
    out = flow.new_empty((n, c, h * 8, w * 8))
    with torch.cuda.device(flow.device):
        _convex[(triton.cdiv(h * w, 4), n)](
            flow, mask, out, h, w, flow.stride(), mask.stride(), 256, enable_fp_fusion=False
        )
    return out


@convex_flow.register_fake
def _(flow, mask):
    n, c, h, w = flow.shape
    return flow.new_empty((n, c, h * 8, w * 8))
