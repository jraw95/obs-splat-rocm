# SPDX-License-Identifier: Apache-2.0
"""Bias and FiLM/skip epilogues for the decoder's channels-last BF16 convolutions."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

try:
    from obssplat.models.decoders.film_hopper import film_conv as film_conv
    from obssplat.models.decoders.film_hopper import film_stack as film_stack
except ImportError:  # Triton versions without Gluon im2col descriptors
    film_conv = film_stack = None


def epilogue_reference(
    conv: torch.Tensor, bias: torch.Tensor, operand: torch.Tensor, modulate: bool
) -> torch.Tensor:
    """The eager block operations, including each intermediate BF16 rounding."""
    h = conv + bias.bfloat16()[None, :, None, None]
    if modulate:
        gamma, beta = operand[:, :, None, None].chunk(2, dim=1)
        return (h * (1 + gamma) + beta).relu()
    return operand + h


@triton.jit
def _epilogue(CONV, BIAS, OPERAND, Y, elements, C: tl.constexpr, MODULATE: tl.constexpr, K: tl.constexpr):
    batch = tl.program_id(1).to(tl.int64)
    j = tl.program_id(0).to(tl.int64) * K + tl.arange(0, K)
    ch = (j % C).to(tl.int32)
    address = batch * elements + j
    v = tl.load(CONV + address, j < elements, 0.0).to(tl.float32)
    bias = tl.load(BIAS + ch).to(tl.bfloat16).to(tl.float32)
    v = (v + bias).to(tl.bfloat16).to(tl.float32)
    if MODULATE:
        gamma = tl.load(OPERAND + batch * 2 * C + ch).to(tl.float32)
        beta = tl.load(OPERAND + batch * 2 * C + C + ch).to(tl.float32)
        scale = (1.0 + gamma).to(tl.bfloat16).to(tl.float32)
        v = (v * scale).to(tl.bfloat16).to(tl.float32) + beta
        v = tl.maximum(v, 0.0, tl.PropagateNan.ALL)
    else:
        v += tl.load(OPERAND + address, j < elements, 0.0).to(tl.float32)
    tl.store(Y + address, v, j < elements)


@torch.library.custom_op("obssplat::film_epilogue", mutates_args=(), device_types="cuda")
def film_epilogue(
    conv: torch.Tensor, bias: torch.Tensor, operand: torch.Tensor, modulate: bool
) -> torch.Tensor:
    b, c, h, w = conv.shape
    if not conv.is_contiguous(memory_format=torch.channels_last):
        conv = conv.contiguous(memory_format=torch.channels_last)
    if (
        conv.dtype != torch.bfloat16
        or not conv.is_contiguous(memory_format=torch.channels_last)
        or bias.shape != (c,)
        or bias.dtype != torch.float32
        or bias.device != conv.device
        or operand.shape != ((b, 2 * c) if modulate else conv.shape)
        or operand.dtype != conv.dtype
        or operand.device != conv.device
    ):
        raise ValueError("invalid BF16 convolution epilogue")
    operand = operand.contiguous() if modulate else operand.contiguous(memory_format=torch.channels_last)
    out = torch.empty_like(conv, memory_format=torch.channels_last)
    with torch.cuda.device(conv.device):
        _epilogue[(triton.cdiv(h * w * c, 2048), b)](
            conv, bias.contiguous(), operand, out, h * w * c, c, modulate, 2048
        )
    return out


@film_epilogue.register_fake
def _(conv, bias, operand, modulate):
    return torch.empty_like(conv, memory_format=torch.channels_last)
