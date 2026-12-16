# SPDX-License-Identifier: Apache-2.0
"""Pack a strided FP32 render into interleaved uint8 RGB for video output."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from obssplat.utils.device import is_modern_gpu

# Use pageable memory for very large tiled groups rather than pinning GiBs.
MAX_PINNED_BYTES = 128 << 20


def device_rgb8_reference(x: torch.Tensor) -> torch.Tensor:
    from obssplat.api import quantize

    return quantize(x).permute(0, 2, 3, 1).contiguous()


def rgb8_reference(x: torch.Tensor) -> torch.Tensor:
    return device_rgb8_reference(x).cpu()


@triton.jit
def _pack(
    X,
    Y,
    H: tl.constexpr,
    W: tl.constexpr,
    SN: tl.constexpr,
    SC: tl.constexpr,
    SH: tl.constexpr,
    SW: tl.constexpr,
    M: tl.constexpr,
):
    blocks: tl.constexpr = tl.cdiv(H * W * 3, M)
    tile = tl.program_id(0) % blocks
    b = (tl.program_id(0) // blocks).to(tl.int64)
    i = tile * M + tl.arange(0, M)
    if H * W * 3 > 2147483647 - M or (H - 1) * SH + (W - 1) * SW + 2 * SC > 2147483647:
        i = tile.to(tl.int64) * M + tl.arange(0, M)
    px = i // 3
    offset = px // W * SH + px % W * SW + i % 3 * SC
    v = tl.load(X + b * SN + offset, i < 3 * H * W, 0.0)
    v = tl.maximum(0.0, tl.minimum(v, 1.0, tl.PropagateNan.ALL))
    byte = tl.floor(v * 255.0 + 0.5).to(tl.uint8)
    tl.store(Y + b * (3 * H * W) + i, byte, i < 3 * H * W)


def _packed(x: torch.Tensor, direct: bool) -> torch.Tensor:
    n, c, h, w = x.shape
    if c != 3 or x.dtype != torch.float32:
        raise ValueError("expected a batch of FP32 RGB renders")
    shape = (n, h, w, 3)
    with torch.cuda.device(x.device):
        if direct:
            out = torch.empty(shape, device="cpu", dtype=torch.uint8, pin_memory=True)
        else:
            out = x.new_empty(shape, dtype=torch.uint8)
        if n and h and w:
            _pack[(triton.cdiv(3 * h * w, 512) * n,)](x, out, h, w, *x.stride(), 512, enable_fp_fusion=False)
            if direct:
                torch.cuda.current_stream(x.device).synchronize()
    return out


@torch.library.custom_op("obssplat::device_rgb8", mutates_args=(), device_types="cuda")
def device_rgb8(x: torch.Tensor) -> torch.Tensor:
    """Pack into contiguous NHWC bytes on the producing CUDA stream."""
    return _packed(x, direct=False)


@device_rgb8.register_fake
def _(x):
    n, _, h, w = x.shape
    return x.new_empty((n, h, w, 3), dtype=torch.uint8)


def _pinned_copy(packed: torch.Tensor) -> torch.Tensor:
    # A distinct allocation per output. The pinned allocator can recycle it
    # only once the consumer has dropped the last view, including NumPy views.
    host = torch.empty_like(packed, device="cpu", pin_memory=True)
    return host.copy_(packed, non_blocking=True)


def enqueue_rgb8(x: torch.Tensor, stream: torch.cuda.Stream) -> tuple[torch.Tensor, torch.cuda.Event]:
    """Schedule a bulk transfer. Wait on the returned event before reading the result."""
    packed = device_rgb8(x)
    stream.wait_stream(torch.cuda.current_stream(x.device))
    with torch.cuda.stream(stream):
        # The allocator must not reuse the source until the DMA completes,
        # even if iteration is abandoned with a transfer still in flight.
        packed.record_stream(stream)
        host = _pinned_copy(packed)
        return host, stream.record_event()


@torch.library.custom_op("obssplat::host_rgb8", mutates_args=(), device_types="cuda")
def host_rgb8(x: torch.Tensor) -> torch.Tensor:
    """Return ready-to-read, contiguous host NHWC bytes without an intermediate FP32 image."""
    # Grace-Hopper's coherent link supports direct writes to mapped memory.
    if "GH200" in torch.cuda.get_device_name(x.device):
        return _packed(x, direct=True)
    out = _packed(x, direct=False)
    if (
        is_modern_gpu(x.device)
        and out.numel() <= MAX_PINNED_BYTES
    ):
        host = _pinned_copy(out)
        torch.cuda.current_stream(x.device).synchronize()
        return host
    return out.cpu()


@host_rgb8.register_fake
def _(x):
    n, _, h, w = x.shape
    return torch.empty((n, h, w, 3), device="cpu", dtype=torch.uint8)
