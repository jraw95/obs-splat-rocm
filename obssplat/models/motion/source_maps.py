# SPDX-License-Identifier: Apache-2.0
"""Evaluate indexed motion-head outputs straight into the two-source splat layout."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


def source_reference(payload, directions, indices, dt, valid, basis, vis_basis, clamp):
    # directions is [flow, coeff, vis, importance, consistency, error] for each source.
    _, _, h, w = payload.shape
    yy, xx = torch.meshgrid(
        torch.arange(h, device=dt.device), torch.arange(w, device=dt.device), indexing="ij"
    )
    grid = torch.stack((xx, yy)).float()
    values, positions, weights = [], [], []
    for d in range(2):
        index = indices[:, d]
        flow, coeff, vis, z, con, err = (x.index_select(0, index) for x in directions[6 * d : 6 * d + 6])
        residual = torch.zeros_like(flow)
        for k in range(coeff.shape[-1]):
            residual = residual + basis[:, d, k, None, None, None] * coeff[..., k]
        disp = dt[:, d, None, None, None] * flow + residual
        pos = 4.0 * (grid + disp) + 1.5
        positions.append(pos.flatten(2).transpose(1, 2))
        logit = torch.zeros_like(z)
        for k in range(vis.shape[-1]):
            logit = logit + vis_basis[:, d, k, None, None] * vis[..., k]
        weights.append(
            (logit.sigmoid() * z.clamp(-clamp, clamp).exp() * con * valid[:, d, None, None]).flatten(1)
        )
        values.append(torch.cat((payload.index_select(0, index).float(), err), 1).flatten(2).transpose(1, 2))
    return tuple(torch.stack(v, 1).flatten(0, 1).contiguous() for v in (values, positions, weights))


@triton.jit
def _source(
    P,
    F,
    A,
    V,
    Z,
    C,
    E,
    I,
    DT,
    VALID,
    BASIS,
    VB,
    OUT,
    POS,
    WEIGHT,
    FRAMES: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    CH: tl.constexpr,
    K: tl.constexpr,
    VK: tl.constexpr,
    PS: tl.constexpr,
    FS: tl.constexpr,
    AS: tl.constexpr,
    VS: tl.constexpr,
    ZS: tl.constexpr,
    CS: tl.constexpr,
    ES: tl.constexpr,
    CLAMP: tl.constexpr,
    D: tl.constexpr,
    M: tl.constexpr,
):
    p = tl.program_id(0) * M + tl.arange(0, M)
    s = tl.program_id(1) * 2 + D
    idx = tl.minimum(tl.maximum(tl.load(I + s), 0), FRAMES - 1).to(tl.int64)
    dt = tl.load(DT + s)
    x, y = p % W, p // W
    mask = p < H * W
    i = s.to(tl.int64) * H * W + p
    k = tl.arange(0, triton.next_power_of_2(K))
    basis = tl.load(BASIS + s * K + k, k < K, 0.0)
    ap = (idx * AS[0] + y * AS[2] + x * AS[3])[:, None] + k[None, :] * AS[4]
    for c in tl.static_range(2):
        a = tl.load(A + ap + c * AS[1], mask[:, None] & (k < K)[None, :], 0.0)
        residual = tl.sum(a * basis[None, :], axis=1)
        f = tl.load(F + idx * FS[0] + c * FS[1] + y * FS[2] + x * FS[3], mask, 0.0)
        disp = dt * f + residual
        tl.store(POS + i * 2 + c, 4.0 * ((x if c == 0 else y) + disp) + 1.5, mask)
    v = tl.arange(0, triton.next_power_of_2(VK))
    vp = (idx * VS[0] + y * VS[1] + x * VS[2])[:, None] + v[None, :] * VS[3]
    logits = tl.load(V + vp, mask[:, None] & (v < VK)[None, :], 0.0)
    lg = tl.sum(logits * tl.load(VB + s * VK + v, v < VK, 0.0)[None, :], 1)
    z = tl.load(Z + idx * ZS[0] + y * ZS[1] + x * ZS[2], mask, 0.0)
    con = tl.load(C + idx * CS[0] + y * CS[1] + x * CS[2], mask, 0.0)
    weight = (
        tl.div_rn(1.0, 1.0 + libdevice.exp(-lg))
        * libdevice.exp(tl.minimum(tl.maximum(z, -CLAMP), CLAMP))
        * con
    )
    tl.store(WEIGHT + i, weight * tl.load(VALID + s), mask)
    ch = tl.arange(0, triton.next_power_of_2(CH + 1))
    pp = (idx * PS[0] + y * PS[2] + x * PS[3])[:, None] + ch[None, :] * PS[1]
    v = tl.load(P + pp, mask[:, None] & (ch < CH)[None, :], 0.0).to(tl.float32)
    err = tl.load(E + idx * ES[0] + y * ES[2] + x * ES[3], mask, 0.0)
    tl.store(
        OUT + i[:, None] * (CH + 1) + ch[None, :],
        tl.where(ch[None, :] == CH, err[:, None], v),
        mask[:, None] & (ch <= CH)[None, :],
    )


@torch.library.custom_op("obssplat::source_maps", mutates_args=(), device_types="cuda")
def source_maps(
    payload: torch.Tensor,
    directions: list[torch.Tensor],
    indices: torch.Tensor,
    dt: torch.Tensor,
    valid: torch.Tensor,
    basis: torch.Tensor,
    vis_basis: torch.Tensor,
    clamp: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n, ch, h, w = payload.shape
    m, d = dt.shape
    k, vk = basis.shape[-1], vis_basis.shape[-1]
    shapes = [(n, 2, h, w), (n, 2, h, w, k), (n, h, w, vk), (n, h, w), (n, h, w), (n, 1, h, w)] * 2
    if (
        ch < 1
        or ch >= 64
        or k < 1
        or k > 64
        or vk < 1
        or vk > 64
        or d != 2
        or n == 0
        or indices.shape != dt.shape
        or valid.shape != dt.shape
        or indices.dtype != torch.int64
        or basis.shape != (m, d, k)
        or vis_basis.shape != (m, d, vk)
        or len(directions) != 12
        or any(v.shape != shape for v, shape in zip(directions, shapes, strict=True))
        or any(v.dtype != torch.float32 for v in (*directions, valid, dt, basis, vis_basis))
        or any(v.device != payload.device for v in (*directions, indices, dt, valid, basis, vis_basis))
    ):
        raise ValueError("invalid source maps")
    indices, dt, valid, basis, vis_basis = (x.contiguous() for x in (indices, dt, valid, basis, vis_basis))
    out = dt.new_empty((m * d, h * w, ch + 1))
    pos = dt.new_empty((m * d, h * w, 2))
    weight = dt.new_empty((m * d, h * w))
    with torch.cuda.device(payload.device):
        for side in range(2):
            maps = directions[6 * side : 6 * side + 6]
            _source[(triton.cdiv(h * w, 64), m)](
                payload,
                *maps,
                indices,
                dt,
                valid,
                basis,
                vis_basis,
                out,
                pos,
                weight,
                n,
                h,
                w,
                ch,
                k,
                vk,
                *[v.stride() for v in (payload, *maps)],
                clamp,
                side,
                64,
                enable_fp_fusion=False,
            )
    return out, pos, weight


@source_maps.register_fake
def _(payload, directions, indices, dt, valid, basis, vis_basis, clamp):
    _, ch, h, w = payload.shape
    n = dt.numel()
    return dt.new_empty((n, h * w, ch + 1)), dt.new_empty((n, h * w, 2)), dt.new_empty((n, h * w))
