"""Learned continuous scale head for s > 4.

The core grid is ×4. For an output scale s > 4 the ×4 frame is resized bicubically to s and a
light local-implicit head (LIIF-style) adds a residual: each output pixel takes the decoder
feature of its nearest LR token (after a 1×1 projection), its offset from that token's centre
(in LR px, ∈ [−½, ½]²) and the cell size 1/s, through a small MLP. The last layer starts at zero,
so the head starts as the bicubic resize. Continuous in s: trained at ×8, usable at ×6 or ×12.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

# CPU implementation of the per-pixel MLP (process-wide runtime choice): "reference" (PyTorch) or
# "native" (the fused C++ kernel ``obssplat::scale_head_mlp`` of ``obssplat.cpu``, same function)
# "native_bf16" uses the fused MLP only when the hidden weight is packed.
CPU_IMPLS = ("reference", "native", "native_bf16")
_cpu_impl = "reference"


def set_cpu_impl(name: str) -> None:
    global _cpu_impl
    if name not in CPU_IMPLS:
        raise ValueError(f"CPU scale head must be one of {CPU_IMPLS}, got {name!r}")
    _cpu_impl = name


class ScaleHead(nn.Module):
    # CPU inference: the hidden linear's BF16 packing (``obssplat.cpu.modules.use_bf16_scale_head``; derived from
    # the parameters only, not in the state dict): the native kernel then runs that layer in BF16
    bf16_w1: torch.Tensor | None = None

    def __init__(self, feat_ch: int, hidden: int = 64):
        super().__init__()
        self.proj = nn.Conv2d(feat_ch, hidden, 1)
        self.pos = nn.Linear(3, hidden)  # (δx, δy, cell)
        self.mlp = nn.Sequential(nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 3))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, features: torch.Tensor, core: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        """``features [N, C, H, W]`` (LR token grid), ``core [N, 3, 4H, 4W]`` (the ×4 frame, FP32),
        ``size`` = (sH, sW) → ``[N, 3, sH, sW]`` FP32."""
        h, w = features.shape[-2:]
        out_h, out_w = size
        if _cpu_impl == "native" and self._native(features) and core.dim() == 4:
            from obssplat.cpu import ops

            up = ops.upsample_bicubic(core.float(), out_h, out_w)  # one native pass per direction (FP32)
        else:
            up = F.interpolate(core.float(), size=size, mode="bicubic", align_corners=False)
        fast = (
            not torch.is_grad_enabled()
            and features.is_cuda
            and features.dtype == core.dtype == torch.float32
            and not torch.is_autocast_enabled("cuda")
            and self.proj.out_channels == 64
            and self.proj.weight.dtype == torch.float32
            and features.shape[0] > 0
        )
        if fast:
            f = F.linear(features.permute(0, 2, 3, 1), self.proj.weight[:, :, 0, 0], self.proj.bias).permute(
                0, 3, 1, 2
            )
            params = (
                self.pos.weight,
                self.pos.bias,
                self.mlp[1].weight,
                self.mlp[1].bias,
                self.mlp[3].weight,
                self.mlp[3].bias,
            )
            from obssplat.utils.device import nvidia_capability

            if (
                size == (8 * h, 8 * w)
                and max(h, w) <= 8192
                and nvidia_capability(f.device) in ((8, 0), (8, 6), (8, 9), (9, 0), (12, 0))
            ):
                try:
                    from obssplat.models.decoders.affine_scale import affine_scale8
                except (ImportError, AttributeError):  # Triton versions without Gluon
                    pass
                else:
                    return affine_scale8(f, up, *params)
        # continuous LR coordinate of each output pixel centre (pixel-centre convention)
        ys = (torch.arange(out_h, device=core.device, dtype=torch.float32) + 0.5) * h / out_h - 0.5
        xs = (torch.arange(out_w, device=core.device, dtype=torch.float32) + 0.5) * w / out_w - 0.5
        if fast:
            from obssplat.models.decoders.implicit_scale import implicit_scale

            return implicit_scale(f, up, ys, xs, *params)
        iy, ix = ys.round().clamp(0, h - 1), xs.round().clamp(0, w - 1)
        dy, dx = ys - iy, xs - ix
        if self._native(features):
            from obssplat.cpu import ops

            f = self.proj(features).permute(0, 2, 3, 1).contiguous()  # [N, H, W, hidden]
            lin1, lin2 = self.mlp[1], self.mlp[3]
            if (
                self.bf16_w1 is not None
            ):  # the hidden layer in BF16 (FP32 accumulation), as under BF16 autocast
                return ops.scale_head_mlp_bf16(
                    f, iy.long(), ix.long(), dy, dx, h / out_h, self.pos.weight, self.pos.bias,
                    self.bf16_w1, lin1.bias, lin2.weight, lin2.bias, up,
                )  # fmt: skip
            return ops.scale_head_mlp(
                f, iy.long(), ix.long(), dy, dx, h / out_h, self.pos.weight, self.pos.bias,
                lin1.weight, lin1.bias, lin2.weight, lin2.bias, up,
            )  # fmt: skip
        cell = torch.full((out_h, out_w), h / out_h, device=core.device)
        rel = torch.stack([dx[None, :].expand(out_h, -1), dy[:, None].expand(-1, out_w), cell], dim=-1)
        f = self.proj(features)  # [N, hidden, H, W]
        f = f[:, :, iy.long()][:, :, :, ix.long()]  # nearest token per output pixel [N, hidden, sH, sW]
        hidden = f.permute(0, 2, 3, 1) + self.pos(rel.to(f.dtype))
        return up + self.mlp(hidden).permute(0, 3, 1, 2).float()

    def _native(self, features: torch.Tensor) -> bool:
        """The fused CPU kernel applies: CPU FP32 inference with the standard hidden width 64."""
        return (
            (_cpu_impl == "native" or (_cpu_impl == "native_bf16" and self.bf16_w1 is not None))
            and features.device.type == "cpu"
            and features.dtype == torch.float32
            and self.proj.weight.dtype == torch.float32
            and not torch.is_grad_enabled()
            and self.proj.out_channels == 64
            and self.mlp[1].in_features == 64
            and self.mlp[1].out_features == 64
            and self.mlp[3].out_features == 3
        )
