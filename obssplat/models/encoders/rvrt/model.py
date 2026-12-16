"""RVRT encoder (Liang et al. 2022), width-parameterised, flows given from outside.

The recurrence: two rounds of backward + forward propagation over clips of two frames, with guided
deformable attention for alignment. Differences from the published model: no SpyNet (RAFT flows are
passed in), no upsampler (the output is a feature map, ``conv_before_upsampler`` maps to
``out_channels``), IART-style implicit alignment of the features fed to the offset network, and the
tanh approximation of GELU.

``RVRTEncoder`` is the ObsSplat-facing wrapper: frames ``[B, T, 3, H, W]`` in [0, 1] and
``ClipFlows`` → features ``[B, T, C, H, W]``.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from obssplat.utils.device import is_modern_gpu, nvidia_capability

from obssplat.models.encoders.iart_align import ImplicitWarp
from obssplat.models.encoders.rvrt.deform_attn import cpu_impl as deform_attn_impl
from obssplat.models.encoders.rvrt.deform_attn import deform_attn, deform_attn_triton
from obssplat.models.encoders.rvrt.layers import Mlp, RSTBWithInputConv, flow_warp
from obssplat.models.flow.raft import ClipFlows

_plane_conv = None
if deform_attn_triton is not None:
    try:
        from obssplat.models.encoders.rvrt.branch_hopper import convolve as _plane_conv
    except ImportError:  # Triton without Hopper im2col descriptors
        pass

    from obssplat.models.encoders.rvrt.branch_flows import branch_flows
    from obssplat.models.encoders.rvrt.guided_sample import guided_alignment
    from obssplat.models.encoders.rvrt.shallow_input import shallow_input


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
MODULES = ("backward_1", "forward_1", "backward_2", "forward_2")
_batched_inputs = False
_iart_pair = None


def _use_planes(x: torch.Tensor, cfg: RVRTConfig) -> bool:
    return (
        _batched_inputs
        and _plane_conv is not None
        and _iart_pair is not None
        and cfg.align == "iart"
        and cfg.dim == 128
        and cfg.iart_heads == 4
        and cfg.clip == 2
        and x.is_cuda
        and (
            (capability := nvidia_capability(x.device)) is not None
            and (capability[0] == 9 or capability in ((8, 0), (8, 6), (8, 9), (12, 0)))
        )
        and x.dtype in (torch.float32, torch.bfloat16)
        and not torch.is_grad_enabled()
        and torch.is_autocast_enabled("cuda")
        and torch.get_autocast_dtype("cuda") == torch.bfloat16
    )


# Each plane orders frame pairs for its next alignment; reconstruction uses chronological order.
_REVERSED_PLANES = sum(int(name.startswith("backward")) << i for i, name in enumerate(MODULES))


def _copy_clip(dst: torch.Tensor, src: torch.Tensor, flip: bool) -> None:
    if flip:
        for j in range(src.shape[1]):
            dst[:, j].copy_(src[:, -1 - j])
    else:
        dst.copy_(src)


def set_paired_warps(on: bool) -> None:
    """Use the shared-projection IART kernel for supported CUDA inference shapes."""
    global _iart_pair
    if on:
        from obssplat.models.encoders.iart_triton import iart_pair

        _iart_pair = iart_pair
    else:
        _iart_pair = None


# CPU inference with batched inputs: each clip step convolves its own frames of the other branches' features
# (the same values; no stacked copies of the branches)
_per_clip_inputs = True


# CPU inference: the guided deformable attention's query / key / value projections returned in BF16 (as under the
# released model's BF16 autocast, whose deformable attention converts them to FP32) and read as such by
# obssplat::deform_attn_flow_nhwc (process-wide runtime choice; off by default)
_bf16_attention_operands = False


def set_bf16_attention_operands(on: bool) -> None:
    global _bf16_attention_operands
    _bf16_attention_operands = bool(on)


def set_batched_inputs(on: bool) -> None:
    """Propagation: the backbone input conv over the non-recurrent inputs for all clips at once
    (the same function up to the rounding of the split conv; off by default)."""
    global _batched_inputs
    _batched_inputs = bool(on)


@dataclass(frozen=True)
class RVRTConfig:
    dim: int = 90
    num_blocks: tuple[int, int, int] = (2, 4, 2)  # feat_extract, propagation backbones, reconstruction
    depths: tuple[int, int, int] = (2, 2, 2)
    heads: int = 6  # window attention
    window: tuple[int, int, int] = (2, 8, 8)
    mlp_ratio: float = 2.0
    gda_heads: int = 12  # guided deformable attention (on 2·dim projected channels)
    gda_groups: int = 12
    gda_window: tuple[int, int] = (3, 3)
    clip: int = 2
    max_residue: float = 10.0
    out_channels: int = 64
    gelu: str = "tanh"
    relpos: str = "per_head"  # "v3_shared": one bias shared by all heads
    align: str = "warp"  # features fed to the offset network: "warp" (bilinear, RVRT) or "iart" (implicit)
    iart_heads: int = 3


# ObsSplat's encoder: width 128, head dim 32, IART alignment
RVRT128_IART = RVRTConfig(dim=128, heads=4, gda_heads=8, gda_groups=16, align="iart", iart_heads=4)


class GuidedDeformAttn(nn.Module):
    """RVRT's guided deformable attention: flow-guided offsets + deformable attention over the clip."""

    # CPU inference: the IART-aligned features handed to the offset network in BF16 (set at setup when its first
    # convolution is a BF16 convolution; not in the state dict)
    native_bf16_warped = False
    x86_offsets: tuple[torch.Tensor, ...] | None = None

    def __init__(self, cfg: RVRTConfig):
        super().__init__()
        dim, clip = cfg.dim, cfg.clip
        taps = cfg.gda_window[0] * cfg.gda_window[1]
        self.cfg = cfg
        layers: list[nn.Module] = [nn.Conv2d(dim * (1 + clip) + clip * 2, 64, 1), nn.LeakyReLU(0.1)]
        for _ in range(4):
            layers += [nn.Conv2d(64, 64, 3, padding=1), nn.LeakyReLU(0.1)]
        layers.append(nn.Conv2d(64, clip * cfg.gda_groups * taps * 2, 1))
        self.conv_offset = nn.Sequential(*layers)
        nn.init.zeros_(self.conv_offset[-1].weight)
        nn.init.zeros_(self.conv_offset[-1].bias)
        self.proj_q = nn.Linear(dim, 2 * dim)
        self.proj_k = nn.Linear(dim, 2 * dim)
        self.proj_v = nn.Linear(dim, 2 * dim)
        self.proj = nn.Linear(2 * dim, dim)
        self.mlp = Mlp(dim, 2 * dim, dim, gelu=cfg.gelu)
        if cfg.align not in ("warp", "iart"):
            raise ValueError(f"align must be 'warp' or 'iart', got {cfg.align!r}")
        self.implicit = ImplicitWarp(dim, cfg.iart_heads) if cfg.align == "iart" else None

    def align(self, feat: torch.Tensor, target: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
        """``feat`` (``[n, clip, h, w, C]``) aligned frame by frame to ``target`` along ``flow``."""
        if self.implicit is None:
            return flow_warp(feat.flatten(0, 1), flow.flatten(0, 1)).view_as(feat).to(feat.dtype)
        # CPU inference (native_bf16_warped): the aligned features only feed the offset network's first BF16
        # convolution, which rounds them to BF16 anyway: handed over in BF16 (the same values)
        bf16 = self.native_bf16_warped
        out = self.implicit(feat.flatten(0, 1), target.flatten(0, 1), flow.flatten(0, 1), bf16_out=bf16)
        return out.view(*feat.shape[:-1], out.shape[-1])

    def offset_inputs_reference(
        self, feat: torch.Tensor, target: torch.Tensor, flow1: torch.Tensor, flow2: torch.Tensor
    ) -> torch.Tensor:
        """Inputs of the offset convolution, using unfactored PyTorch source alignments."""
        first = self.align(feat, target, flow1)
        second = self.align(feat.flip(1), target, flow2)
        return torch.cat([target, first, second, flow1.to(target.dtype), flow2.to(target.dtype)], dim=-1)

    def offset_inputs(
        self, feat: torch.Tensor, target: torch.Tensor, flow1: torch.Tensor, flow2: torch.Tensor
    ) -> torch.Tensor:
        m = self.implicit
        if (
            _iart_pair is not None
            and m is not None
            and m.window == 2
            and m.dim == 128
            and m.pe_dim == 32
            and m.heads == 4
            and feat.is_cuda
            and not torch.is_grad_enabled()
            and feat.dtype in (torch.float32, torch.bfloat16)
            and target.dtype in (torch.float32, torch.bfloat16)
            and flow1.dtype == flow2.dtype == torch.float32
            and torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") == torch.bfloat16
        ):
            return _iart_pair(
                feat,
                target,
                flow1,
                flow2,
                m.patch_encoding,
                m.q.weight,
                m.q.bias,
                m.k.weight,
                m.k.bias,
                m.v.weight,
                m.v.bias,
                m.heads,
                aligned=is_modern_gpu(feat.device),
            )
        return self.offset_inputs_reference(feat, target, flow1, flow2)

    def forward(
        self, q, k, v, warped: list[torch.Tensor] | None, flows: list[torch.Tensor], return_flows: bool
    ):
        """``q, k, v [n, clip, h, w, C]``; ``warped`` 2 × ``[n, clip, h, w, C]``; ``flows`` 2 × ``[n, clip, h, w, 2]``."""
        n, clip, h, w, _ = q.shape
        if self._native(q, flows):
            w_list = (
                [self.align(v, q, flows[0]), self.align(v.flip(1), q, flows[1])] if warped is None else warped
            )
            parts = [q, *w_list, *(f.to(q.dtype) for f in flows)]
            # the offset network's input as parts (its first convolution gathers them: no concatenation)
            inputs = [p.reshape(n * clip, h, w, -1).permute(0, 3, 1, 2) for p in parts]
            if self.x86_offsets is not None:
                # Defer the expanding pointwise projection and tanh to attention.
                t = self._offset_features_x86(inputs)
            else:
                t = self._offset_tanh(inputs)
            if t is None:
                x = torch.cat([p.to(q.dtype) for p in parts], -1).reshape(n * clip, h, w, -1)
                t = torch.tanh(self.conv_offset(x.permute(0, 3, 1, 2)).float())
            return self._forward_native(q, k, v, t.permute(0, 2, 3, 1), flows, return_flows)
        x = (
            self.offset_inputs(v, q, flows[0], flows[1])
            if warped is None
            else torch.cat([q, *warped, *(f.to(q.dtype) for f in flows)], -1)
        )
        x = x.reshape(n * clip, h, w, -1)
        if (
            q.is_cuda
            and not torch.is_grad_enabled()
            and deform_attn_triton is not None
            and all(x.is_contiguous() for x in (q, k, v))
            and torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") == torch.bfloat16
            and flows[0].dtype == flows[1].dtype == torch.float32
            and clip == 2
            and self.cfg.gda_window == (3, 3)
            and self.cfg.gda_groups == 2 * self.cfg.gda_heads
            and self.cfg.gelu == "tanh"
            and self.cfg.dim == 128
            and self.cfg.gda_heads == 8
        ):
            convs = [self.conv_offset[i] for i in range(0, len(self.conv_offset), 2)]
            stages = (*convs, self.proj_q, self.proj_k, self.proj_v, self.proj, self.mlp.fc1, self.mlp.fc2)
            out, mean1, mean2 = guided_alignment(
                x,
                q,
                k,
                v,
                flows[0],
                flows[1],
                [layer.weight for layer in stages],
                [layer.bias for layer in stages],
                self.cfg.max_residue,
                return_flows,
            )
            return (out, mean1, mean2) if return_flows else out
        offset = self.conv_offset(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1).reshape(n, clip, h, w, -1)
        with torch.autocast(q.device.type, enabled=False):  # offsets are sampling positions: FP32
            offset1, offset2 = (self.cfg.max_residue * torch.tanh(offset.float())).chunk(2, -1)
            repeats = offset1.shape[-1] // 2
            offset1 = offset1 + flows[0].float().flip(-1).repeat(1, 1, 1, 1, repeats)
            offset2 = offset2 + flows[1].float().flip(-1).repeat(1, 1, 1, 1, repeats)
            offset = torch.cat([offset1, offset2], -1).reshape(n * clip, h, w, -1).permute(0, 3, 1, 2)

        channels = 2 * self.cfg.dim
        query = self.proj_q(q).reshape(n * clip, h, w, channels).permute(0, 3, 1, 2).unsqueeze(1)
        kv = torch.cat([self.proj_k(k), self.proj_v(v)], -1).permute(0, 1, 4, 2, 3)
        out = deform_attn(
            query,
            kv,
            offset,
            self.cfg.gda_window,
            self.cfg.gda_heads,
            self.cfg.gda_groups,
            clip,
        )
        out = self.proj(out.squeeze(1).permute(0, 2, 3, 1).reshape(n, clip, h, w, channels))
        out = self.mlp(out, residual=out)
        if not return_flows:
            return out
        mean = [o.reshape(n, clip, h, w, -1, 2).mean(-2).flip(-1) for o in (offset1, offset2)]
        return out, mean[0], mean[1]

    def _native(self, q: torch.Tensor, flows: list[torch.Tensor]) -> bool:
        """CPU inference with the native deformable attention: the offsets are formed in the kernel."""
        if deform_attn_impl() != "native" or q.device.type != "cpu" or torch.is_grad_enabled():
            return False
        from obssplat.cpu import ops

        return len(flows) == self.cfg.clip and ops.deform_attn_supported(
            2 * self.cfg.dim, self.cfg.gda_heads, self.cfg.gda_groups
        )

    def _offset_features_x86(self, parts: list[torch.Tensor]) -> torch.Tensor:
        """The 64-channel offset trunk before the final projection."""
        from obssplat.cpu import ops

        first, *mids, _ = self.x86_offsets
        convs = list(self.conv_offset)[::2]
        x = ops.conv2d_bf16_multi(
            parts, first, convs[0].bias, 1, 1, convs[0].out_channels, act=ops.ACT_LEAKY_RELU
        )
        for packed, conv in zip(mids, convs[1:-1], strict=True):
            x = ops.winograd_conv3x3(x, packed, conv.bias, conv.out_channels, act=ops.ACT_LEAKY_RELU)
        return x

    def _offset_tanh(self, parts: list[torch.Tensor]) -> torch.Tensor | None:
        """``tanh(conv_offset(cat(parts, 1)))`` (parts ``[N, C_i, H, W]``; channels-last memory out) with the
        input gathered by the first BF16 convolution and the LeakyReLUs and the tanh fused into the
        convolutions' stores (CPU inference), or None if the layers are not those."""
        from obssplat.cpu import modules as cpu_modules
        from obssplat.cpu import ops

        layers = list(self.conv_offset)
        convs, acts = layers[0::2], layers[1::2]
        if not (
            all(
                type(c) is cpu_modules.BF16Conv2d
                and all(c._native(p) for p in parts if p.dtype != torch.bfloat16)
                for c in convs
            )
            and all(type(a) is nn.LeakyReLU and a.negative_slope == 0.1 for a in acts)
            and len(acts) == len(convs) - 1
            and tuple(convs[0].kernel_size) == (1, 1)
        ):
            return None
        first = convs[0]
        mids, last = convs[1:-1], convs[-1]
        if (
            mids
            and all(tuple(c.kernel_size) == (3, 3) for c in mids)
            and all(c.out_channels % 4 == 0 for c in (first, *mids))
        ):
            # the 3 x 3 convolutions take their BF16 padded inputs straight from the previous convolution's store
            # (the values of their own padding passes; no FP32 intermediates)
            width = parts[0].shape[-1]
            xp = ops.conv2d_bf16_multi_to_padded(
                parts, first._bf16_weight, first.bias, 1, 1, first.out_channels, ops.ACT_LEAKY_RELU
            )
            for conv in mids[:-1]:
                xp = ops.conv2d_bf16_padded_to_padded(
                    xp, width, conv._bf16_weight, conv.bias, conv.out_channels, ops.ACT_LEAKY_RELU
                )
            m = mids[-1]
            x = ops.conv2d_bf16_padded(
                xp, width, m._bf16_weight, m.bias, m.out_channels, act=ops.ACT_LEAKY_RELU
            )
            return last.fused(x, act=ops.ACT_TANH)
        x = ops.conv2d_bf16_multi(
            parts, first._bf16_weight, first.bias, 1, 1, first.out_channels, act=ops.ACT_LEAKY_RELU
        )
        for i, conv in enumerate(convs[1:], 1):
            x = conv.fused(x, act=ops.ACT_TANH if i == len(convs) - 1 else ops.ACT_LEAKY_RELU)
        return x

    def _forward_native(self, q, k, v, t, flows, return_flows: bool):
        """Flow-guided attention. ``t`` holds the offset trunk features on x86 or the projected
        tanh offsets otherwise; sampling positions and mean offsets are computed in FP32."""
        from obssplat.cpu import ops

        n, clip, h, w, _ = q.shape
        channels = 2 * self.cfg.dim
        t = t.float().reshape(n * clip, h, w, -1)
        flow = torch.stack([f.float() for f in flows], -2).reshape(n * clip, h, w, len(flows), 2)
        projections = (self.proj_q, self.proj_k, self.proj_v)
        bf16 = _bf16_attention_operands and all(hasattr(m, "fused") for m in projections)
        # the output handed to a BF16 proj in BF16 (the rounding its operand conversion would apply)
        out_bf16 = bf16 and getattr(self.proj, "_bf16_weight", None) is not None
        if bf16:
            # BF16 operands (BF16 linear outputs, rounded once; the kernel converts them to FP32 exactly)
            query = self.proj_q.fused(q, bf16_out=True).reshape(n * clip, h, w, channels)
            keys, values = self.proj_k.fused(k, bf16_out=True), self.proj_v.fused(v, bf16_out=True)
        else:
            query = self.proj_q(q).reshape(n * clip, h, w, channels).float()
            keys, values = self.proj_k(k).float(), self.proj_v(v).float()  # apart: no [.., 2C] concatenation
        kh, kw = self.cfg.gda_window
        if self.x86_offsets is not None:
            out, means = ops.projected_deform_attn(
                query, keys, values, t, self.x86_offsets[-1], self.conv_offset[-1].bias, flow,
                self.cfg.max_residue, kh, kw, self.cfg.gda_heads, clip, return_flows, out_bf16,
            )  # fmt: skip
        else:
            out, means = ops.deform_attn_flow_nhwc(
                query, keys, t, flow, self.cfg.max_residue, kh, kw,
                self.cfg.gda_heads, self.cfg.gda_groups, clip, return_flows, values, out_bf16,
            )  # fmt: skip
        out = self.proj(out.reshape(n, clip, h, w, channels))
        out = self.mlp(out, residual=out)
        if not return_flows:
            return out
        means = means.view(n, clip, h, w, len(flows), 2)
        return out, means[..., 0, :], means[..., 1, :]


class RVRT(nn.Module):
    """RVRT feature encoder on channels-last tensors (see module docstring)."""

    # x86 inference: consume branch features a clip at a time without
    # materializing a full temporal stack for each branch.
    x86_clip_inputs = False

    def __init__(self, cfg: RVRTConfig = RVRT128_IART):
        super().__init__()
        self.cfg = cfg
        dim, win = cfg.dim, cfg.window
        stage = {
            "depth": cfg.depths[0],
            "heads": cfg.heads,
            "mlp_ratio": cfg.mlp_ratio,
            "gelu": cfg.gelu,
            "relpos": cfg.relpos,
        }
        self.feat_extract = RSTBWithInputConv(3, dim, cfg.num_blocks[0], window=(1, win[1], win[2]), **stage)
        self.deform_align = nn.ModuleDict({m: GuidedDeformAttn(cfg) for m in MODULES})
        stage["depth"] = cfg.depths[1]
        self.backbone = nn.ModuleDict(
            {
                m: RSTBWithInputConv((2 + i) * dim, dim, cfg.num_blocks[1], window=win, **stage)
                for i, m in enumerate(MODULES)
            }
        )
        stage["depth"] = cfg.depths[2]
        self.reconstruction = RSTBWithInputConv(
            5 * dim, dim, cfg.num_blocks[2], window=(1, win[1], win[2]), **stage
        )
        self.conv_before_upsampler = nn.Conv2d(dim, cfg.out_channels, 1)

    def shallow_features(self, lqs: torch.Tensor, extra: torch.Tensor | None = None) -> torch.Tensor:
        """The shallow extractor's features ``[B, T, H, W, dim]``: a function of each frame alone (per-frame
        convolution, windows of one frame, per-token norms)."""
        if extra is None:
            return self.feat_extract(lqs)
        return self.feat_extract.body(self.feat_extract.conv_in(lqs), input_delta=extra)

    def propagate(
        self,
        feats: dict,
        flows: torch.Tensor,
        name: str,
        updated: dict,
        planes: torch.Tensor | None = None,
        keep: bool = True,
    ) -> None:
        """Propagate in traversal order; retain chronological intermediates when requested.

        The optional BF16 plane bank is private to this encoder call. It holds only inputs
        to BF16 projections, never FP32 geometry or unfinished residual sums.
        """
        clip = self.cfg.clip
        t = flows.shape[1]
        backward = name.startswith("backward")
        flow_idx = list(range(t + 1))[::-1] if backward else list(range(-1, t))
        clip_idx = list(range((t + 1) // clip))
        if backward:
            clip_idx = clip_idx[::-1]
        first_round = name.endswith("_1")
        if first_round:
            updated[f"{name}_n1"], updated[f"{name}_n2"] = [], []

        def frames(x):
            return x.flip(1) if backward else x

        keys = [k for k in feats if k != name]
        last = keys[-1]
        plane = len(keys)
        stream = (
            self.x86_clip_inputs
            and _batched_inputs
            and _per_clip_inputs
            and flows.device.type == "cpu"
            and not torch.is_grad_enabled()
        )
        if planes is not None:

            def clips(i):
                return planes[i].unflatten(0, (-1, len(clip_idx), clip)).unbind(1)

            previous, output = clips(plane - 1), clips(plane)
            sample = previous[0]
            feat_prop = None
        else:
            sample = feats[last][0]
            feat_prop = None if stream else torch.zeros_like(sample)
        backbone = self.backbone[name]
        fixed = None
        prepared = None
        per_clip = False
        channels = 0
        if _batched_inputs:
            # the backbone's input conv over the other branches' features does not depend on the
            # recurrence: all clips at once (one conv over B·T frames instead of one per clip step);
            # the step adds the conv of feat_prop (the last input channels)
            n_clips = len(clip_idx)
            if planes is not None:
                conv = backbone.conv
                c = len(keys) * sample.shape[-1]
                fixed = _plane_conv(
                    planes[: len(keys)],
                    conv.weight[:, :c],
                    conv.bias,
                    clip,
                    _REVERSED_PLANES ^ (-1 if backward else 0),
                )
                fixed = fixed.unflatten(0, (-1, n_clips, clip))
            else:
                channels = sum(feats[k][0].shape[-1] for k in keys)
                per_clip = _per_clip_inputs and sample.device.type == "cpu" and not torch.is_grad_enabled()
                if not per_clip:
                    other = [frames(torch.stack(feats[k], 1).flatten(0, 1)) for k in keys]
                    fixed = backbone.conv_in(other, 0, channels).unflatten(0, (-1, n_clips))
                    del other
            prepared = backbone.prepare_windows(tuple(sample.shape[1:4]))
        recurrent_weight = None
        if planes is not None and len(clip_idx) > 1:
            # The last filter slice is the same for every recurrent step in this branch.
            recurrent_weight = backbone.conv.weight[:, -sample.shape[-1] :].to(
                dtype=torch.bfloat16, memory_format=torch.channels_last
            )
        initial_flows = None
        if planes is not None and first_round and flows.dtype == torch.float32 and len(clip_idx) > 1:
            initial_flows = branch_flows(flows, backward)
        previous_query = None
        for i, idx in enumerate(clip_idx):
            if i > 0:
                if initial_flows is not None:
                    flow_n1, flow_n2 = initial_flows[0][i - 1], initial_flows[1][i - 1]
                elif first_round:
                    f01, f12, f23 = (flows[:, flow_idx[clip * i + j]] for j in (-1, 0, 1))
                    f02 = f12 + flow_warp(f01, f12)
                    f13 = f23 + flow_warp(f12, f23)
                    f03 = f23 + flow_warp(f02, f23)
                    flow_n1, flow_n2 = torch.stack([f02, f13], 1), torch.stack([f12, f03], 1)
                else:
                    first = name.replace("_2", "_1")
                    flow_n1, flow_n2 = updated[f"{first}_n1"][i - 1], updated[f"{first}_n2"][i - 1]
                if planes is not None:
                    # Both the offset network and Q/K projections consume these inputs in BF16.
                    feat_q, feat_k = previous[idx].contiguous(), previous[clip_idx[i - 1]].contiguous()
                else:
                    feat_q = frames(feats[last][idx])
                    # The prior query is already in traversal order. Reuse it
                    # as this step's key instead of reversing that clip again.
                    feat_k = (
                        previous_query if previous_query is not None else frames(feats[last][clip_idx[i - 1]])
                    )
                    if stream and backward:
                        previous_query = feat_q
                align = self.deform_align[name]
                if first_round:
                    feat_prop, flow_n1, flow_n2 = align(
                        feat_q, feat_k, feat_prop, None, [flow_n1, flow_n2], True
                    )
                    updated[f"{name}_n1"].append(flow_n1)
                    updated[f"{name}_n2"].append(flow_n2)
                else:
                    feat_prop = align(feat_q, feat_k, feat_prop, None, [flow_n1, flow_n2], False)
            if per_clip:
                parts = [feats[k][idx] for k in keys]
                if stream:
                    from obssplat.cpu import ops

                    # Select the traversal order while reading the convolution's
                    # inputs instead of reversing a complete feature tensor.
                    x = ops.rvrt_clip_conv(
                        parts, len(parts), backbone.wino_conv_in[0, channels], backbone.conv.bias, backward
                    )
                else:
                    x = frames(backbone.conv_in(parts, 0, channels))
                # At the first step both the bias-free recurrent convolution
                # and the outer residual of the zero initial state are zero.
                if feat_prop is not None:
                    c_prop = feat_prop.shape[-1]
                    x = backbone.conv_in(
                        feat_prop, backbone.conv.in_channels - c_prop, c_prop, bias=False, residual=x
                    )
                feat_prop = backbone.body(x, residual=feat_prop)
            elif feat_prop is None:
                feat_prop = backbone.body(fixed[:, idx], prepared=prepared, bf16_output=not keep)
            elif fixed is not None:
                c_prop = feat_prop.shape[-1]
                if planes is not None and feat_prop.dtype == torch.bfloat16 and feat_prop.is_contiguous():
                    rec = _plane_conv(
                        feat_prop.flatten(0, 1).unsqueeze(0),
                        recurrent_weight,
                        None,
                        clip,
                        0,
                    ).view_as(feat_prop)
                    feat_prop = backbone.body(
                        fixed[:, idx],
                        input_delta=rec,
                        post=feat_prop,
                        prepared=prepared,
                        bf16_output=not keep,
                    )
                elif feat_prop.device.type == "cpu":
                    x = backbone.conv_in(
                        feat_prop,
                        backbone.conv.in_channels - c_prop,
                        c_prop,
                        bias=False,
                        residual=fixed[:, idx],
                    )
                    feat_prop = backbone.body(x, residual=feat_prop)
                else:
                    rec = backbone.conv_in(feat_prop, backbone.conv.in_channels - c_prop, c_prop, bias=False)
                    feat_prop = backbone.body(
                        fixed[:, idx],
                        input_delta=rec,
                        post=feat_prop,
                        prepared=prepared,
                        bf16_output=planes is not None and not keep,
                    )
            else:
                inputs = [frames(feats[k][idx]) for k in keys] + [feat_prop]
                feat_prop = feat_prop + backbone(torch.cat(inputs, -1))
            if planes is not None:
                _copy_clip(output[idx], feat_prop, backward != bool(_REVERSED_PLANES >> plane & 1))
            if planes is None or keep:
                feats[name].append(feat_prop)
        if backward and (planes is None or keep):
            feats[name] = [f.flip(1) for f in feats[name][::-1]]

    def forward(
        self,
        lqs: torch.Tensor,
        flows_backward: torch.Tensor,
        flows_forward: torch.Tensor,
        intermediates: bool = False,
        extra: torch.Tensor | None = None,
        shallow: torch.Tensor | None = None,
        frames: tuple[int, int] | None = None,
    ):
        """``lqs [B, T, H, W, 3]`` (normalised), flows ``[B, T−1, H, W, 2]``:
        ``flows_backward[:, i]``: frame i → i+1 (on i); ``flows_forward[:, i]``: frame i+1 → i (on i+1).
        ``extra [B, T, H, W, dim]`` is added to the output of the shallow extractor's input conv
        (conditioning inputs). ``shallow``: the shallow features (``shallow_features``) computed beforehand.
        ``frames`` = [f0, f1): only these frames' outputs are needed; the reconstruction then runs on them only
        and the other frames' outputs are zeros. Returns ``[B, T, H, W, out_channels]`` (and the per-branch
        features if ``intermediates``)."""
        t = lqs.shape[1]
        if t % self.cfg.clip:
            raise ValueError(f"T = {t} must be a multiple of the clip size {self.cfg.clip}")
        if shallow is None:
            shallow = self.shallow_features(lqs, extra)
        return self._from_shallow(shallow, flows_backward, flows_forward, intermediates, frames=frames)

    def _from_shallow(
        self,
        shallow: torch.Tensor,
        flows_backward: torch.Tensor,
        flows_forward: torch.Tensor,
        intermediates: bool = False,
        frames: tuple[int, int] | None = None,
        reconstruct: tuple[int, int] | None = None,
    ):
        b, t, h, w, _ = shallow.shape
        if reconstruct is not None:
            first, stop = reconstruct
            d = self.cfg.clip
            if not (
                b == 1
                and 0 <= first < stop <= t
                and first % d == stop % d == 0
                and not intermediates
                and frames is None
                and _use_planes(shallow, self.cfg)
            ):
                raise ValueError("expected a pair-aligned reconstruction range in a single plane bank")
        feats = {"shallow": list(shallow.split(self.cfg.clip, dim=1))}
        planes = None
        # Partial reconstruction below needs chronological feature lists.
        if frames is None and _use_planes(shallow, self.cfg):
            planes = shallow.new_empty((1 + len(MODULES), b * t, h, w, 128), dtype=torch.bfloat16)
            # Copy all shallow clips together, reversing the within-clip frame order.
            d = self.cfg.clip
            _copy_clip(planes[0].view(-1, d, h, w, 128), shallow.reshape(-1, d, h, w, 128), True)
            if not intermediates:
                feats["shallow"].clear()
                del shallow
        updated: dict = {}
        for name in MODULES:
            feats[name] = []
            flow = flows_backward if name.startswith("backward") else flows_forward
            bank = planes
            if reconstruct is not None and name == "forward_2":
                # Only the terminal pass is causal with no later backward
                # consumer. Keep its entire prefix, but no updates after
                # the last reconstructed pair can contribute to an output.
                stop = reconstruct[1]
                flow = flow[:, : stop - 1]
                bank = planes[:, :stop]
            self.propagate(feats, flow, name, updated, bank, intermediates)
        if planes is not None and frames is None:
            if reconstruct is not None:
                # Propagation above still consumes the full window. Reconstruction
                # has temporal depth one; preserve pair boundaries for the bank.
                first, stop = reconstruct
                planes = planes[:, first:stop]
                t = stop - first
            conv = self.reconstruction.conv
            inputs = _plane_conv(planes, conv.weight, conv.bias, self.cfg.clip, _REVERSED_PLANES)
            hr = self.reconstruction.body(inputs.unflatten(0, (b, t)), bf16_output=True)
            if intermediates:
                stacked = {k: torch.cat(v, 1) for k, v in feats.items()}
            head = self.conv_before_upsampler
            if (
                nvidia_capability(hr.device) in ((8, 0), (8, 6), (8, 9))
                and hr.dtype == torch.bfloat16
                and hr.is_contiguous()
                and head.weight.shape == (64, 128, 1, 1)
                and head.bias is not None
                and head.weight.dtype == head.bias.dtype == torch.float32
            ):
                from obssplat.models.encoders.rvrt.guided_offset import frame_features

                out = frame_features(hr.flatten(0, 1), head.weight, head.bias).view(b, t, h, w, 64)
            else:
                out = head(hr.reshape(b * t, h, w, -1).permute(0, 3, 1, 2))
                out = F.leaky_relu(out, 0.1).permute(0, 2, 3, 1).reshape(b, t, h, w, -1)
            return (out, stacked) if intermediates else out
        f0, f1 = (0, t) if frames is None else frames
        n = f1 - f0
        if (
            self.x86_clip_inputs
            and flows_backward.device.type == "cpu"
            and not intermediates
            and not torch.is_grad_enabled()
            and 0 <= f0 < f1 <= t
        ):
            from obssplat.cpu import ops

            # Clip-major branch views, with partial end clips sliced in place.
            # The Winograd transform reads these directly in chronological order.
            clip = self.cfg.clip
            views = []
            for i in range(f0 // clip, -(-f1 // clip)):
                lo = max(0, f0 - i * clip)
                hi = min(clip, f1 - i * clip)
                views.extend(v[i][:, lo:hi] for v in feats.values())
            stage = self.reconstruction
            inputs = ops.rvrt_clip_conv(
                views, len(feats), stage.wino_conv_in[0, stage.conv.in_channels], stage.conv.bias, False
            )
            del views, feats
        else:
            if intermediates or n == t:
                stacked = {k: torch.cat(v, 1) for k, v in feats.items()}
                parts = [p[:, f0:f1] for p in stacked.values()] if n != t else list(stacked.values())
            else:  # only the clips holding the needed frames
                clip = self.cfg.clip
                c0, c1 = f0 // clip, -(-f1 // clip)
                parts = [torch.cat(v[c0:c1], 1)[:, f0 - c0 * clip : f1 - c0 * clip] for v in feats.values()]
            inputs = self.reconstruction.conv_in(parts)
        hr = self.reconstruction.body(inputs)
        conv = self.conv_before_upsampler
        x = hr.reshape(b * n, h, w, -1).permute(0, 3, 1, 2)
        if hasattr(conv, "fused") and conv._native(x):  # CPU inference: BF16 1 × 1, LeakyReLU in its store
            from obssplat.cpu import ops

            out = conv.fused(x, act=ops.ACT_LEAKY_RELU)
        else:
            out = F.leaky_relu(conv(x), 0.1)
        out = out.permute(0, 2, 3, 1).reshape(b, n, h, w, -1)
        if n != t:
            full = out.new_zeros(b, t, *out.shape[2:])
            full[:, f0:f1] = out
            out = full
        return (out, stacked) if intermediates else out


class RVRTEncoder(nn.Module):
    """Frames ``[B, T, 3, H, W]`` in [0, 1] + ``ClipFlows`` → features ``[B, T, C, H, W]``.

    Input is standardised with ImageNet statistics (as V3, Becker et al. 2025). Odd T is padded by repeating the last
    frame (zero flow to it) and cropped back.
    """

    def __init__(self, cfg: RVRTConfig = RVRT128_IART, cond_channels: int = 0):
        super().__init__()
        self.rvrt = RVRT(cfg)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD), persistent=False)
        # conditioning maps (exposure) next to the frames: the input conv extended by
        # zero-initialised channels, so the encoder starts as without them
        self.cond_in = None
        if cond_channels:
            self.cond_in = nn.Conv2d(cond_channels, cfg.dim, 3, padding=1)
            nn.init.zeros_(self.cond_in.weight)
            nn.init.zeros_(self.cond_in.bias)

    @property
    def out_channels(self) -> int:
        return self.rvrt.cfg.out_channels

    def set_grad_checkpoint(self, enabled: bool) -> None:
        """Enables or disables activation checkpointing on every RSTB stage during training."""
        for stage in (self.rvrt.feat_extract, *self.rvrt.backbone.values(), self.rvrt.reconstruction):
            stage.grad_checkpoint = bool(enabled)

    def _inputs(
        self, frames: torch.Tensor, cond: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """(standardised frames ``[B, T, H, W, 3]``, conditioning added to the shallow input conv or None)."""
        b, t = frames.shape[:2]
        lqs = (frames.permute(0, 1, 3, 4, 2) - self.mean) / self.std
        extra = None
        if self.cond_in is not None:
            if cond is None:
                raise ValueError("this encoder takes conditioning maps")
            extra = (
                self.cond_in(cond.flatten(0, 1).to(frames.dtype)).unflatten(0, (b, t)).permute(0, 1, 3, 4, 2)
            )
        return lqs, extra

    def _can_fuse_shallow(self, frames: torch.Tensor, cond: torch.Tensor | None) -> bool:
        return (
            self.cond_in is not None
            and self.cond_in.in_channels == 2
            and cond is not None
            and frames.dtype == cond.dtype == self.mean.dtype == self.std.dtype == torch.float32
            and self.rvrt.feat_extract.conv.weight.dtype == self.cond_in.weight.dtype == torch.float32
            and _use_planes(frames, self.rvrt.cfg)
        )

    def _conditioned_shallow(self, frames: torch.Tensor, cond: torch.Tensor, pad: int) -> torch.Tensor:
        """Fused per-frame shallow features, with optional duplicate padding."""
        conv = self.rvrt.feat_extract.conv
        inputs = shallow_input(
            frames,
            cond,
            self.mean,
            self.std,
            conv.weight,
            conv.bias,
            self.cond_in.weight,
            self.cond_in.bias,
            pad,
        )
        return self.rvrt.feat_extract.body(inputs, bf16_output=True)

    def shallow(self, frames: torch.Tensor, cond: torch.Tensor | None = None) -> torch.Tensor:
        """The shallow features ``[B, T, H, W, dim]`` of ``frames [B, T, 3, H, W]``: each frame's are a function of
        that frame (and its conditioning) alone, so they can be computed for any subset of a clip's frames."""
        return self.rvrt.shallow_features(*self._inputs(frames, cond))

    def forward(
        self,
        frames: torch.Tensor,
        flows: ClipFlows,
        cond: torch.Tensor | None = None,
        shallow: torch.Tensor | None = None,
        needed: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        """``cond [B, T, C_cond, H, W]``: the conditioning maps (requires ``cond_channels``). ``shallow``: the frames'
        shallow features (``shallow``) computed beforehand, else computed here. ``needed`` = [f0, f1): only these
        frames' features are needed (the others are zeros; see ``RVRT.forward``)."""
        b, t = frames.shape[:2]
        flows_backward, flows_forward = (f.permute(0, 1, 3, 4, 2) for f in (flows.fwd, flows.bwd))
        pad = -t % self.rvrt.cfg.clip
        if pad:
            zeros = flows_backward.new_zeros(b, pad, *flows_backward.shape[2:])
            flows_backward, flows_forward = (
                torch.cat([flows_backward, zeros], 1),
                torch.cat([flows_forward, zeros], 1),
            )
        if shallow is None and needed is None and self._can_fuse_shallow(frames, cond):
            shallow_out = self._conditioned_shallow(frames, cond, pad)
            out = self.rvrt._from_shallow(shallow_out, flows_backward, flows_forward)[:, :t]
            return out.permute(0, 1, 4, 2, 3)
        if shallow is None:
            lqs, extra = self._inputs(frames, cond)
        else:
            lqs, extra = frames.permute(0, 1, 3, 4, 2), None  # (only its shape is read)
        if pad:
            lqs = torch.cat([lqs, lqs[:, -1:].expand(-1, pad, -1, -1, -1)], 1)
            if extra is not None:
                extra = torch.cat([extra, extra[:, -1:].expand(-1, pad, -1, -1, -1)], 1)
            if shallow is not None:  # the padding frames repeat the last one: so do their shallow features
                shallow = torch.cat([shallow, shallow[:, -1:].expand(-1, pad, -1, -1, -1)], 1)
        out = self.rvrt(lqs, flows_backward, flows_forward, extra=extra, shallow=shallow, frames=needed)[
            :, :t
        ]
        return out.permute(0, 1, 4, 2, 3)
