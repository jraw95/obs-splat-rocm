"""ObsSplat end to end.

encode (once per clip):
  RAFT flows → RVRT + IART encoder features Y → motion head for both directions of every frame
  (shared weights; trajectory coefficients, visibility logit spline, importance) → consistency
  weights → payload (+ raw RGB, + forward-backward consistency error).
render (per output frame t + τ, batched):
  sources t (forward, τ) and t + 1 (backward, 1 − τ) → per-source normalised splat on the ×4 grid →
  set fusion (+ RGB base) → S2D decoder → RGB base + residual → optional learned scale head (s > 4).

Geometry, weights, splat and the RGB output are FP32 outside autocast; heads, encoder, fusion and
decoder run in BF16 under autocast.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch

from obssplat.models.clip_model import ClipModel, WindowShare, flat_targets
from obssplat.models.config import EXPOSURE_COND_CHANNELS, ObsSplatConfig
from obssplat.models.decoders.s2d import S2DDecoder
from obssplat.models.decoders.scale_head import ScaleHead
from obssplat.models.encoders.rvrt import model as rvrt
from obssplat.models.flow.raft import ClipFlows, RAFTFlow
from obssplat.models.fusion import SetFusion
from obssplat.models.motion.bspline import ResidualBSpline
from obssplat.models.motion.trajectory import Trajectory, displacement_at, pixel_grid
from obssplat.models.motion.trajectory_head import MotionHead, backward_inputs, direction_inputs
from obssplat.models.payload import PayloadHead
from obssplat.models.splat import reference as splat
from obssplat.models.visibility import Visibility
from obssplat.utils.device import is_modern_gpu

ENCODERS = {"rvrt128_iart": rvrt.RVRT128_IART}


@dataclass
class Direction:
    """Per-frame trajectory and weights of one direction, frames flattened to ``B·T``."""

    traj: Trajectory  # flow [BT, 2, H, W], coeffs [BT, 2, H, W, K], flow_back
    vis: torch.Tensor  # [BT, H, W, K_v]
    z: torch.Tensor  # [BT, H, W]
    c: torch.Tensor  # [BT, H, W]
    err: torch.Tensor  # [BT, 1, H, W]


@dataclass
class ClipState:
    frames: torch.Tensor  # [B, T, 3, H, W]
    flows: ClipFlows
    feats: torch.Tensor  # [B, T, C, H, W]
    fwd: Direction
    bwd: Direction
    payload: torch.Tensor  # [BT, C_p + 3, H, W]
    exposure: torch.Tensor | None = None  # [B, T, 2] (e, known) per input frame


def _select(x: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    return x.index_select(0, index)


def _select_traj(traj: Trajectory, index: torch.Tensor) -> Trajectory:
    return replace(traj, **{k: _select(v, index) for k, v in traj.maps().items()})


def _displacement_native(traj: Trajectory, index: torch.Tensor, tau: torch.Tensor, spline: ResidualBSpline):
    """``displacement_at(_select_traj(traj, index), tau, spline, "linear")`` with the residual spline summed by
    ``obssplat::spline_at`` from the coefficient maps of the indexed frames (the same values)."""
    from obssplat.cpu import ops

    with torch.autocast(traj.flow.device.type, enabled=False):
        t = tau.to(traj.flow.dtype).view(-1, 1, 1, 1)
        out = t * _select(traj.flow, index)
        coeffs = traj.coeffs  # [B, 2, H, W, K] → maps [B, 2, K, H·W] (a view)
        maps = coeffs.permute(0, 1, 4, 2, 3).flatten(3)
        residual = ops.spline_at(maps, index, spline.basis(tau.to(coeffs.dtype)))
        return out + residual.view(out.shape)


def _weight_native(vis: Visibility, d: Direction, index: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
    """``vis.at`` of the indexed frames' maps with the logit spline summed by ``obssplat::spline_at`` (the same
    values)."""
    from obssplat.cpu import ops

    with torch.autocast(d.vis.device.type, enabled=False):
        maps = d.vis.permute(0, 3, 1, 2).unsqueeze(1).flatten(3)  # [B, H, W, K_v] → [B, 1, K_v, H·W] (a view)
        basis = vis.spline.rho_basis(tau.to(d.vis.device, torch.float32))
        logit = ops.spline_at(maps, index, basis).view(len(index), *d.vis.shape[1:3])
        if vis.mode == "rms":
            return torch.sigmoid(logit)
        importance = torch.exp(_select(d.z, index).float().clamp(-vis.clamp, vis.clamp))
        return torch.sigmoid(logit) * importance * _select(d.c, index).float()


class ObsSplat(ClipModel):
    def __init__(self, cfg: ObsSplatConfig):
        super().__init__()
        cfg.check()
        self.cfg = cfg
        self.render_chunk = cfg.render_chunk
        self.flow = RAFTFlow(cfg.raft, cfg.raft_iters)
        self.encoder = rvrt.RVRTEncoder(
            replace(ENCODERS[cfg.encoder], out_channels=cfg.feat_ch),
            EXPOSURE_COND_CHANNELS[cfg.exposure_cond],
        )
        self.motion = MotionHead(
            cfg.feat_ch, cfg.motion_width, cfg.motion_depth, cfg.num_knots, cfg.vis_knots
        )
        self.spline = ResidualBSpline(cfg.num_knots, cfg.knots)
        self.visibility = Visibility(cfg.vis_knots, mode=cfg.visibility)
        self.payload = PayloadHead(cfg.feat_ch, cfg.payload_ch, 0)
        map_ch = self.payload.channels + 1  # payload, RGB, consistency error
        rgb = slice(cfg.payload_ch, cfg.payload_ch + 3)
        self.fusion = SetFusion(map_ch, cfg.fusion_embed, rgb_slice=rgb, coverage=cfg.fusion_coverage)
        self.decoder = S2DDecoder(
            self.fusion.out_channels,
            cfg.decoder_width,
            cfg.decoder_blocks,
            exposure_dim=2 * self.cond_dims if self.uses_exposure else 0,
        )
        self.scale_head = ScaleHead(cfg.decoder_width) if cfg.scale_head == "learned" else None

    @property
    def uses_exposure(self) -> bool:
        return self.cfg.exposure_cond != "none"

    @property
    def cond_dims(self) -> int:
        """Per-frame conditioning inputs: (e, known)."""
        return 2

    def unknown_exposure(self, frames: torch.Tensor) -> torch.Tensor | None:
        """(e, known) = (0, 0) for every frame: what ``encode`` uses for ``exposure=None``."""
        if not self.uses_exposure:
            return None
        b, t = frames.shape[:2]
        return frames.new_zeros(b, t, self.cond_dims)

    def _exposure_maps(self, exposure: torch.Tensor, hw: tuple[int, int]) -> torch.Tensor:
        """Encoder conditioning ``[B, T, 2, H, W]``: (e, known) per frame broadcast over the frame."""
        b, t, d = exposure.shape
        return exposure.float()[..., None, None].expand(b, t, d, *hw)

    # ------------------------------------------------------------------ encode
    def _direction(self, inp, coeffs, vis, z) -> Direction:
        c = self.visibility.consistency(inp.err[:, 0], inp.var[:, 0])
        if not self.cfg.consistency_weight:
            c = torch.ones_like(c)
        traj = Trajectory(flow=inp.flow, coeffs=coeffs, flow_back=inp.flow_other)
        return Direction(traj, vis, z, c, inp.err)

    def _motion_x86(
        self, feats: torch.Tensor, flows: ClipFlows, first: int, stop: int
    ) -> tuple[Direction, Direction]:
        """Gather the two alignments from the encoder's original channels-last frames.

        The motion trunk is per-image. Running each direction on the same feature
        view avoids duplicating the features for the bidirectional batch.
        """
        from obssplat.cpu import ops
        from obssplat.models.flow.consistency import local_variance
        from obssplat.models.motion.trajectory_head import MotionInputs

        b, t = feats.shape[:2]
        aligned, pair, following, err = ops.motion_neighbors(
            feats.permute(0, 1, 3, 4, 2), flows.fwd, flows.bwd, first, stop
        )
        var = local_variance(pair.flatten(0, 1)).unflatten(0, (2, b * t))
        selected = feats[:, first:stop].flatten(0, 1)

        def take(x):
            return x.unflatten(0, (b, t))[:, first:stop].flatten(0, 1)

        def spread(x):
            if stop - first == t:
                return x
            full = x.new_zeros(b, t, *x.shape[1:])
            full[:, first:stop] = x.unflatten(0, (b, stop - first))
            return full.flatten(0, 1)

        def direction(d):
            inp = MotionInputs(
                selected,
                aligned[d].permute(0, 3, 1, 2),
                take(pair[d]),
                take(pair[1 - d]),
                following[d],
                take(err[d]),
                take(var[d]),
            )
            coeffs, vis, z = self.motion(inp)
            # Preserve the full-window geometry even for partially rendered windows.
            c = self.visibility.consistency(err[d, :, 0], var[d, :, 0])
            if not self.cfg.consistency_weight:
                c = torch.ones_like(c)
            traj = Trajectory(flow=pair[d], coeffs=spread(coeffs), flow_back=pair[1 - d])
            return Direction(traj, spread(vis), spread(z), c, err[d])

        return direction(0), direction(1)

    def _exposure_inputs(self, frames: torch.Tensor, exposure: torch.Tensor | None) -> torch.Tensor | None:
        """The encoder's (e, known) inputs ``[B, T, 2]`` of ``frames [B, T, ...]`` (zeros: unknown), or None."""
        if not self.uses_exposure:
            return None
        b, t = frames.shape[:2]
        d = self.cond_dims
        if exposure is None:
            exposure = frames.new_zeros(b, t, d)
        exposure = exposure[..., :d]
        if exposure.shape != (b, t, d):
            raise ValueError(f"exposure {tuple(exposure.shape)}, expected {(b, t, d)}")
        return exposure

    def encode(
        self,
        frames: torch.Tensor,
        flows: ClipFlows | None = None,
        exposure: torch.Tensor | None = None,
        shallow: torch.Tensor | None = None,
        intervals: tuple[int, int] | None = None,
    ) -> ClipState:
        """``frames [B, T, 3, H, W]`` in [0, 1]. ``exposure [B, T, 2]``: per input frame the exposure
        fraction e of the frame interval and a known flag (1; 0 with e = 0 when the exposure is
        unknown); None means unknown. ``flows`` skips the flow network; ``shallow`` (the encoder's
        per-frame shallow features, ``RVRTEncoder.shallow``) its shallow extractor.

        ``intervals`` = [i0, i1]: only targets of these intervals will be rendered from the state. Rendering
        interval i reads frame i's forward and frame i + 1's backward direction and both frames' payloads,
        whose inputs are the features of frames i and i + 1 (and the clip's flows): the per-frame parts of the
        encode (the encoder's reconstruction, the motion and payload heads) then run on frames [i0, i1 + 1]
        only, and the other frames' entries are zeros. The rendered frames are the same."""
        b, t = frames.shape[:2]
        if flows is None:
            flows = self.flow(frames)
        needed = None
        if intervals is not None:
            f0, f1 = max(0, intervals[0]), min(t, intervals[1] + 2)
            if f0 < f1 and (f0, f1) != (0, t):
                needed = (f0, f1)
        exposure = self._exposure_inputs(frames, exposure)
        if exposure is not None:
            cond = self._exposure_maps(exposure, frames.shape[-2:])
            feats = self.encoder(frames, flows, cond, shallow=shallow, needed=needed)
        else:
            feats = self.encoder(frames, flows, shallow=shallow, needed=needed)
        return self._encode_heads(frames, flows, feats, exposure, needed)

    def _encode_heads(self, frames, flows, feats, exposure, needed):
        b, t = frames.shape[:2]
        payload = None
        if (
            needed is None
            and not torch.is_grad_enabled()
            and feats.is_cuda
            and feats.dtype == torch.bfloat16
            and feats.shape[2] == 64
            and t >= 2
            and min(feats.shape[-2:]) >= 2
            and flows.fwd.dtype == flows.bwd.dtype == torch.float32
            and torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") == torch.bfloat16
        ):
            from obssplat.models.motion.packed import pack_motion

            x, pair, err, c = pack_motion(
                feats,
                flows.fwd,
                flows.bwd,
                self.visibility.log_alpha.exp(),
                self.visibility.log_beta.exp(),
                self.motion.flow_scale,
                self.cfg.consistency_weight,
                aligned=is_modern_gpu(feats.device),
            )
            if (
                self.cfg.motion_width == 64
                and self.cfg.motion_depth == 4
                and self.cfg.num_knots == 16
                and self.cfg.vis_knots == 4
                and self.cfg.payload_ch == 16
                and self.motion.coeff.weight.dtype == torch.float32
            ):
                from obssplat.models.motion.convolutions import head_convs

                layers = [
                    *(self.motion.trunk[i] for i in range(0, len(self.motion.trunk), 2)),
                    self.motion.coeff,
                    self.motion.vis,
                    self.payload.payload[0],
                    self.payload.payload[2],
                ]
                maps, payload = head_convs(
                    x,
                    feats.flatten(0, 1),
                    frames.flatten(0, 1),
                    [m.weight for m in layers],
                    [m.bias for m in layers],
                )
                coeffs = maps[..., :32].unflatten(-1, (2, 16)).permute(0, 3, 1, 2, 4)
                vis, z = maps[..., 32:36], maps[..., 36]
            else:
                coeffs, vis, z = self.motion.from_packed(x)

            def direction(d):
                sl = slice(d * b * t, (d + 1) * b * t)
                return Direction(
                    Trajectory(flow=pair[d], coeffs=coeffs[sl], flow_back=pair[1 - d]),
                    vis[sl],
                    z[sl],
                    c[d],
                    err[d, :, None],
                )

            fwd, bwd = direction(0), direction(1)
            if payload is None:
                payload, _ = self.payload(feats.flatten(0, 1), frames.flatten(0, 1))
            return ClipState(frames, flows, feats, fwd, bwd, payload, exposure)
        if (
            feats.device.type == "cpu"
            and self.motion.x86_trunk is not None
            and not torch.is_grad_enabled()
            and feats.dtype == flows.fwd.dtype == flows.bwd.dtype == torch.float32
            and feats.shape[2] % 16 == 0
            and t >= 2
            and min(feats.shape[-2:]) >= 2
        ):
            first, stop = (0, t) if needed is None else needed
            fwd, bwd = self._motion_x86(feats, flows, first, stop)
            payload, _ = self.payload(feats[:, first:stop].flatten(0, 1), frames[:, first:stop].flatten(0, 1))
            if needed is not None:
                full = payload.new_zeros(b, t, *payload.shape[1:])
                full[:, first:stop] = payload.unflatten(0, (b, stop - first))
                payload = full.flatten(0, 1)
            return ClipState(frames, flows, feats, fwd, bwd, payload, exposure)
        inp_f = direction_inputs(feats, flows.fwd, flows.bwd)
        inp_b = backward_inputs(feats, flows.fwd, flows.bwd)
        fields = inp_f.__dataclass_fields__
        if needed is None:
            both = type(inp_f)(*(torch.cat([getattr(inp_f, k), getattr(inp_b, k)]) for k in fields))
            coeffs, vis, z = self.motion(both)
            fwd = self._direction(inp_f, *(x[: b * t] for x in (coeffs, vis, z)))
            bwd = self._direction(inp_b, *(x[b * t :] for x in (coeffs, vis, z)))
            payload, _ = self.payload(feats.flatten(0, 1), frames.flatten(0, 1))
            return ClipState(frames, flows, feats, fwd, bwd, payload, exposure)
        # the heads (per-image convolutions) on the needed frames of every clip; zeros elsewhere
        sel = torch.cat([torch.arange(c * t + needed[0], c * t + needed[1]) for c in range(b)]).to(
            frames.device
        )
        n = len(sel)
        both = type(inp_f)(
            *(
                torch.cat([getattr(inp_f, k).index_select(0, sel), getattr(inp_b, k).index_select(0, sel)])
                for k in fields
            )
        )
        out = self.motion(both)

        def spread(x: torch.Tensor) -> torch.Tensor:
            full = x.new_zeros(b * t, *x.shape[1:])
            return full.index_copy_(0, sel, x)

        fwd = self._direction(inp_f, *(spread(x[:n]) for x in out))
        bwd = self._direction(inp_b, *(spread(x[n:]) for x in out))
        payload, _ = self.payload(
            feats.flatten(0, 1).index_select(0, sel), frames.flatten(0, 1).index_select(0, sel)
        )
        return ClipState(frames, flows, feats, fwd, bwd, spread(payload), exposure)

    def _encode_overlap(self, frames, exposure, prefix, owned):
        """Share per-frame shallow features while retaining full temporal propagation."""
        # RAFT is pairwise but changing its convolution batch size can change
        # the rounding of the inputs to its recurrence. Keep the original batch.
        flows = self.flow(frames)
        old = prefix.shape[1] if prefix is not None else 0
        part = frames[:, old:]
        e = self._exposure_inputs(part, None if exposure is None else exposure[:, old:])
        cond = self._exposure_maps(e, part.shape[-2:]) if e is not None else None
        if self.encoder._can_fuse_shallow(part, cond):
            shallow = self.encoder._conditioned_shallow(part, cond, 0)
        else:
            shallow = self.encoder.shallow(part, cond)
        if prefix is not None:
            shallow = torch.cat((prefix, shallow), 1)
        # Don't pin another full feature volume in the terminal graph.
        carry = shallow if owned[1] < frames.shape[1] else None
        # Rendering interval i consumes sources i and i+1. Their motion
        # inputs also use adjacent flows, spanning frames i-1 through i+2.
        # Round outwards to pairs for the reversed feature planes.
        t = frames.shape[1]
        first = max(0, (owned[0] - 1) // 2 * 2)
        stop = min(t, (owned[1] + 3) // 2 * 2)
        if (first or stop < t) and t % 2 == 0 and rvrt._use_planes(shallow, self.encoder.rvrt.cfg):
            feats = self.encoder.rvrt._from_shallow(
                shallow,
                flows.fwd.permute(0, 1, 3, 4, 2),
                flows.bwd.permute(0, 1, 3, 4, 2),
                reconstruct=(first, stop),
            ).permute(0, 1, 4, 2, 3)
            active = ClipFlows(flows.fwd[:, first : stop - 1], flows.bwd[:, first : stop - 1])
            exp = None if exposure is None else exposure[:, first:stop]
            state = self._encode_heads(frames[:, first:stop], active, feats, exp, None)
            return state, carry, first
        state = self.encode(frames, flows=flows, exposure=exposure, shallow=shallow)
        return state, carry, 0

    def encode_shared(
        self,
        frames: torch.Tensor,
        start: int,
        stop: int,
        exposure: torch.Tensor | None,
        share: WindowShare,
        intervals: tuple[int, int] | None = None,
    ) -> ClipState:
        """``encode`` of the streaming window ``[start, stop)`` of a clip ``frames [T, 3, H, W]`` (``exposure [T, 2]``
        or None), with the parts that do not depend on the window shared between the windows of one ``video`` call
        (``share``): the flows of each consecutive frame pair (RAFT runs on the pair alone) and each frame's
        shallow encoder features (a function of the frame and its exposure alone). The same values as ``encode``
        (``intervals``: the window's rendered intervals, relative to ``start``; see ``encode``)."""
        window = frames[start:stop].unsqueeze(0)
        exp = None if exposure is None else exposure[start:stop].unsqueeze(0)

        def flows_of(a: int, b: int) -> ClipFlows:  # frames [a, b)
            return self.flow(frames[a:b].unsqueeze(0))

        def shallow_of(a: int, b: int) -> torch.Tensor:  # frames [a, b)
            part = frames[a:b].unsqueeze(0)
            e = self._exposure_inputs(part, None if exposure is None else exposure[a:b].unsqueeze(0))
            cond = None if e is None else self._exposure_maps(e, part.shape[-2:])
            return self.encoder.shallow(part, cond)

        flows = share.flows(flows_of, start, stop)
        shallow = share.shallow(shallow_of, start, stop)
        return self.encode(window, flows=flows, exposure=exp, shallow=shallow, intervals=intervals)

    # ------------------------------------------------------------------ render
    def _sources(self, state: ClipState, interval: torch.Tensor, tau: torch.Tensor):
        """Per source: (frame index into B·T, displacement [BM, 2, H, W], weight [BM, H, W], |Δt|,
        direction). Targets of all clips (``flat_targets``): BM = B·M."""
        b, t = state.frames.shape[:2]
        clip, t_m, tau_m = flat_targets(b, interval, tau, state.frames.device)
        base, spline, vis = self.cfg.base, self.spline, self.visibility

        def idx(offset):
            frame = t_m + offset
            valid = ((frame >= 0) & (frame < t)).float()
            return clip * t + frame.clamp(0, t - 1), valid

        def weight(d: Direction, index, s):
            if native:
                return _weight_native(vis, d, index, s)
            return vis.at(_select(d.vis, index), _select(d.z, index), _select(d.c, index), s)

        def disp(d: Direction, index, s):
            if native:
                return _displacement_native(d.traj, index, s, spline)
            return displacement_at(_select_traj(d.traj, index), s, spline, base)

        # CPU inference: the splines of the targets' frames summed straight from the clip's coefficient maps
        # (obssplat::spline_at, the same arithmetic) instead of gathered copies and a per-knot loop
        native = False
        if (
            state.frames.device.type == "cpu"
            and not torch.is_grad_enabled()
            and base == "linear"
            and state.fwd.traj.coeffs.dtype == torch.float32
            and state.fwd.vis.dtype == torch.float32
        ):
            from obssplat.cpu import ext as cpu_ext

            native = cpu_ext.is_available()
        i0, v0 = idx(0)  # frame t, forward, τ
        i1, v1 = idx(1)  # frame t+1, backward, 1 − τ
        s1 = 1 - tau_m
        return [
            (
                i0,
                disp(state.fwd, i0, tau_m),
                weight(state.fwd, i0, tau_m) * v0[:, None, None],
                tau_m,
                state.fwd,
            ),
            (i1, disp(state.bwd, i1, s1), weight(state.bwd, i1, s1) * v1[:, None, None], s1, state.bwd),
        ]

    def renders_scale(self, space_scale: int) -> bool:
        return self.scale_head is not None and space_scale > 4

    def _fuse_sources(
        self, state: ClipState, interval: torch.Tensor, tau: torch.Tensor, project: bool = False
    ):
        """Gather the payloads and FP32 splat geometry, then fuse the two splatted sources."""
        b, t, _, h, w = state.frames.shape
        clip, frame, tau_m = flat_targets(b, interval, tau, state.frames.device)
        indexed_splat = False
        if not project and state.frames.device.type == "cpu" and not torch.is_grad_enabled():
            from obssplat.cpu import ext as cpu_ext
            from obssplat.models.splat import ops as splat_ops

            indexed_splat = (
                splat_ops.get_impl() == "native"
                and cpu_ext.x86_isa() is not None
                and self.fusion.native is not None
                and self.fusion.coverage
                and self.fusion.scale == 4
                and self.fusion.embed_ch % 32 == 0
                and self.fusion.rgb_slice == slice(self.cfg.payload_ch, self.cfg.payload_ch + 3)
                and state.payload.dtype == torch.float32
                and frame.numel() > 0
                and all(
                    x.dtype == torch.float32
                    for d in (state.fwd, state.bwd)
                    for x in (d.traj.coeffs, d.vis, d.z, d.c, d.err)
                )
            )
        if (
            (project or indexed_splat)
            and self.cfg.base == "linear"
            and self.visibility.mode == "decoupled"
            and 0 < self.spline.num_knots <= 64
            and 0 < self.visibility.num_knots <= 64
            and 0 < state.payload.shape[1] < 64
            and frame.dtype in (torch.int32, torch.int64)
            and state.fwd.traj.flow.dtype == state.bwd.traj.flow.dtype == torch.float32
        ):
            with torch.autocast(state.frames.device.type, enabled=False):
                frames = torch.stack((frame, frame + 1), dim=1).long()
                valid = ((frames >= 0) & (frames < t)).float()
                ids = clip[:, None] * t + frames.clamp(0, t - 1)
                dt = torch.stack((tau_m, 1 - tau_m), 1)
                basis = self.spline.basis(dt.flatten()).view(*dt.shape, -1)
                vb = self.visibility.spline.rho_basis(dt.flatten()).view(*dt.shape, -1)
                maps = [
                    v
                    for d in (state.fwd, state.bwd)
                    for v in (d.traj.flow, d.traj.coeffs, d.vis, d.z, d.c, d.err)
                ]
                if indexed_splat:
                    from obssplat.cpu import ops
                    from obssplat.models.fusion import LOG_COVERAGE_RANGE

                    # Read original payload planes, then reduce both splats
                    # while their normalized HR tiles are still local.
                    packed = self.fusion.native
                    fused, base = ops.source_fusion(
                        state.payload,
                        maps,
                        ids,
                        dt,
                        valid,
                        basis,
                        vb,
                        self.visibility.clamp,
                        splat.gaussian_taps(),
                        1e-6,
                        [packed[name] for name in ("w0", "b0", "w1", "b1", "wl", "bl")],
                        self.fusion.rgb_slice.start,
                        *LOG_COVERAGE_RANGE,
                    )
                    return tau_m, ids.unbind(1), fused, base
                from obssplat.models.motion.source_maps import source_maps

                payload, pos, weights = source_maps(
                    state.payload, maps, ids, dt, valid, basis, vb, self.visibility.clamp
                )
            fused, base = self.fusion._fuse_splat(
                payload, pos, weights, dt, (h, w), projection=self.decoder.inp
            )
            return tau_m, ids.unbind(1), fused, base
        sources = self._sources(state, interval, tau)
        bm = len(sources[0][0])
        grid = pixel_grid(bm, h, w, torch.float32, state.frames.device)
        with torch.autocast(state.frames.device.type, enabled=False):
            pos, weights, payloads, dts = [], [], [], []
            for index, disp, wgt, dt, d in sources:
                lr = grid + disp.float()
                pos.append(splat.lr_to_hr(lr).flatten(2).transpose(1, 2))
                weights.append(wgt.flatten(1))
                payloads.append(torch.cat([_select(state.payload, index).float(), _select(d.err, index)], 1))
                dts.append(dt)
            payload = torch.stack(payloads, 1).flatten(0, 1).flatten(2).transpose(1, 2)  # [BM·N, HW, C_x]
            pos = torch.stack(pos, 1).flatten(0, 1)
            weights = torch.stack(weights, 1).flatten(0, 1)
        fused, base = self.fusion._fuse_splat(
            payload,
            pos,
            weights,
            torch.stack(dts, 1),
            (h, w),
            projection=self.decoder.inp if project else None,
        )
        return tau_m, (sources[0][0], sources[1][0]), fused, base

    def render(
        self, state: ClipState, interval: torch.Tensor, tau: torch.Tensor, scale: int = 4
    ) -> torch.Tensor:
        """Targets (``interval``, ``tau``: ``[M]`` shared by every clip, or ``[B, M]`` per clip) →
        ``[B·M, 3, s·H, s·W]``, clip-major. ``scale`` ≠ 4: the ×4 frame resampled to ×``scale``
        (bicubic, antialiased below 4) or, with the learned scale head and ``scale`` > 4, refined by it."""
        h, w = state.frames.shape[-2:]
        project = (
            not torch.is_grad_enabled()
            and state.frames.is_cuda
            and self.fusion.out_memory_format == torch.channels_last
            and self.decoder.inp.weight.shape == (192, 256, 1, 1)
            and self.decoder.inp.weight.dtype == torch.float32
            and torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") == torch.bfloat16
        )
        tau_m, indices, tokens, base = self._fuse_sources(state, interval, tau, project)
        learned_scale = self.scale_head is not None and scale > 4
        exposure = None
        if self.uses_exposure:  # (e, known) of the target's keyframes t and t + 1
            flat = state.exposure.flatten(0, 1)
            a, b = _select(flat, indices[0]), _select(flat, indices[1])
            exposure = torch.cat([a[:, :2], b[:, :2]], 1)
        if project:
            x = self.decoder._decode(
                tokens, tau_m, learned_scale, exposure, tokens.dtype, base if self.cfg.rgb_base else None
            )
        else:
            x = self.decoder(tokens, tau_m, return_features=learned_scale, exposure=exposure)
        if learned_scale:
            x, features = x
        if self.cfg.rgb_base and not project:
            x = base + x
        if scale != 4:
            size = (h * scale, w * scale)
            if learned_scale:
                with torch.autocast(state.frames.device.type, enabled=False):
                    return self.scale_head(features.float(), x, size)
            return torch.nn.functional.interpolate(x, size=size, mode="bicubic", antialias=scale < 4)
        return x
