"""Constant-memory streaming window inference and scene-cut-aware splitting for ObsSplat.

Holds at most ``encode_window`` (~20) LR input frames in RAM and GPU memory at any time while
producing bit-identical outputs to full-clip ``obssplat.upscale`` across untiled, tiled, and ROI
paths on GPU (Hopper, Blackwell, Ada, generic CUDA) and CPU (Grace ARM64, x86_64, PyTorch).
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable, Iterator

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from obssplat.api import (
    HALO,
    OVERLAP,
    SCALES,
    TILE,
    _output_frames,
    _pipelined_frames,
)
from obssplat.models.clip_model import CORE_SCALE, ClipModel, WindowShare, _pipeline_tail
from obssplat.runtime.tiled import blend_weights, tile_boxes
from obssplat.utils.device import is_modern_gpu

# Cheap downsampled frame size for scene-cut luma difference (matches prepare.py)
_CUT_PROBE_H = 64
_CUT_LOOKAHEAD = 6


def _luma_thumb(frame_rgb_u8: np.ndarray) -> np.ndarray:
    h, w = frame_rgb_u8.shape[:2]
    tw = max(8, int(round(w * _CUT_PROBE_H / max(1, h))))
    small = cv2.resize(frame_rgb_u8, (tw, _CUT_PROBE_H), interpolation=cv2.INTER_AREA)
    # BT.601 luma in [0, 255] float32
    return (
        0.299 * small[..., 0].astype(np.float32)
        + 0.587 * small[..., 1].astype(np.float32)
        + 0.114 * small[..., 2].astype(np.float32)
    )


def iter_shots_online(
    frames: Iterable[np.ndarray],
    *,
    cut_min: float = 18.0,
    cut_k: float = 6.0,
    lookahead: int = _CUT_LOOKAHEAD,
) -> Iterator[Iterator[np.ndarray]]:
    """Splits an incoming frame stream into shots online using a bounded ``2*lookahead`` buffer.

    Yields one sub-iterator per detected shot (or yields lists/iterators without holding full shots
    in memory). A hard cut is declared at frame ``j`` when the luma MAE ``diff[j]`` exceeds
    ``max(cut_min, cut_k * local_median)`` over the surrounding ``[-lookahead, +lookahead]`` window.
    """
    it = iter(frames)
    buf_frames: deque[np.ndarray] = deque()
    buf_diffs: deque[float] = deque()
    past_diffs: deque[float] = deque(maxlen=lookahead)
    prev_thumb: np.ndarray | None = None
    eof = False

    def _fill(target: int) -> None:
        nonlocal prev_thumb, eof
        while not eof and len(buf_frames) < target:
            try:
                fr = next(it)
            except StopIteration:
                eof = True
                break
            thumb = _luma_thumb(fr)
            diff = 0.0 if prev_thumb is None else float(np.mean(np.abs(thumb - prev_thumb)))
            prev_thumb = thumb
            buf_frames.append(fr)
            buf_diffs.append(diff)

    _fill(lookahead + 1)
    if not buf_frames:
        return

    # Track whether the head of buf_frames is the start of a new shot (skip cut test on frame 0 of a shot)
    while buf_frames:
        shot_frames_emitted = 0

        def _shot_gen() -> Iterator[np.ndarray]:
            nonlocal shot_frames_emitted
            while True:
                _fill(lookahead + 1)
                if not buf_frames:
                    return
                if shot_frames_emitted > 0:
                    cur_diff = buf_diffs[0]
                    # Neighboring diffs: up to `lookahead` before + up to `lookahead` after
                    nb = list(past_diffs) + list(buf_diffs)[1 : 1 + lookahead]
                    med = float(np.median(nb)) if nb else 0.0
                    if cur_diff > max(cut_min, cut_k * med):
                        # Hard scene cut right before buf_frames[0]: end current shot, keep frame for next shot.
                        past_diffs.clear()
                        return
                fr = buf_frames.popleft()
                d = buf_diffs.popleft()
                if shot_frames_emitted > 0:
                    past_diffs.append(d)
                shot_frames_emitted += 1
                yield fr

        gen = _shot_gen()
        yield gen
        # Drain in case caller broke out early (keeps outer loop consistent)
        for _ in gen:
            pass


def _encode_window_cpu_shared(
    model: ClipModel,
    win_frames: torch.Tensor,
    w0: int,
    w1: int,
    win_exp: torch.Tensor | None,
    share: WindowShare,
    intervals: tuple[int, int] | None,
):
    """Exact CPU ``WindowShare`` encode operating only on the local window slice ``[w0, w1)``."""
    window = win_frames.unsqueeze(0)
    exp = None if win_exp is None else win_exp.unsqueeze(0)

    def flows_of(a: int, b: int):
        return model.flow(win_frames[a - w0 : b - w0].unsqueeze(0))

    def shallow_of(a: int, b: int) -> torch.Tensor:
        part = win_frames[a - w0 : b - w0].unsqueeze(0)
        e_in = None if win_exp is None else win_exp[a - w0 : b - w0].unsqueeze(0)
        e = model._exposure_inputs(part, e_in)
        cond = None if e is None else model._exposure_maps(e, part.shape[-2:])
        return model.encoder.shallow(part, cond)

    flows = share.flows(flows_of, w0, w1)
    shallow = share.shallow(shallow_of, w0, w1)
    return model.encode(window, flows=flows, exposure=exp, shallow=shallow, intervals=intervals)


def _render_window_untiled(
    model: ClipModel,
    win_frames: torch.Tensor,
    win_exp: torch.Tensor | None,
    w0: int,
    w1: int,
    own0: int,
    own1: int,
    total_out: int | None,
    is_last_window: bool,
    space_scale: int,
    time_scale: int,
    share: WindowShare | None,
) -> Iterator[torch.Tensor]:
    dev = win_frames.device
    h, w = win_frames.shape[-2:]
    end_n = own1 * time_scale if total_out is None else min(own1 * time_scale, total_out)
    n = torch.arange(own0 * time_scale, end_n, device=dev)
    if len(n) == 0:
        return
    interval = n // time_scale - w0
    tau = (n % time_scale).float() / time_scale

    with model.autocast(dev):
        if share is not None:
            rendered = (int(interval.min()), int(interval.max()))
            state = _encode_window_cpu_shared(model, win_frames, w0, w1, win_exp, share, rendered)
        else:
            exp_in = None if win_exp is None else win_exp.unsqueeze(0)
            state = model.stream_encode(win_frames.unsqueeze(0), exp_in)

        chunk = model.render_batch_size(h, w, space_scale, len(tau))
        if (
            is_last_window
            and not model.pad_render_chunks
            and model.render_byte_budget is not None
            and win_frames.is_cuda
            and is_modern_gpu(dev)
        ):
            chunk = _pipeline_tail(
                len(tau), chunk, h * w, space_scale, model.render_chunk, model.render_byte_budget
            )
        for start in range(0, len(tau), chunk):
            stop = start + chunk
            if model.renders_scale(space_scale):
                yield model._render_padded(
                    state, interval[start:stop], tau[start:stop], time_scale, scale=space_scale
                )
                continue
            out = model._render_padded(state, interval[start:stop], tau[start:stop], time_scale)
            if space_scale != CORE_SCALE:
                out = F.interpolate(
                    out,
                    size=(h * space_scale, w * space_scale),
                    mode="bicubic",
                    antialias=space_scale < CORE_SCALE,
                )
            yield out
        del state


class _TilePlan:
    """Precomputed spatial tile boxes, blend weights, normalization map, and encoded contexts."""

    def __init__(self, h: int, w: int, scale: int, tile: int, overlap: int, halo: int, device: torch.device):
        self.h, self.w, self.s = h, w, scale
        boxes = tile_boxes(h, w, tile, overlap)
        weights = [blend_weights(b, h, w, scale, overlap, device) for b in boxes]
        norm = torch.zeros(h * scale, w * scale, device=device)
        for (y0, x0, y1, x1), wt in zip(boxes, weights, strict=True):
            norm[y0 * scale : y1 * scale, x0 * scale : x1 * scale] += wt
        if not bool((norm > 0).all()):
            raise RuntimeError("tile plan leaves output pixels uncovered")
        self.norm = norm
        self.contexts: dict[tuple[int, int, int, int], list] = {}
        for (y0, x0, y1, x1), wt in zip(boxes, weights, strict=True):
            ctx = (max(0, y0 - halo), max(0, x0 - halo), min(h, y1 + halo), min(w, x1 + halo))
            self.contexts.setdefault(ctx, []).append(((y0, x0, y1, x1), wt))


def _render_window_tiled(
    model: ClipModel,
    win_frames: torch.Tensor,
    win_exp: torch.Tensor | None,
    w0: int,
    own0: int,
    own1: int,
    total_out: int | None,
    space_scale: int,
    time_scale: int,
    plan: _TilePlan,
    max_group_bytes: int = 8 << 30,
) -> Iterator[torch.Tensor]:
    dev = win_frames.device
    s, h, w = plan.s, plan.h, plan.w
    end_n = own1 * time_scale if total_out is None else min(own1 * time_scale, total_out)
    n = torch.arange(own0 * time_scale, end_n, device=dev)
    if len(n) == 0:
        return
    interval = n // time_scale - w0
    tau = (n % time_scale).float() / time_scale
    group = max(1, int(max_group_bytes // (3 * h * s * w * s * 4)))
    exp_in = None if win_exp is None else win_exp.unsqueeze(0)

    with model.autocast(dev):
        for g0 in range(0, len(tau), group):
            iv, ta = interval[g0 : g0 + group], tau[g0 : g0 + group]
            out = torch.zeros(len(ta), 3, h * s, w * s, device=dev)
            for (cy0, cx0, cy1, cx1), members in plan.contexts.items():
                patch = win_frames[:, :, cy0:cy1, cx0:cx1].unsqueeze(0)
                if hasattr(model, "stream_encode"):
                    state = model.stream_encode(patch, exp_in)
                elif model.uses_exposure:
                    state = model.encode(patch, exposure=exp_in)
                else:
                    state = model.encode(patch)
                chunk = (
                    model.render_batch_size(cy1 - cy0, cx1 - cx0, s, len(ta))
                    if hasattr(model, "render_batch_size")
                    else model.render_chunk
                )
                for c0 in range(0, len(ta), chunk):
                    c1 = c0 + chunk
                    if model.renders_scale(s):
                        o = model._render_padded(state, iv[c0:c1], ta[c0:c1], time_scale, scale=s)
                    else:
                        o = model._render_padded(state, iv[c0:c1], ta[c0:c1], time_scale)
                        if s != CORE_SCALE:
                            o = F.interpolate(
                                o,
                                size=((cy1 - cy0) * s, (cx1 - cx0) * s),
                                mode="bicubic",
                                antialias=s < CORE_SCALE,
                            )
                    for (y0, x0, y1, x1), wt in members:
                        oy, ox = (y0 - cy0) * s, (x0 - cx0) * s
                        crop = o[:, :, oy : oy + (y1 - y0) * s, ox : ox + (x1 - x0) * s]
                        out[c0:c1, :, y0 * s : y1 * s, x0 * s : x1 * s] += crop.float() * wt
                del state
            yield out / plan.norm


def _prepare_window_exposure(
    exposure: float | np.ndarray | torch.Tensor | None,
    w0: int,
    w1: int,
    device: torch.device,
) -> torch.Tensor | None:
    if exposure is None:
        return None
    if isinstance(exposure, (int, float)):
        e = torch.full((w1 - w0,), float(exposure), dtype=torch.float32)
    else:
        arr = torch.as_tensor(exposure, dtype=torch.float32)
        if arr.ndim == 0:
            e = arr.expand(w1 - w0)
        else:
            e = arr[w0:w1]
            if len(e) < w1 - w0 and len(e) > 0:
                e = torch.cat([e, e[-1:].expand((w1 - w0) - len(e))])
    if bool(((e <= 0) | (e > 1)).any()):
        raise ValueError("exposure is the fraction of the frame interval the shutter was open: 0 < e <= 1")
    return torch.stack([e, torch.ones_like(e)], 1).to(device)


@torch.no_grad()
def _upscale_single_shot_stream(
    model: ClipModel,
    frames: Iterable[np.ndarray],
    scale: int,
    time_scale: int,
    *,
    exposure: float | np.ndarray | torch.Tensor | None = None,
    roi: tuple[int, int, int, int] | None = None,
    tile: int = TILE,
    overlap: int = OVERLAP,
    halo: int = HALO,
    exposure_offset: int = 0,
) -> Iterator[np.ndarray]:
    """Constant-memory streaming upscale for one contiguous shot (bit-exact with ``obssplat.upscale``)."""
    device = next(model.parameters()).device
    win = model.encode_window
    left, right = model.halo()
    owned = model.owned_frames() if win is not None else None
    use_pipeline = device.type == "cuda" and is_modern_gpu(device)

    ring: deque[np.ndarray] = deque()
    buf_start = 0
    buf_end = 0
    next_own0 = 0
    orig_h = orig_w = 0
    roi_crop: tuple[int, int, int, int] | None = None
    roi_out_slice: tuple[int, int, int, int] | None = None
    tile_plan: _TilePlan | None = None
    use_tiled = False
    cpu_share: WindowShare | None = None

    def _validate_and_crop(fr: np.ndarray) -> np.ndarray:
        nonlocal orig_h, orig_w, roi_crop, roi_out_slice, tile_plan, use_tiled
        if fr.dtype != np.uint8 or fr.ndim != 3 or fr.shape[2] != 3:
            raise ValueError(f"each frame must be [H, W, 3] uint8 RGB, got {fr.shape} {fr.dtype}")
        if orig_h == 0:
            orig_h, orig_w = fr.shape[:2]
            if roi is not None:
                y0, x0, y1, x1 = roi
                if not (0 <= y0 < y1 <= orig_h and 0 <= x0 < x1 <= orig_w):
                    raise ValueError(f"ROI {roi} outside the {orig_h}x{orig_w} frame")
                cy0, cx0 = max(0, y0 - halo), max(0, x0 - halo)
                cy1, cx1 = min(orig_h, y1 + halo), min(orig_w, x1 + halo)
                roi_crop = (cy0, cx0, cy1, cx1)
                oy, ox = (y0 - cy0) * scale, (x0 - cx0) * scale
                roi_out_slice = (oy, ox, oy + (y1 - y0) * scale, ox + (x1 - x0) * scale)
                eff_h, eff_w = cy1 - cy0, cx1 - cx0
            else:
                eff_h, eff_w = orig_h, orig_w
            use_tiled = max(eff_h, eff_w) > tile
            if use_tiled:
                tile_plan = _TilePlan(eff_h, eff_w, scale, tile, overlap, halo, device)
        elif fr.shape[:2] != (orig_h, orig_w):
            raise ValueError(f"frame shape {fr.shape[:2]} != expected {(orig_h, orig_w)}")
        if roi_crop is not None:
            cy0, cx0, cy1, cx1 = roi_crop
            return np.ascontiguousarray(fr[cy0:cy1, cx0:cx1])
        return np.ascontiguousarray(fr)

    def _emit_window(
        w0: int,
        w1: int,
        own0: int,
        own1: int,
        total_out: int | None,
        is_last: bool,
        multi_window: bool,
    ) -> Iterator[np.ndarray]:
        nonlocal cpu_share
        # Slice window frames from ring buffer [buf_start, buf_end)
        rel0, rel1 = w0 - buf_start, w1 - buf_start
        assert 0 <= rel0 < rel1 <= len(ring), f"ring slice [{rel0}:{rel1}] out of range (len={len(ring)})"
        win_np = np.stack([ring[i] for i in range(rel0, rel1)], axis=0)
        win_t = torch.from_numpy(win_np).to(device).permute(0, 3, 1, 2).float().div_(255.0)
        win_exp = _prepare_window_exposure(exposure, exposure_offset + w0, exposure_offset + w1, device)

        if (
            not use_tiled
            and multi_window
            and model.share_windows
            and hasattr(model, "encode_shared")
            and device.type == "cpu"
        ):
            if cpu_share is None:
                cpu_share = WindowShare()
            share_arg = cpu_share
        else:
            share_arg = None

        if use_tiled:
            assert tile_plan is not None
            raw_chunks = _render_window_tiled(
                model, win_t, win_exp, w0, own0, own1, total_out, scale, time_scale, tile_plan
            )
        else:
            raw_chunks = _render_window_untiled(
                model,
                win_t,
                win_exp,
                w0,
                w1,
                own0,
                own1,
                total_out,
                is_last,
                scale,
                time_scale,
                share_arg,
            )

        if roi_out_slice is not None:
            oy0, ox0, oy1, ox1 = roi_out_slice
            chunks = (c[:, :, oy0:oy1, ox0:ox1] for c in raw_chunks)
        else:
            chunks = raw_chunks

        if use_pipeline:
            yield from _pipelined_frames(chunks, device)
        else:
            for chunk in chunks:
                yield _output_frames(chunk)

    for raw_frame in frames:
        cropped = _validate_and_crop(raw_frame)
        ring.append(cropped)
        buf_end += 1

        if win is not None and owned is not None:
            # Emit full interior windows once we know num_in > win and future halo frames are buffered.
            while buf_end > win and buf_end >= next_own0 + owned + right:
                e = next_own0 + owned
                w0 = max(0, next_own0 - left)
                w1 = max(e + right, w0 + win)
                yield from _emit_window(
                    w0, w1, next_own0, e, total_out=None, is_last=False, multi_window=True
                )
                next_own0 = e
                # Retain frames needed by BOTH the next interior window (next_own0 - left) and any EOF tail (buf_end - win).
                keep_from = min(max(0, next_own0 - left), max(0, buf_end - win))
                while buf_start < keep_from:
                    ring.popleft()
                    buf_start += 1
            if next_own0 > 0:
                keep_from = min(max(0, next_own0 - left), max(0, buf_end - win))
                while buf_start < keep_from:
                    ring.popleft()
                    buf_start += 1

    # End of shot: num_in == buf_end
    num_in = buf_end
    if num_in == 0:
        return
    if num_in == 1:
        # Degenerate 1-frame shot (can occur on rapid cuts): upscale spatially via a static 2-frame pair.
        ring.append(ring[0])
        out_chunks = list(_emit_window(0, 2, 0, 1, total_out=1, is_last=True, multi_window=False))
        for c in out_chunks:
            yield c[:1]
        return

    total_out = (num_in - 1) * time_scale + 1
    if win is None or num_in <= win:
        yield from _emit_window(0, num_in, 0, num_in, total_out=total_out, is_last=True, multi_window=False)
        return

    assert owned is not None
    # Flush all remaining tail windows with the exact ClipModel.windows(num_in) formula.
    while next_own0 < num_in:
        e = min(next_own0 + owned, num_in)
        w0 = max(0, min(next_own0 - left, num_in - win))
        w1 = min(num_in, max(e + right, w0 + win))
        yield from _emit_window(
            w0, w1, next_own0, e, total_out=total_out, is_last=(e == num_in), multi_window=True
        )
        next_own0 = e


@torch.no_grad()
def upscale_stream(
    model: ClipModel,
    frames: Iterable[np.ndarray],
    scale: int = 4,
    time_scale: int = 1,
    *,
    exposure: float | np.ndarray | torch.Tensor | None = None,
    roi: tuple[int, int, int, int] | None = None,
    tile: int = TILE,
    overlap: int = OVERLAP,
    halo: int = HALO,
    scene_cut: bool | str = "auto",
    scene_cut_threshold: float = 18.0,
    on_progress: Callable[[int], None] | None = None,
) -> Iterator[np.ndarray]:
    """Constant-memory streaming video super-resolution from any iterable of uint8 RGB frames.

    Parameters
    ----------
    scene_cut:
        ``"auto"`` enables scene-cut splitting when ``time_scale > 1`` (eliminating ghosted
        interpolated frames across hard cuts while preserving exact output frame count
        ``(T - 1) * time_scale + 1`` and audio sync). Pass ``True`` or ``False`` to force.
    on_progress:
        Optional callback invoked with the cumulative number of emitted output frames after each chunk.
    """
    if scale not in SCALES:
        raise ValueError(f"scale must be one of {SCALES}, got {scale}")
    if time_scale < 1:
        raise ValueError(f"time_scale must be at least 1, got {time_scale}")
    if scene_cut == "auto":
        use_cuts = time_scale > 1
    elif isinstance(scene_cut, bool):
        use_cuts = scene_cut
    else:
        raise ValueError(f"scene_cut must be 'auto', True, or False, got {scene_cut!r}")

    emitted = 0

    def _emit(chunk: np.ndarray) -> np.ndarray:
        nonlocal emitted
        emitted += len(chunk)
        if on_progress is not None:
            on_progress(emitted)
        return chunk

    if not use_cuts:
        count = 0

        def _counting(it: Iterable[np.ndarray]) -> Iterator[np.ndarray]:
            nonlocal count
            for fr in it:
                count += 1
                yield fr

        for chunk in _upscale_single_shot_stream(
            model,
            _counting(frames),
            scale,
            time_scale,
            exposure=exposure,
            roi=roi,
            tile=tile,
            overlap=overlap,
            halo=halo,
        ):
            yield _emit(chunk)
        if count < 2:
            raise ValueError("at least two input frames are needed")
        return

    # Scene-cut-aware streaming: split at hard cuts and hold boundary frames across the cut interval
    # so total output count stays exactly (T - 1) * time_scale + 1 with zero blended ghost frames.
    total_input_frames = 0
    prev_last_out: np.ndarray | None = None
    cut_hold_prev = (time_scale - 1) // 2
    cut_hold_next = (time_scale - 1) - cut_hold_prev

    for shot_iter in iter_shots_online(frames, cut_min=scene_cut_threshold):
        shot_start_idx = total_input_frames
        shot_count = 0

        def _counted_shot(it: Iterator[np.ndarray] = shot_iter) -> Iterator[np.ndarray]:
            nonlocal shot_count, total_input_frames
            for fr in it:
                shot_count += 1
                total_input_frames += 1
                yield fr

        first_chunk_of_shot = True
        last_frame_of_shot: np.ndarray | None = None
        for chunk in _upscale_single_shot_stream(
            model,
            _counted_shot(),
            scale,
            time_scale,
            exposure=exposure,
            roi=roi,
            tile=tile,
            overlap=overlap,
            halo=halo,
            exposure_offset=shot_start_idx,
        ):
            if first_chunk_of_shot and prev_last_out is not None and time_scale > 1:
                # Emit crisp hold frames across the hard cut instead of morphed interpolation
                bridge = []
                if cut_hold_prev > 0:
                    bridge.append(np.repeat(prev_last_out[None], cut_hold_prev, axis=0))
                if cut_hold_next > 0:
                    bridge.append(np.repeat(chunk[0:1], cut_hold_next, axis=0))
                if bridge:
                    yield _emit(np.concatenate(bridge, axis=0))
            first_chunk_of_shot = False
            last_frame_of_shot = chunk[-1]
            yield _emit(chunk)
        if last_frame_of_shot is not None:
            prev_last_out = last_frame_of_shot

    if total_input_frames < 2:
        raise ValueError("at least two input frames are needed")
