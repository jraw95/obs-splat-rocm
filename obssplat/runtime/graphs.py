# SPDX-License-Identifier: Apache-2.0
"""Replay the fixed-shape window encode of small frames as a CUDA graph.

A streaming window of a small LR clip launches thousands of short kernels (RAFT updates, RVRT
blocks, guided alignment, heads); on frames of a few hundred pixels the host spends longer issuing
them than the GPU spends running them. ``EncodeGraphs`` records the launch sequence of
``model.encode`` once per input signature (shape, strides, dtype, exposure, autocast and kernel
selection) and replays it for every later window with that signature.

Each replay overwrites the graph inputs, including any explicitly supplied shallow feature
prefix from the preceding window of the same video. The prefix shape and owned frame range
are part of the signature. No values computed on a previous video call are reused. The first window with a
new signature runs eagerly (kernel compilation, autotuning and library heuristics happen there,
never during capture) and its result is the one used; the graph is recorded right after it.

The returned state lives in the graph's buffers: it is valid until the next replay of the same
graph, which the streaming loops (``ClipModel.video``, ``tiled_video``) guarantee by encoding one
window at a time on one stream.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

import torch

from obssplat.utils.device import is_rocm

# Frames of at most one tiled-video tile with its halo (448 + 2 * 16 LR px per side). Even
# there RAFT's 1/8-resolution updates and the per-layer launches leave the GPU idle.
MAX_FRAME_PIXELS = 480 * 480
# Bound on the frames of one recorded window (graph memory grows with it).
MAX_WINDOW_PIXELS = 3 << 20
MAX_GRAPHS = 4


def kernel_selection() -> tuple:
    """The process-wide implementation switches ``encode`` reads (see ``api.configure_runtime``)."""
    from obssplat.models import fusion
    from obssplat.models.encoders.rvrt import layers
    from obssplat.models.encoders.rvrt import model as rvrt_model
    from obssplat.models.flow import raft
    from obssplat.models.splat import ops as splat_ops

    return (
        id(layers._fused_body),
        layers._attention_impl,
        layers._grid_attention,
        id(rvrt_model._plane_conv),
        rvrt_model._batched_inputs,
        id(rvrt_model._iart_pair),
        raft._PRECISION,
        id(fusion._fused_tokens),
        id(fusion._splat_tokens),
        splat_ops._impl,
    )


def _signature(t: torch.Tensor | None) -> tuple | None:
    if t is None:
        return None
    return (tuple(t.shape), t.stride(), t.dtype, t.device)


@dataclass
class _Entry:
    graph: torch.cuda.CUDAGraph | None
    frames: torch.Tensor | None = None
    exposure: torch.Tensor | None = None
    state: Any = None
    prefix: torch.Tensor | None = None


def _static_like(t: torch.Tensor) -> torch.Tensor:
    """A buffer with the shape and strides (hence the kernel choices) of ``t``."""
    return torch.empty_strided(t.shape, t.stride(), dtype=t.dtype, device=t.device)


def _encode(model, frames, exposure, prefix, owned):
    if owned is not None:
        return model._encode_overlap(frames, exposure, prefix, owned)
    return model.encode(frames, exposure=exposure) if model.uses_exposure else model.encode(frames)


class EncodeGraphs:
    """Per-model cache of recorded window encodes, least recently used first out."""

    def __init__(self, max_graphs: int | None = None):
        if max_graphs is None:
            max_graphs = 1 if is_rocm() else MAX_GRAPHS
        self.max_graphs = max_graphs
        self._entries: OrderedDict[tuple, _Entry] = OrderedDict()
        self._pools: dict[torch.device, tuple[int, int]] = {}

    def clear(self) -> None:
        self._entries.clear()
        self._pools.clear()

    def __len__(self) -> int:
        return sum(e.graph is not None for e in self._entries.values())

    @staticmethod
    def eligible(model: torch.nn.Module, frames: torch.Tensor) -> bool:
        if not (frames.is_cuda and frames.ndim == 5 and frames.shape[0] == 1):
            return False
        if model.training or torch.is_grad_enabled() or torch.cuda.is_current_stream_capturing():
            return False
        t, h, w = frames.shape[1], frames.shape[-2], frames.shape[-1]
        return h * w <= MAX_FRAME_PIXELS and t * h * w <= MAX_WINDOW_PIXELS

    def __call__(
        self,
        model: torch.nn.Module,
        frames: torch.Tensor,
        exposure: torch.Tensor | None,
        *,
        prefix: torch.Tensor | None = None,
        owned: tuple[int, int] | None = None,
    ):
        """Replay encode, or the overlap variant for an explicit window-local ownership range."""
        if not self.eligible(model, frames):
            return _encode(model, frames, exposure, prefix, owned)
        key = (
            _signature(frames),
            model.uses_exposure,
            _signature(exposure),
            owned,
            _signature(prefix),
            torch.is_autocast_enabled("cuda"),
            torch.get_autocast_dtype("cuda"),
            kernel_selection(),
        )
        entry = self._entries.get(key)
        if entry is None:
            while len(self._entries) >= self.max_graphs:
                self._entries.popitem(last=False)
                if is_rocm(frames.device):
                    torch.cuda.empty_cache()
            state = _encode(model, frames, exposure, prefix, owned)
            with torch.cuda.device(frames.device):
                pool = self._pools.get(frames.device)
                if pool is None:
                    pool = torch.cuda.graph_pool_handle()
                    self._pools[frames.device] = pool
                self._entries[key] = self._record(model, frames, exposure, pool, prefix, owned)
            return state
        self._entries.move_to_end(key)
        if entry.graph is None:  # not capturable: stays eager
            return _encode(model, frames, exposure, prefix, owned)
        with torch.cuda.device(frames.device):
            entry.frames.copy_(frames)
            if entry.exposure is not None:
                entry.exposure.copy_(exposure)
            if prefix is not None:
                # Snapshot the previous window before replay reuses its buffers.
                entry.prefix.copy_(prefix)
            entry.graph.replay()
        return entry.state

    @staticmethod
    def _record(model, frames: torch.Tensor, exposure: torch.Tensor | None, pool, prefix, owned) -> _Entry:
        static = _static_like(frames)
        static.copy_(frames)
        static_exp = None
        if model.uses_exposure and exposure is not None:
            static_exp = _static_like(exposure)
            static_exp.copy_(exposure)
        static_prefix = prefix.clone() if prefix is not None else None
        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(graph, pool=pool):
                state = _encode(model, static, static_exp, static_prefix, owned)
        except Exception:  # an op that cannot be recorded (or OOM): keep this signature eager
            torch.cuda.synchronize(frames.device)
            torch.cuda.empty_cache()
            return _Entry(None)
        return _Entry(graph, static, static_exp, state, static_prefix)
