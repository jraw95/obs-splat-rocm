"""Python API: load the model, upscale frames.

    import obssplat

    model = obssplat.load_model("obssplat.safetensors")
    for chunk in obssplat.upscale(model, frames, scale=4, time_scale=2):  # frames: [T, H, W, 3] uint8
        ...  # chunk: [n, s·H, s·W, 3] uint8 RGB, in output order

Output frame n of a clip with T input frames is the instant n / time_scale in input-frame units; a clip
gives (T − 1) · time_scale + 1 frames.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch

from obssplat.models.obssplat import ObsSplat
from obssplat.runtime.tiled import roi_video, tiled_video
from obssplat.utils import precision
from obssplat.utils.device import is_modern_gpu, nvidia_capability
from obssplat.weights import read_config, read_state_dict, resolve_weights

SCALES = (2, 4, 6, 8)
TILE, OVERLAP, HALO = 448, 32, 16


def configure_runtime(model: ObsSplat) -> None:
    """The CUDA kernels and memory layout the released model was evaluated with (process-wide)."""
    from obssplat.models import fusion
    from obssplat.models.decoders import scale_head
    from obssplat.models.encoders.rvrt import deform_attn, layers
    from obssplat.models.encoders.rvrt import model as rvrt_model
    from obssplat.models.flow import raft
    from obssplat.models.motion import trajectory
    from obssplat.models.splat import ops as splat_ops

    # The eager renderer accepts a variable-size final batch. Static-shape callers can
    # opt into padding, but duplicating targets wastes full splat and decoder passes.
    model.pad_render_chunks = False
    model.render_chunk = 64
    # Reserve most device memory for the encoded window, tile accumulator and workspaces.
    device = next(model.parameters()).device
    props = torch.cuda.get_device_properties(device)
    model.render_byte_budget = props.total_memory // 4
    # The Ampere, Ada and Blackwell scale heads keep the FP32 MLP in registers. A smaller
    # per-pixel allowance lets us amortize dispatch over more output frames.
    capability = nvidia_capability(device)
    model.scale_head_bytes_per_pixel = {
        (8, 0): 256,
        (8, 6): 256,
        (8, 9): 256,
        (12, 0): 512,
    }.get(capability, 1024)
    # The fused 192-channel decoder can amortize launches across larger batches.
    # Otherwise budget for three BF16 maps (skip, conv input and output) in L2.
    model.core_cache_tokens = 0
    if capability in ((8, 0), (8, 6), (8, 9)) and model.cfg.decoder_width != 192:
        model.core_cache_tokens = getattr(props, "L2_cache_size", 0) // (3 * 2 * model.cfg.decoder_width)
    from obssplat.utils.device import is_rocm

    # On AMD ROCm/MIOpen (especially RDNA 4 gfx1201), NCHW BF16 conv2d is 2-3x faster
    # than channels_last and avoids internal batched_transpose fallbacks.
    if not is_rocm(device):
        model.to(memory_format=torch.channels_last)
    for module in model.modules():
        if hasattr(module, "out_memory_format"):
            module.out_memory_format = torch.channels_last
    layers.set_attention_impl("triton")
    layers.set_fused_norm(True)
    layers.set_native_norms(False)
    layers.set_native_flow_warp(False)
    splat_ops.set_impl("triton")
    trajectory.set_sample_impl("aten")
    fusion.set_tokens_impl("triton")
    rvrt_model.set_batched_inputs(True)
    rvrt_model.set_paired_warps(True)
    rvrt_model.set_bf16_attention_operands(False)
    raft.set_precision("bf16")
    raft.set_lookup_impl("aten")
    deform_attn.set_cpu_impl("reference")
    scale_head.set_cpu_impl("reference")
    # Small windows are launch-bound: replay their recorded encode (inputs copied in per window).
    from obssplat.runtime.graphs import EncodeGraphs

    model._encode_graphs = EncodeGraphs()


def configure_cpu_runtime(model: ObsSplat) -> None:
    """CPU runtime defaults (process-wide): CPU-native ops (Grace or x86) and optional thread override."""
    from obssplat.cpu import ext as cpu_ext
    from obssplat.cpu import modules as cpu_modules
    from obssplat.models import fusion
    from obssplat.models.decoders import scale_head
    from obssplat.models.encoders.rvrt import deform_attn, layers
    from obssplat.models.encoders.rvrt import model as rvrt_model
    from obssplat.models.flow import raft
    from obssplat.models.motion import trajectory
    from obssplat.models.splat import ops as splat_ops
    from obssplat.runtime import cpu_conv

    threads = os.environ.get("TORCH_NUM_THREADS") or os.environ.get("OMP_NUM_THREADS")
    if threads is not None and threads.isdigit() and int(threads) > 0:
        torch.set_num_threads(int(threads))
    layers.set_fused_norm(False)
    rvrt_model.set_paired_warps(False)
    rvrt_model.set_batched_inputs(True)
    fusion.set_tokens_impl("aten")
    raft.set_precision("fp32")
    model.pad_render_chunks = False
    if not cpu_ext.is_available():
        layers.set_attention_impl("sdpa")
        layers.set_native_norms(False)
        layers.set_native_flow_warp(False)
        splat_ops.set_impl("reference")
        trajectory.set_sample_impl("aten")
        rvrt_model.set_bf16_attention_operands(False)
        raft.set_lookup_impl("aten")
        deform_attn.set_cpu_impl("reference")
        scale_head.set_cpu_impl("reference")
        if cpu_ext.x86_isa():
            layers.set_native_norms(True)
            cpu_modules.use_x86_stl(model.encoder.rvrt)
            cpu_modules.use_x86_winograd_inputs(model.encoder.rvrt)
            cpu_modules.use_x86_motion(model.motion)
            if model.fusion.embed_ch % 32 == 0:
                cpu_modules.use_native_fusion(model.fusion)
            if model.scale_head is not None:
                from obssplat.cpu import ops

                # Keep the small LR input projection in FP32 on x86. Pack the
                # HR hidden matrix only; the RGB output layer also stays FP32.
                head = model.scale_head
                head.bf16_w1 = ops.pack_linear_bf16(head.mlp[1].weight)
                scale_head.set_cpu_impl("native_bf16")
            if model.cfg.decoder_width % 32 == 0:
                cpu_modules.use_winograd_decoder(model.decoder)
            splat_ops.set_impl("native")
            deform_attn.set_cpu_impl("native")
            rvrt_model.set_bf16_attention_operands(True)
            # Guided deformable attention: the projections hand off their BF16
            # results directly; sampling, offsets and reductions remain FP32.
            for gda in model.encoder.rvrt.deform_align.values():
                cpu_modules.use_x86_offsets(gda)
                cpu_modules.use_bf16_linears(gda.mlp)
                for projection in (gda.proj_q, gda.proj_k, gda.proj_v, gda.proj):
                    cpu_modules.use_bf16_linears(projection)
                if gda.implicit is not None:
                    cpu_modules.use_bf16_linears(gda.implicit)
                    cpu_modules.use_native_implicit_warp(gda.implicit, bf16_kv=True)
            raft.set_lookup_impl("native")
            cpu_modules.use_native_raft_gru(model.flow.raft, native_gates=True)
            cpu_modules.use_caching_allocator()
        return

    layers.set_attention_impl("native")
    layers.set_native_norms(True)  # the encoder stages' input / output LayerNorms in one FP32 pass each
    layers.set_native_flow_warp(True)  # the propagation's flow composition: bilinear warps in one FP32 pass
    splat_ops.set_impl("native")
    trajectory.set_sample_impl("native")
    rvrt_model.set_bf16_attention_operands(True)  # GDA q / k / v in BF16, as under BF16 autocast
    raft.set_lookup_impl("native")
    cpu_conv.use_cpu_conv(model)
    # NNPACK cannot initialise here (no CPU topology): skip its probe (and its warning) on every conv
    torch.backends.nnpack.set_flags(False)
    # fused C++ kernels (compiled on first use)
    deform_attn.set_cpu_impl("native")
    scale_head.set_cpu_impl("native")
    cpu_modules.use_native_modules(model)
    # SetFusion: tokens, the 1 × 1 MLP, the set reductions and the RGB base in one FP32 pass
    cpu_modules.use_native_fusion(model)
    # window attention: the relative-position biases of the full windows packed once (FP32 [heads, N, N])
    cpu_modules.use_native_window_bias(model)
    # the S2D decoder's convolutions in BF16 with FP32 accumulation (as in the released model's BF16
    # autocast; its output is the residual on top of the FP32 RGB base)
    cpu_modules.use_bf16_convs(model.decoder)
    # the decoder blocks' 3 x 3 convolutions by Winograd F(2x2, 3x3) (BF16 GEMMs on the transformed operands)
    cpu_modules.use_winograd_decoder(model.decoder)
    # RAFT's stride-1 convolutions (feature / context encoders, update block, mask head), as in RAFT's
    # BF16 mixed precision; the correlation volume, its lookup and the coordinates stay FP32
    cpu_modules.use_bf16_convs(model.flow)
    # the context's share of the GRU convs once per call; the gates' arithmetic in two native passes per ConvGRU
    cpu_modules.use_native_raft_gru(model.flow.raft, native_gates=True)
    # the encoder's transformer layers (window attention qkv / proj, MLP, residual linears) in BF16
    # with FP32 accumulation, as under the released model's BF16 autocast
    rvrt = model.encoder.rvrt
    for stage in (rvrt.feat_extract, *rvrt.backbone.values(), rvrt.reconstruction):
        cpu_modules.use_bf16_linears(stage.blocks)
        cpu_modules.use_bf16_conv_in(stage, rvrt.cfg.dim)
        # its 3 x 3 input convolution by Winograd F(2x2, 3x3) (BF16 GEMMs on the transformed operands)
        cpu_modules.use_winograd_conv_in(stage)
    # guided deformable attention: projections and MLP, IART alignment projections, offset convs (the
    # sampling positions computed from them stay FP32)
    cpu_modules.use_bf16_linears(rvrt.deform_align)
    # IART alignment: keys / values projected once per source pixel (+ per-tap constants), fused attention
    cpu_modules.use_native_implicit_warp(rvrt.deform_align, bf16_kv=True)
    for gda in rvrt.deform_align.values():  # offset convs (the positions themselves are FP32)
        cpu_modules.use_bf16_convs(gda.conv_offset)
        # the IART-aligned features reach that first BF16 convolution in BF16 (the rounding it applies)
        gda.native_bf16_warped = type(gda.conv_offset[0]) is cpu_modules.BF16Conv2d
    # the heads' hidden convolutions in BF16 with FP32 accumulation, as under the released model's BF16 autocast:
    # the motion head's trunk and the payload head (the trajectory and visibility output convolutions stay FP32)
    cpu_modules.use_bf16_convs(model.motion.trunk)
    cpu_modules.use_bf16_convs(model.payload.payload)
    # the learned scale head's projection and hidden layer in BF16 (FP32 accumulation), as under BF16 autocast
    cpu_modules.use_bf16_scale_head(model.scale_head)
    # the encoder's output 1 × 1 convolution in BF16 (FP32 accumulation; LeakyReLU in its store), as the encoder
    cpu_modules.use_bf16_convs(model.encoder.rvrt.conv_before_upsampler)
    # the remaining FP32 3 × 3 convolutions (motion head outputs, ...): native FP32 direct convolution
    cpu_modules.use_native_fp32_convs(model)
    # large tensor blocks are kept and reused instead of being unmapped and page-faulted in again on every op
    cpu_modules.use_caching_allocator()


def load_model(
    weights: str | os.PathLike | None = None,
    device: str | torch.device = "cuda",
    *,
    lora: (
        str
        | os.PathLike
        | tuple[str | os.PathLike, float]
        | Sequence[str | os.PathLike | tuple[str | os.PathLike, float]]
        | None
    ) = None,
    lora_scale: float = 1.0,
) -> ObsSplat:
    """The model of an ObsSplat weights file (``weights``, else ``$OBSSPLAT_WEIGHTS``), in eval mode on
    ``device``, with IEEE FP32 enforced (no TF32).

    Optional ``lora`` accepts one or more ``obssplat_lora`` adapter paths (``"path"``, ``"path:scale"``,
    or ``(path, scale)``). Adapters are algebraically merged into the FP32 ``state_dict`` *before*
    runtime kernel packing, preserving full native inference speed with zero overhead.
    """
    path = resolve_weights(weights)
    device = torch.device(device)
    precision.use_ieee_fp32()
    if device.type == "cuda":
        precision.check_fp32(device)
    cfg = read_config(path)
    state = read_state_dict(path)
    if lora is not None and not (isinstance(lora, (list, tuple)) and len(lora) == 0):
        from obssplat.lora import apply_lora_adapters

        state = apply_lora_adapters(state, cfg, lora, default_scale=lora_scale)
    model = ObsSplat(cfg)
    model.load_state_dict(state)
    model = model.to(device).eval().requires_grad_(False)
    if device.type == "cuda":
        configure_runtime(model)
    elif device.type == "cpu":
        configure_cpu_runtime(model)
    return model


def _to_tensor(frames: np.ndarray | torch.Tensor, device: torch.device) -> torch.Tensor:
    """``[T, H, W, 3]`` uint8 RGB (NumPy or torch) → ``[T, 3, H, W]`` uint8 on ``device``."""
    x = torch.from_numpy(np.ascontiguousarray(frames)) if isinstance(frames, np.ndarray) else frames
    if x.dtype != torch.uint8 or x.ndim != 4 or x.shape[-1] != 3:
        raise ValueError(f"frames must be [T, H, W, 3] uint8 RGB, got {tuple(x.shape)} {x.dtype}")
    if x.shape[0] < 2:
        raise ValueError("at least two input frames are needed")
    # The first encode consumes the upload on the same stream. Let the host
    # enqueue it without waiting for PCIe (especially for pinned inputs).
    async_upload = (
        x.device.type == "cpu"
        and device.type == "cuda"
        and is_modern_gpu(device)
    )
    return x.to(device, non_blocking=async_upload).permute(0, 3, 1, 2)


def _exposure_tensor(exposure, num_frames: int, device: torch.device) -> torch.Tensor | None:
    """None (unknown), a float e in (0, 1] for every frame, or per-frame e ``[T]`` → ``[T, 2]`` (e, known)."""
    if exposure is None:
        return None
    e = torch.as_tensor(exposure, dtype=torch.float32)
    e = e.expand(num_frames) if e.ndim == 0 else e
    if e.shape != (num_frames,):
        raise ValueError(f"exposure for {e.shape[0]} frames, the clip has {num_frames}")
    if bool(((e <= 0) | (e > 1)).any()):
        raise ValueError("exposure is the fraction of the frame interval the shutter was open: 0 < e ≤ 1")
    return torch.stack([e, torch.ones_like(e)], 1).to(device)


def quantize(x: torch.Tensor) -> torch.Tensor:
    """Float RGB in [0, 1] → uint8, round half up."""
    return x.clamp(0, 1).mul(255).add(0.5).floor().to(torch.uint8)


def _output_frames(chunk: torch.Tensor) -> np.ndarray:
    """Float RGB frames ``[n, 3, H, W]`` → uint8 ``[n, H, W, 3]`` on the host (:func:`quantize`)."""
    if chunk.is_cuda and chunk.dtype == torch.float32:
        from obssplat.runtime.quantize import host_rgb8

        return host_rgb8(chunk).numpy()
    if (
        chunk.device.type == "cpu"
        and chunk.dtype == torch.float32
        and chunk.dim() == 4
        and chunk.shape[1] == 3
    ):
        from obssplat.cpu import ext as cpu_ext

        if cpu_ext.is_available():
            from obssplat.cpu import ops

            return ops.quantize_rgb_nhwc(chunk).numpy()
    return quantize(chunk).permute(0, 2, 3, 1).cpu().numpy()


def _pipelined_frames(chunks: Iterator[torch.Tensor], device: torch.device) -> Iterator[np.ndarray]:
    """Overlap each pinned D2H copy with at most one subsequent render."""
    from obssplat.runtime.quantize import MAX_PINNED_BYTES, enqueue_rgb8

    compute = torch.cuda.current_stream(device)
    copy = torch.cuda.Stream(device=device)
    pending = None
    try:
        while True:
            # Keep the producer on its original stream even if the consumer
            # changes streams between yields. Do not hold a context across yield.
            with torch.cuda.stream(compute):
                chunk = next(chunks, None)
                if chunk is None:
                    break
                previous = pending
                if (
                    chunk.device == device
                    and chunk.dtype == torch.float32
                    and chunk.numel() <= MAX_PINNED_BYTES
                ):
                    pending = enqueue_rgb8(chunk, copy)
                else:
                    pending = None
            if previous is not None:
                host, ready = previous
                ready.synchronize()
                yield host.numpy()
                del host, previous
            if pending is None:
                with torch.cuda.stream(compute):
                    array = _output_frames(chunk)
                yield array
                del array
            del chunk
    finally:
        # Drain the last transfer also when the iterator is closed early.
        if pending is not None:
            pending[1].synchronize()
    if pending is not None:
        yield pending[0].numpy()


@torch.no_grad()
def upscale(
    model: ObsSplat,
    frames: np.ndarray | torch.Tensor,
    scale: int = 4,
    time_scale: int = 1,
    *,
    exposure: float | np.ndarray | torch.Tensor | None = None,
    roi: tuple[int, int, int, int] | None = None,
    tile: int = TILE,
    overlap: int = OVERLAP,
    halo: int = HALO,
) -> Iterator[np.ndarray]:
    """Upscales ``frames`` ``[T, H, W, 3]`` (uint8 RGB) ×``scale`` in space and ×``time_scale`` in time.

    Yields uint8 RGB chunks ``[n, s·H, s·W, 3]`` in output order, (T − 1) · time_scale + 1 frames in
    all. ``exposure``: the fraction of the frame interval the shutter was open (one value or one per
    input frame); None if unknown. ``roi = (y0, x0, y1, x1)`` in input pixels renders only that
    region. Frames larger than ``tile`` input pixels are processed in overlapping tiles.
    """
    if scale not in SCALES:
        raise ValueError(f"scale must be one of {SCALES}, got {scale}")
    if time_scale < 1:
        raise ValueError(f"time_scale must be at least 1, got {time_scale}")
    device = next(model.parameters()).device
    lr = _to_tensor(frames, device)
    e = _exposure_tensor(exposure, lr.shape[0], device)
    if roi is not None:
        chunks = roi_video(model, lr, tuple(roi), scale, time_scale, e, halo=halo, tile=tile, overlap=overlap)
    else:
        chunks = tiled_video(model, lr, scale, time_scale, e, tile=tile, overlap=overlap, halo=halo)
    # Overlap PCIe output transfers with the next render batch.
    if device.type == "cuda" and is_modern_gpu(device):
        yield from _pipelined_frames(chunks, device)
    else:
        for chunk in chunks:
            yield _output_frames(chunk)


def upscale_stream(
    model: ObsSplat,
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
    """Constant-memory streaming upscale over any iterable of ``[H, W, 3]`` uint8 RGB frames."""
    from obssplat.runtime.streaming import upscale_stream as _upscale_stream

    yield from _upscale_stream(
        model,
        frames,
        scale=scale,
        time_scale=time_scale,
        exposure=exposure,
        roi=roi,
        tile=tile,
        overlap=overlap,
        halo=halo,
        scene_cut=scene_cut,
        scene_cut_threshold=scene_cut_threshold,
        on_progress=on_progress,
    )


def upscale_video(
    model: ObsSplat,
    input_path: str | os.PathLike,
    out_path: str | os.PathLike,
    scale: int = 4,
    time_scale: int = 1,
    *,
    exposure: float | np.ndarray | torch.Tensor | None = None,
    roi: tuple[int, int, int, int] | None = None,
    tile: int = TILE,
    overlap: int = OVERLAP,
    halo: int = HALO,
    max_frames: int | None = None,
    crf: int = 14,
    codec: str = "h264",
    preset: str | None = None,
    pix_fmt: str | None = None,
    keep_audio: bool = True,
    scene_cut: bool | str = "auto",
    scene_cut_threshold: float = 18.0,
    hdr_tonemap: str = "auto",
    fps: float | Fraction | None = None,
    output_format: str = "auto",
    on_progress: Callable[[int, int | None], None] | None = None,
) -> dict:
    """Streams a video file or frame directory through ObsSplat with constant memory and optional audio mux."""
    from obssplat.video_io import FrameDirWriter, VideoWriter, iter_frames_auto, probe_stream_info

    in_p = Path(input_path)
    out_p = Path(out_path)
    info = probe_stream_info(in_p)
    in_fps = Fraction(fps).limit_denominator(10000) if fps is not None else info.fps
    h, w = info.height, info.width
    if roi is not None:
        y0, x0, y1, x1 = roi
        h, w = y1 - y0, x1 - x0

    est_in = info.frame_count
    if est_in is not None and max_frames is not None:
        est_in = min(est_in, max_frames)
    est_out = ((est_in - 1) * time_scale + 1) if (est_in is not None and est_in >= 2) else None

    write_dir = output_format == "png" or (output_format == "auto" and (out_p.is_dir() or out_p.suffix == ""))
    cuda = next(model.parameters()).is_cuda
    if cuda:
        torch.cuda.reset_peak_memory_stats()

    in_count = 0

    def _frame_source() -> Iterator[np.ndarray]:
        nonlocal in_count
        for fr in iter_frames_auto(in_p, max_frames=max_frames, hdr_tonemap=hdr_tonemap, stream_info=info):
            in_count += 1
            yield fr

    prog_cb = (lambda done: on_progress(done, est_out)) if on_progress is not None else None
    start = time.perf_counter()
    use_audio = bool(keep_audio and info.has_audio and not write_dir and not in_p.is_dir())

    writer_ctx: VideoWriter | FrameDirWriter
    if write_dir:
        writer_ctx = FrameDirWriter(out_p, ext="png")
    else:
        writer_ctx = VideoWriter(
            out_p,
            w * scale,
            h * scale,
            in_fps * time_scale,
            crf=crf,
            codec=codec,
            preset=preset,
            pix_fmt=pix_fmt,
            audio_source=in_p if use_audio else None,
            audio_codec=info.audio_codec,
            keep_audio=use_audio,
        )

    with writer_ctx as writer:
        for chunk in upscale_stream(
            model,
            _frame_source(),
            scale=scale,
            time_scale=time_scale,
            exposure=exposure,
            roi=roi,
            tile=tile,
            overlap=overlap,
            halo=halo,
            scene_cut=scene_cut,
            scene_cut_threshold=scene_cut_threshold,
            on_progress=prog_cb,
        ):
            for frame in chunk:
                writer.write(frame)

    seconds = time.perf_counter() - start
    report: dict = {
        "input": str(in_p),
        "input_frames": in_count,
        "output": str(out_p),
        "output_frames": writer.frames,
        "output_size": [w * scale, h * scale],
        "output_fps": str(in_fps * time_scale),
        "codec": "png" if write_dir else codec,
        "audio_preserved": use_audio,
        "hdr_tonemapped": bool(info.is_hdr and hdr_tonemap != "off"),
        "seconds": round(seconds, 3),
        "frames_per_second": round(writer.frames / max(seconds, 1e-9), 3),
    }
    if cuda:
        report["peak_gpu_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
    return report
