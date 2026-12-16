# ComfyUI-ObsSplat

Native ComfyUI custom nodes for **ObsSplat** continuous space-time video super-resolution (`×2 / ×4 / ×6 / ×8` spatial, `×1–×8` temporal, scene-cut-aware streaming, ROI zoom, and zero-overhead LoRA adapters).

## Installation

1. Install `obs-splat` in your ComfyUI Python environment:
   ```bash
   pip install obs-splat
   ```
2. Symlink or copy this directory into `ComfyUI/custom_nodes/ComfyUI-ObsSplat`:
   ```bash
   ln -s /path/to/obs-splat/integrations/comfyui /path/to/ComfyUI/custom_nodes/ComfyUI-ObsSplat
   ```
3. Restart ComfyUI. The nodes appear under **`video/ObsSplat`**.

## Included Nodes

| Node | Inputs | Outputs | Description |
|---|---|---|---|
| **ObsSplat Load Model (+ LoRA)** (`ObsSplatLoader`) | `weights_path`, `device`, optional `lora_path`, `lora_scale` | `OBSSPLAT_MODEL` | Loads `obssplat.safetensors`, merges optional `.lora.safetensors` in FP32 with zero inference overhead, and caches by configuration. |
| **ObsSplat Video Upscale** (`ObsSplatUpscale`) | `model`, `images`, `scale`, `time_scale`, optional `exposure`, `scene_cut`, `tile`, `overlap`, `halo` | `IMAGE`, `frame_count` | Constant-memory streaming upscale (`(T - 1) * time_scale + 1` output frames). |
| **ObsSplat ROI Zoom Upscale** (`ObsSplatUpscaleROI`) | `model`, `images`, `scale`, `time_scale`, `y0`, `x0`, `y1`, `x1`, `halo` | `IMAGE`, `frame_count` | High-scale zoom (e.g. `×8`) on a specific LR bounding box with context halo. |
| **ObsSplat Video Chop** (`ObsSplatVideoChop`) | `video`, `chunk_frames`, `overlap_frames` | `OBSSPLAT_CHUNK` (list), `chunk_count` | Splits long/high-res videos into lightweight frame-range chunks (default 32 frames, aligned with the 16-frame streaming window) without loading the whole video into RAM. |
| **ObsSplat Upscale Chunk** (`ObsSplatUpscaleChunk`) | `model`, `chunk`, `scale`, `time_scale`, optional `exposure`, `scene_cut`, `tile`, `overlap`, `halo`, `crf` | `OBSSPLAT_CHUNK` | Upscales one chunk at a time, trims overlap frames, encodes straight to a temp MP4 via `ffmpeg`, and frees RAM/VRAM before the next chunk. |
| **ObsSplat Video Splice** (`ObsSplatVideoSplice`) | `chunks` (list), `filename_prefix`, optional `keep_audio`, `cleanup_temp` | `VIDEO`, `output_path` | Losslessly concatenates upscaled chunk MP4s with `ffmpeg`, muxes original audio back in, and outputs a ComfyUI `VIDEO`. |

## Example Workflows

Ready-to-import ComfyUI workflows are included in `workflows/`:
- `workflows/ObsSplat-Video-Upscale.json`: simple single-batch upscale for short clips.
- `workflows/ObsSplat-Video-Upscale-Chunked.json`: constant-memory chunked upscale + lossless splice for long or high-resolution videos.

## AMD ROCm Note

On AMD ROCm (including RDNA 4 / R9700 `gfx1201`), these nodes automatically re-enable MIOpen (`torch.backends.cudnn.enabled = True`) during ObsSplat execution when ComfyUI disables it globally, restoring full optical-flow and decoder throughput.
