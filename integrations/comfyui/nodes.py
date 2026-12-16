"""ComfyUI nodes wrapping ObsSplat constant-memory streaming inference, chunked video splice, and LoRA merge-on-load."""

from __future__ import annotations

import contextlib
import gc
import os
import shutil
import subprocess
import uuid
from pathlib import Path

import cv2
import numpy as np
import torch

import obssplat

_MODEL_CACHE: dict[tuple, object] = {}


@contextlib.contextmanager
def _rocm_miopen_enabled():
    """Temporarily enable MIOpen on AMD ROCm when ComfyUI disables cudnn globally."""
    if getattr(torch.version, "hip", None) is None:
        yield
        return
    orig = torch.backends.cudnn.enabled
    torch.backends.cudnn.enabled = True
    try:
        yield
    finally:
        torch.backends.cudnn.enabled = orig


def _tensor_to_uint8_frames(images: torch.Tensor) -> np.ndarray:
    """ComfyUI IMAGE ``[T, H, W, 3]`` float32 in ``[0, 1]`` -> ``[T, H, W, 3]`` uint8 RGB."""
    if images.ndim != 4 or images.shape[-1] < 3:
        raise ValueError(f"expected ComfyUI IMAGE tensor [T, H, W, 3], got {tuple(images.shape)}")
    rgb = images[..., :3].detach().float().clamp(0.0, 1.0).mul(255.0).add(0.5).floor().to(torch.uint8)
    return np.ascontiguousarray(rgb.cpu().numpy())


def _uint8_frames_to_tensor(frames: np.ndarray) -> torch.Tensor:
    """``[N, H, W, 3]`` uint8 RGB -> ComfyUI IMAGE ``[N, H, W, 3]`` float32 in ``[0, 1]``."""
    return torch.from_numpy(np.ascontiguousarray(frames)).float().div_(255.0)


def _resolve_video_path(video, job_dir: Path) -> str:
    src = video.get_stream_source() if hasattr(video, "get_stream_source") else None
    if isinstance(src, (str, os.PathLike)) and os.path.isfile(str(src)):
        return str(src)
    tmp_src = job_dir / "source_input.mp4"
    video.save_to(str(tmp_src))
    return str(tmp_src)


def _read_video_range_rgb(path: str, start: int, end: int) -> np.ndarray:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {path}")
    try:
        if start > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        frames = []
        for _ in range(end - start):
            ok, bgr = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        if not frames:
            raise RuntimeError(f"No frames decoded from {path} [{start}:{end}]")
        return np.stack(frames, axis=0)
    finally:
        cap.release()


class ObsSplatLoader:
    """Loads ``obssplat.safetensors`` with optional LoRA adapter merged at load time (zero overhead)."""

    CATEGORY = "video/ObsSplat"
    RETURN_TYPES = ("OBSSPLAT_MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "load"

    @classmethod
    def INPUT_TYPES(cls) -> dict:
        return {
            "required": {
                "weights_path": ("STRING", {"default": ""}),
                "device": (["cuda", "cpu"], {"default": "cuda"}),
            },
            "optional": {
                "lora_path": ("STRING", {"default": ""}),
                "lora_scale": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
            },
        }

    def load(
        self,
        weights_path: str,
        device: str = "cuda",
        lora_path: str = "",
        lora_scale: float = 1.0,
    ) -> tuple:
        lora_arg = lora_path.strip() or None
        key = (weights_path.strip(), device, lora_arg, round(float(lora_scale), 6))
        if key not in _MODEL_CACHE:
            with _rocm_miopen_enabled():
                _MODEL_CACHE[key] = obssplat.load_model(
                    weights_path.strip() or None,
                    device=device,
                    lora=lora_arg,
                    lora_scale=float(lora_scale),
                )
        return (_MODEL_CACHE[key],)


class ObsSplatUpscale:
    """Constant-memory space-time video super-resolution on ComfyUI IMAGE batches."""

    CATEGORY = "video/ObsSplat"
    RETURN_TYPES = ("IMAGE", "INT")
    RETURN_NAMES = ("images", "frame_count")
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls) -> dict:
        return {
            "required": {
                "model": ("OBSSPLAT_MODEL",),
                "images": ("IMAGE",),
                "scale": ([2, 4, 6, 8], {"default": 4}),
                "time_scale": ("INT", {"default": 1, "min": 1, "max": 8, "step": 1}),
            },
            "optional": {
                "exposure": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                "scene_cut": (["auto", "on", "off"], {"default": "auto"}),
                "tile": ("INT", {"default": 448, "min": 64, "max": 2048, "step": 16}),
                "overlap": ("INT", {"default": 32, "min": 0, "max": 256, "step": 8}),
                "halo": ("INT", {"default": 16, "min": 0, "max": 128, "step": 4}),
            },
        }

    def run(
        self,
        model,
        images: torch.Tensor,
        scale: int = 4,
        time_scale: int = 1,
        exposure: float = 0.0,
        scene_cut: str = "auto",
        tile: int = 448,
        overlap: int = 32,
        halo: int = 16,
    ) -> tuple[torch.Tensor, int]:
        frames_u8 = _tensor_to_uint8_frames(images)
        exp_arg = float(exposure) if exposure and float(exposure) > 0.0 else None
        cut_arg: bool | str = "auto" if scene_cut == "auto" else (scene_cut == "on")
        with _rocm_miopen_enabled():
            chunks = list(
                obssplat.upscale_stream(
                    model,
                    iter(frames_u8),
                    scale=int(scale),
                    time_scale=int(time_scale),
                    exposure=exp_arg,
                    tile=int(tile),
                    overlap=int(overlap),
                    halo=int(halo),
                    scene_cut=cut_arg,
                )
            )
        out_u8 = np.concatenate(chunks, axis=0)
        return (_uint8_frames_to_tensor(out_u8), int(len(out_u8)))


class ObsSplatUpscaleROI:
    """Region-of-interest zoom upscale on a ComfyUI IMAGE batch (LR coordinates Y0, X0, Y1, X1)."""

    CATEGORY = "video/ObsSplat"
    RETURN_TYPES = ("IMAGE", "INT")
    RETURN_NAMES = ("images", "frame_count")
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls) -> dict:
        return {
            "required": {
                "model": ("OBSSPLAT_MODEL",),
                "images": ("IMAGE",),
                "scale": ([2, 4, 6, 8], {"default": 8}),
                "time_scale": ("INT", {"default": 1, "min": 1, "max": 8, "step": 1}),
                "y0": ("INT", {"default": 0, "min": 0, "max": 8192}),
                "x0": ("INT", {"default": 0, "min": 0, "max": 8192}),
                "y1": ("INT", {"default": 128, "min": 1, "max": 8192}),
                "x1": ("INT", {"default": 128, "min": 1, "max": 8192}),
            },
            "optional": {
                "halo": ("INT", {"default": 16, "min": 0, "max": 128, "step": 4}),
            },
        }

    def run(
        self,
        model,
        images: torch.Tensor,
        scale: int = 8,
        time_scale: int = 1,
        y0: int = 0,
        x0: int = 0,
        y1: int = 128,
        x1: int = 128,
        halo: int = 16,
    ) -> tuple[torch.Tensor, int]:
        frames_u8 = _tensor_to_uint8_frames(images)
        with _rocm_miopen_enabled():
            chunks = list(
                obssplat.upscale_stream(
                    model,
                    iter(frames_u8),
                    scale=int(scale),
                    time_scale=int(time_scale),
                    roi=(int(y0), int(x0), int(y1), int(x1)),
                    halo=int(halo),
                )
            )
        out_u8 = np.concatenate(chunks, axis=0)
        return (_uint8_frames_to_tensor(out_u8), int(len(out_u8)))


class ObsSplatVideoChop:
    """Chops a VIDEO into lightweight chunk descriptors so ObsSplat can process long videos in constant RAM."""

    CATEGORY = "video/ObsSplat"
    RETURN_TYPES = ("OBSSPLAT_CHUNK", "INT")
    RETURN_NAMES = ("chunks", "chunk_count")
    OUTPUT_IS_LIST = (True, False)
    FUNCTION = "chop"

    @classmethod
    def INPUT_TYPES(cls) -> dict:
        return {
            "required": {
                "video": ("VIDEO",),
                "chunk_frames": ("INT", {"default": 32, "min": 4, "max": 256, "step": 2}),
                "overlap_frames": ("INT", {"default": 2, "min": 0, "max": 16, "step": 1}),
            }
        }

    def chop(self, video, chunk_frames: int = 32, overlap_frames: int = 2) -> tuple[list[dict], int]:
        import folder_paths

        temp_root = Path(folder_paths.get_temp_directory())
        job_dir = temp_root / f"obssplat_{uuid.uuid4().hex[:10]}"
        job_dir.mkdir(parents=True, exist_ok=True)

        source_path = _resolve_video_path(video, job_dir)
        cap = cv2.VideoCapture(source_path)
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video: {source_path}")
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        cap.release()
        if total_frames <= 0:
            raise RuntimeError(f"Could not determine frame count for {source_path}")

        step = max(1, int(chunk_frames))
        ov = max(0, int(overlap_frames))
        chunks: list[dict] = []
        starts = list(range(0, total_frames, step))
        total_chunks = len(starts)
        for idx, core_start in enumerate(starts):
            core_end = min(total_frames, core_start + step)
            read_start = max(0, core_start - ov)
            read_end = min(total_frames, core_end + ov)
            chunks.append(
                {
                    "idx": idx,
                    "total": total_chunks,
                    "source_path": source_path,
                    "job_dir": str(job_dir),
                    "fps": fps,
                    "read_start": read_start,
                    "read_end": read_end,
                    "trim_left": core_start - read_start,
                    "trim_right": read_end - core_end,
                    "is_last": idx == total_chunks - 1,
                }
            )
        return (chunks, total_chunks)


class ObsSplatUpscaleChunk:
    """Upscales a single OBSSPLAT_CHUNK, encodes it immediately to a temp MP4, and frees RAM before the next chunk."""

    CATEGORY = "video/ObsSplat"
    RETURN_TYPES = ("OBSSPLAT_CHUNK",)
    RETURN_NAMES = ("upscaled_chunk",)
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls) -> dict:
        return {
            "required": {
                "model": ("OBSSPLAT_MODEL",),
                "chunk": ("OBSSPLAT_CHUNK",),
                "scale": ([2, 4, 6, 8], {"default": 4}),
                "time_scale": ("INT", {"default": 1, "min": 1, "max": 8, "step": 1}),
            },
            "optional": {
                "exposure": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                "scene_cut": (["auto", "on", "off"], {"default": "auto"}),
                "tile": ("INT", {"default": 448, "min": 64, "max": 2048, "step": 16}),
                "overlap": ("INT", {"default": 32, "min": 0, "max": 256, "step": 8}),
                "halo": ("INT", {"default": 16, "min": 0, "max": 128, "step": 4}),
                "crf": ("INT", {"default": 16, "min": 0, "max": 35, "step": 1}),
            },
        }

    def run(
        self,
        model,
        chunk: dict,
        scale: int = 4,
        time_scale: int = 1,
        exposure: float = 0.0,
        scene_cut: str = "auto",
        tile: int = 448,
        overlap: int = 32,
        halo: int = 16,
        crf: int = 16,
    ) -> tuple[dict]:
        frames_u8 = _read_video_range_rgb(chunk["source_path"], chunk["read_start"], chunk["read_end"])
        exp_arg = float(exposure) if exposure and float(exposure) > 0.0 else None
        cut_arg: bool | str = "auto" if scene_cut == "auto" else (scene_cut == "on")
        ts = int(time_scale)

        with _rocm_miopen_enabled():
            out_chunks = list(
                obssplat.upscale_stream(
                    model,
                    iter(frames_u8),
                    scale=int(scale),
                    time_scale=ts,
                    exposure=exp_arg,
                    tile=int(tile),
                    overlap=int(overlap),
                    halo=int(halo),
                    scene_cut=cut_arg,
                )
            )
        del frames_u8
        out_u8 = np.concatenate(out_chunks, axis=0)
        del out_chunks

        drop_left = chunk["trim_left"] * ts
        drop_right = chunk["trim_right"] * ts
        if not chunk["is_last"] and drop_right == 0 and ts > 1:
            drop_right = 1
        end_idx = len(out_u8) - drop_right if drop_right > 0 else len(out_u8)
        out_u8 = np.ascontiguousarray(out_u8[drop_left:end_idx])

        h, w = out_u8.shape[1], out_u8.shape[2]
        out_fps = float(chunk["fps"]) * ts
        job_dir = Path(chunk["job_dir"])
        job_dir.mkdir(parents=True, exist_ok=True)
        mp4_path = str(job_dir / f"chunk_{chunk['idx']:05d}.mp4")

        cmd = [
            "ffmpeg",
            "-y",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{w}x{h}",
            "-r",
            f"{out_fps:.6f}",
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            str(int(crf)),
            "-pix_fmt",
            "yuv420p",
            mp4_path,
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        _, err = proc.communicate(input=out_u8.tobytes())
        del out_u8
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg chunk encode failed: {err.decode(errors='replace')}")

        result = dict(chunk)
        result["mp4_path"] = mp4_path
        result["out_fps"] = out_fps
        return (result,)


class ObsSplatVideoSplice:
    """Losslessly splices upscaled OBSSPLAT_CHUNK MP4s back into a single VIDEO with original audio."""

    CATEGORY = "video/ObsSplat"
    INPUT_IS_LIST = True
    RETURN_TYPES = ("VIDEO", "STRING")
    RETURN_NAMES = ("video", "output_path")
    FUNCTION = "splice"

    @classmethod
    def INPUT_TYPES(cls) -> dict:
        return {
            "required": {
                "chunks": ("OBSSPLAT_CHUNK",),
                "filename_prefix": ("STRING", {"default": "video/ObsSplat_Spliced"}),
            },
            "optional": {
                "keep_audio": ("BOOLEAN", {"default": True}),
                "cleanup_temp": ("BOOLEAN", {"default": True}),
            },
        }

    def splice(
        self,
        chunks: list[dict],
        filename_prefix: list[str],
        keep_audio: list[bool] | None = None,
        cleanup_temp: list[bool] | None = None,
    ) -> tuple:
        import folder_paths
        from comfy_api.latest._input_impl.video_types import VideoFromFile

        prefix = filename_prefix[0] if isinstance(filename_prefix, list) else filename_prefix
        with_audio = (keep_audio[0] if isinstance(keep_audio, list) else keep_audio) if keep_audio is not None else True
        do_cleanup = (cleanup_temp[0] if isinstance(cleanup_temp, list) else cleanup_temp) if cleanup_temp is not None else True

        ordered = sorted(chunks, key=lambda c: c["idx"])
        job_dir = Path(ordered[0]["job_dir"])
        source_path = ordered[0]["source_path"]

        concat_file = job_dir / "concat.txt"
        with open(concat_file, "w", encoding="utf-8") as f:
            for c in ordered:
                escaped = c["mp4_path"].replace("'", "'\\''")
                f.write(f"file '{escaped}'\n")

        out_root = Path(folder_paths.get_output_directory())
        rel = Path(prefix)
        out_dir = out_root / rel.parent
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = str(out_dir / f"{rel.name}_{uuid.uuid4().hex[:6]}.mp4")

        cmd = ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_file)]
        if with_audio:
            cmd += ["-i", source_path, "-map", "0:v:0", "-map", "1:a:0?", "-c:v", "copy", "-c:a", "aac", "-shortest"]
        else:
            cmd += ["-c:v", "copy", "-an"]
        cmd += ["-movflags", "+faststart", out_path]

        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"ffmpeg splice failed: {res.stderr}")

        if do_cleanup:
            shutil.rmtree(job_dir, ignore_errors=True)

        return (VideoFromFile(out_path), out_path)


NODE_CLASS_MAPPINGS = {
    "ObsSplatLoader": ObsSplatLoader,
    "ObsSplatUpscale": ObsSplatUpscale,
    "ObsSplatUpscaleROI": ObsSplatUpscaleROI,
    "ObsSplatVideoChop": ObsSplatVideoChop,
    "ObsSplatUpscaleChunk": ObsSplatUpscaleChunk,
    "ObsSplatVideoSplice": ObsSplatVideoSplice,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ObsSplatLoader": "ObsSplat Load Model (+ LoRA)",
    "ObsSplatUpscale": "ObsSplat Video Upscale",
    "ObsSplatUpscaleROI": "ObsSplat ROI Zoom Upscale",
    "ObsSplatVideoChop": "ObsSplat Video Chop",
    "ObsSplatUpscaleChunk": "ObsSplat Upscale Chunk",
    "ObsSplatVideoSplice": "ObsSplat Video Splice",
}
