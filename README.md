<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/_static/brand/rocm-dark.svg">
  <img src="docs/_static/brand/rocm-light.svg" width="100%" alt="ObsSplat ROCm — Video super-resolution on AMD GPUs">
</picture>

<p align="center">
  <a href="#quickstart">Quickstart</a> ·
  <a href="#comfyui">ComfyUI</a> ·
  <a href="#r9700-performance">Benchmarks</a> ·
  <a href="https://huggingface.co/LatrixLabs/obs-splat">Weights</a> ·
  <a href="https://docs.latrixlabs.com/obssplat/">Upstream docs</a> ·
  <a href="https://github.com/latrixlabs/obs-splat">Original project</a>
</p>

**obs-splat-rocm** runs [LatrixLabs’ ObsSplat](https://github.com/latrixlabs/obs-splat) on AMD GPUs with Triton and MIOpen. One 20.21M-parameter model delivers continuous space-time video super-resolution at **×2, ×4, ×6 or ×8** spatial scale and **×1–×8** temporal scale.

On the Radeon AI PRO R9700, [×4 streaming rose from 3.42 to **15.01 FPS**](#r9700-performance) for 192×144 input at the original frame rate.

| Input clip | Bicubic ×8 | ObsSplat ×8 | Ground truth |
|:--:|:--:|:--:|:--:|
| [![License plate, 240×136](docs/_static/readme/examples/plate-context.webp)](examples/videos/gopro_plate.mp4) | ![Bicubic plate](docs/_static/readme/examples/plate-bicubic.webp) | ![ObsSplat plate](docs/_static/readme/examples/plate-obssplat.webp) | ![Reference plate](docs/_static/readme/examples/plate-gt.webp) |
| [![Street, 160×90](docs/_static/readme/examples/street-context.webp)](examples/videos/gopro_street.mp4) | ![Bicubic storefront](docs/_static/readme/examples/street-bicubic.webp) | ![ObsSplat storefront](docs/_static/readme/examples/street-obssplat.webp) | ![Reference storefront](docs/_static/readme/examples/street-gt.webp) |

<sub>Upstream ×8 crops from downsampled <a href="https://seungjunnah.github.io/Datasets/gopro">GoPro test clips</a> (Nah et al., CVPR 2017) · No post-processing · <a href="examples/videos/LICENSE.txt">CC BY 4.0</a></sub>

## Quickstart

On Linux, start with Python 3.10+, Git, FFmpeg and a ROCm build of PyTorch with matching torchvision and Triton. Install the runtime dependencies before using `--no-deps`.

```bash
pip install numpy opencv-python-headless safetensors 'tomli>=2.0; python_version < "3.11"'
pip install --no-deps git+https://github.com/jraw95/obs-splat-rocm.git
obssplat download
obssplat upscale -i input.mp4 -o output.mp4 -s 4 -t 1
```

This keeps the input frame rate. Set `-t 2` to double it. See the [CLI reference](https://docs.latrixlabs.com/obssplat/reference/cli) for tiling, scene cuts and codecs.

<details>
<summary>Using locally installed build tools (<code>--no-build-isolation</code>)</summary>

To build without network build isolation, install `setuptools>=77` and `wheel` first, then run:

```bash
pip install --no-deps --no-build-isolation git+https://github.com/jraw95/obs-splat-rocm.git
```

</details>

## ComfyUI

Run the quickstart install and download in ComfyUI’s Python environment. From the directory containing `ComfyUI/`, clone the nodes and link them into the installation.

```bash
git clone https://github.com/jraw95/obs-splat-rocm.git
ln -s "$PWD/obs-splat-rocm/integrations/comfyui" ComfyUI/custom_nodes/ComfyUI-ObsSplat
```

Restart ComfyUI, leave the loader on `cuda` for ROCm and import a workflow from [`integrations/comfyui/workflows/`](integrations/comfyui/workflows/).

- **Long videos** · [ObsSplat-Video-Upscale-Chunked.json](integrations/comfyui/workflows/ObsSplat-Video-Upscale-Chunked.json) processes one chunk at a time, using constant RAM for frame buffers. `ObsSplatVideoChop` → `ObsSplatUpscaleChunk` → `ObsSplatVideoSplice`.
- **Short clips** · [ObsSplat-Video-Upscale.json](integrations/comfyui/workflows/ObsSplat-Video-Upscale.json) uses `ObsSplatLoader` and `ObsSplatUpscale`. For a selected region, use `ObsSplatUpscaleROI`.

The [six-node integration](integrations/comfyui/nodes.py) temporarily re-enables MIOpen during inference if ComfyUI disables `torch.backends.cudnn` on AMD.

## R9700 performance

All runs upscale by ×4. **Stream** measures end-to-end output FPS. **Compute** measures 16 output frames per 20-frame input window, with elapsed time in parentheses.

| Input | Workload | Earlier FPS | Optimized FPS | Speedup |
|:--|:--|--:|--:|--:|
| 192×144 | Stream · ×1 time | 3.42 | **15.01** | **4.4×** |
| 320×180 | Stream · ×1 time | — | **5.60** | — |
| 320×180 | Stream · ×8 time | 13.16¹ | **28.68** | — |
| 192×144 | Compute | 4.9 (3,297 ms) | **19.3** (830 ms) | **4.0×** |
| 320×180 | Compute | ~2.2 | **8.0** (2,009 ms) | — |

¹ 13.16 FPS was measured after the first round of optimizations. Other earlier results use the original baseline.

Measured on a dedicated Radeon AI PRO R9700 (`gfx1201`, RDNA 4), PyTorch `2.13.0+rocm10.1.0`, ROCm 7.16. All repeat runs were identical (`max_diff = 0.0`), with zero out-of-memory errors. Output PSNR against the SDPA reference was **46.35 dB**.

<details>
<summary><strong>How the ROCm kernels work</strong></summary>

- **Device dispatch.** [Device checks](obssplat/utils/device.py) distinguish RDNA 4 from Blackwell `sm_120` even though both report `(12, 0)`. AMD keeps portable Triton paths and skips NVIDIA-only Gluon/TMA kernels.
- **Portable Triton.** Eight kernels switched to `triton.language.extra.libdevice`. [Window attention](obssplat/models/encoders/rvrt/window_attn_triton.py) sets `input_precision="ieee"` on ROCm. Contiguous inputs enable the fused [window stack](obssplat/models/encoders/rvrt/window_stack.py).
- **Convolutions.** Native NCHW MIOpen ran 2.3×–3.0× faster than `channels_last` on RDNA 4. Triton epilogues preserve NCHW for [FiLM](obssplat/models/decoders/film.py), [RGB output](obssplat/models/decoders/rgb_output.py) and [motion](obssplat/models/motion/convolutions.py). [Per-part BF16 `conv_in`](obssplat/models/encoders/rvrt/layers.py) avoids FP32 `torch.cat` and wide-channel MIOpen fallbacks.
- **Splat bands.** [Band sizing](obssplat/models/fusion_pair.py) accounts for 64 MB of Infinity Cache. Sizing from the 8 MB L2 alone collapsed bands to one row and repeated scatter work 180×.
- **Window tail.** Splitting the [end of each group](obssplat/models/encoders/rvrt/window_stack.py) into `_tail_mlp_only_kernel` → rocBLAS → `_skip_norm_kernel` avoids VGPR spills (1.62 → 0.88 ms). [Analytical GELU](obssplat/models/encoders/rvrt/window_tail.py) replaces reads from a 65,536-entry lookup table in global memory (1.66 → 0.62 ms).
- **HIP graphs.** The [graph cache](obssplat/runtime/graphs.py) evicts the previous graph when capturing a new one (`max_graphs=1`).

</details>

## Credits and license

[ObsSplat](https://github.com/latrixlabs/obs-splat) by Hamza Yiğit Kültür, Talha Satılmış and İsmail Güler. Copyright 2026 Latrix Labs / ObsSplat contributors. The code and [weights](https://huggingface.co/LatrixLabs/obs-splat) are licensed under the [Apache License 2.0](LICENSE). This fork adds AMD ROCm support, RDNA 4 optimizations and chunked ComfyUI workflows.

<details>
<summary>Cite ObsSplat and view upstream acknowledgements</summary>

```bibtex
@software{kultur2026obssplat,
  author  = {K{\"u}lt{\"u}r, Hamza Yi{\u{g}}it and Sat{\i}lm{\i}{\c{s}}, Talha and G{\"u}ler, {\.I}smail},
  title   = {{ObsSplat}: continuous space-time video super-resolution for real-world footage},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/latrixlabs/obs-splat}
}
```

**Acknowledgements**

- [Residual Motion Splatting](https://arxiv.org/abs/2610.38499) by Herfeld et al. and [V3](https://github.com/prs-eth/v3) by Becker et al. ([arXiv:2509.26325](https://arxiv.org/abs/2509.26325)).
- [RVRT](https://github.com/JingyunLiang/RVRT), [IART](https://github.com/kai422/IART), [RAFT](https://github.com/princeton-vl/RAFT) (via torchvision), [VideoINR](https://github.com/Picsart-AI-Research/VideoINR-Continuous-Space-Time-Super-Resolution), and [LPIPS](https://github.com/richzhang/PerceptualSimilarity).
- Evaluation benchmarks: [Adobe240](https://www.cs.ubc.ca/labs/imager/tr/2017/DeepVideoDeblurring/), [GoPro](https://seungjunnah.github.io/Datasets/gopro), Vid4, [BSD](https://github.com/zzh-tech/ESTRNN), and [FANVID](https://arxiv.org/abs/2506.07304).

</details>

[Model card](MODEL_CARD.md) · [Citation metadata](CITATION.cff) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md)
