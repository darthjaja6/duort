<p align="center">
  <img src="./docs/logo.svg" width="76" alt="DuoRT Logo">
</p>

<h1 align="center">DuoRT</h1>

<h3 align="center">
Fast serving engine for dual-system VLAs and WAMs
</h3>

<p align="center">
  <a href="https://doi.org/10.5281/zenodo.24944506"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.24944506.svg" alt="Paper DOI"></a>
  <a href="https://pypi.org/project/duort/"><img src="https://img.shields.io/pypi/v/duort.svg" alt="PyPI"></a>
  <a href="https://huggingface.co/duort"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-duort-yellow.svg" alt="Hugging Face"></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-green.svg" alt="License"></a>
</p>

<p align="center">
| <a href="https://doi.org/10.5281/zenodo.24944506"><b>Paper</b></a> | <a href="#getting-started"><b>Getting Started</b></a> | <a href="#supported-models"><b>Models</b></a> | <a href="./docs/architecture.md"><b>Architecture</b></a> | <a href="#benchmarks"><b>Benchmarks</b></a> | <a href="./examples"><b>Examples</b></a> |
</p>

---

**DuoRT** is a real-time serving engine for dual-system VLAs and WAMs—running `pi05`, `GR00T`, `LingBot-VLA2`, `SmolVLA`, `Spirit-v1.8`, `MolmoAct2`, `Lambda0`, `Reki`, `X-VLA`, and custom slow–fast policies out of the box with drastically lower latency and higher concurrency.

On [`LIBERO-Dynamic`](https://github.com/renshaojie233/LIBERO-Dynamic), serving [OpenPI](https://github.com/Physical-Intelligence/openpi)'s off-the-shelf [`pi05_libero`](https://huggingface.co/duort/pi05-libero-static) on `1x RTX 5090` with DuoRT (20 Hz VLM) outperforms `VLASH`, even though `VLASH` uses latency-aware fine-tuning:

| System | Retrained | Success Rate | Mean Latency |
| :--- | :---: | :---: | :---: |
| `LeRobot PyTorch` (Sync / Async) | No | 43.1% / 48.4% | 147 ms |
| `VLASH` | Yes | 55.4% | 104 ms |
| `OpenPI JAX Async` | No | 57.8% | 60 ms |
| **DuoRT** | No | **60.9%** | **39 ms** |

On the SOTA [`pi05/mixed_ft3000`](https://huggingface.co/duort/pi05-libero-dynamic-sota) checkpoint, DuoRT matches native `OpenPI JAX` on 1 robot, and scales to 8 concurrent robots on the same GPU (10 Hz async VLM):

| System | Success Rate | Mean Latency |
| :--- | :---: | :---: |
| `OpenPI JAX Async` | 16.1% | 280 ms |
| **DuoRT** | **52.3% (3.25x)** | **27 ms** |

Below, `1x RTX 4090` serves 8 concurrent robots on moving-target tasks across the four `LIBERO-Dynamic` suites (`1.0x` real-time speed):

<p align="center">
  <img src="./docs/duort_vs_openpi_8robots_grid_2k.webp" width="100%" alt="DuoRT vs. OpenPI JAX Async across 8 concurrent robots on LIBERO-Dynamic">
</p>

DuoRT is fast with:
- [Lock-free paged KV and latent cache](./docs/architecture.md#1-lock-free-paged-state-cache) across Slow and Fast streams
- Paged Split-K cross-attention and 3D relative-time RoPE
- C++ deadline batching and latest-frame sensor coalescing
- [Piecewise CUDA Graph slicing (`<= 2 ms`)](./docs/architecture.md#2-sub-2ms-micro-slicing--deadline-batching), `torch.compile`, and `FP8` quantization
- [Real-Time Chunking (RTC)](./docs/architecture.md#3-real-time-chunking-rtc--horizon-ring) with frozen-prefix splicing and overrun blending

DuoRT is easy to use with:
- Native Hugging Face and OpenPI JAX/Orbax checkpoint loading
- Drop-in OpenPI-compatible WebSocket server (`duort serve`) and GPU benchmark CLI (`duort bench`)
- Standard PyTorch `nn.Module` interfaces (`SlowBackbone` and `FastHead`) for custom policies
- [Colocated, disaggregated Slow/Fast, and pipeline-parallel](./docs/architecture.md#4-slowfast-disaggregation--edge-cloud-split-serving) multi-GPU and edge-cloud placement

For system design and architecture details, see [docs/architecture.md](./docs/architecture.md).

## Getting Started

Install on Linux (`Python 3.10–3.12`, NVIDIA `SM80+`):

```bash
# Prebuilt CUDA 12.8 wheel (PyTorch 2.11+cu128, zero compilation):
pip install "torch==2.11.*" --index-url https://download.pytorch.org/whl/cu128
pip install "duort[all]"

# Or install into any existing PyTorch >= 2.5 environment (compiles in ~10s via nvcc):
pip install "duort[all]" --no-binary duort --no-build-isolation
```

If you want to run a standalone OpenPI-compatible policy server (or benchmark GPU performance from the CLI):

```bash
duort serve --model lerobot/smolvla_base --embodiment-tag so100 --streams 8 --port 8000
duort bench --model lerobot/smolvla_base --streams 1,4,8
```

If you want to use DuoRT directly as a Python library inside your own control or evaluation script:

```python
import time
import torch
from duort import Engine

engine = Engine("lerobot/smolvla_base")
engine.set_prompt("pick up the cup")

cams = torch.randint(0, 256, engine.slow_obs_shape, dtype=torch.uint8)  # simulated RGB cameras
engine.push_slow(cams)
engine.wait_ready()

for step in range(500):               # 1 s real-time loop at 500 Hz (2 ms/step)
    if step % 250 == 0:               # 2 Hz camera frame -> System 2 (Slow)
        engine.push_slow(cams)
    if step % 25 == 0:                # 20 Hz chunk refresh -> System 1 (Fast)
        engine.push_fast()
    actions, *_ = engine.sample_actions(cpu=True)
    time.sleep(0.002)
print(actions.shape)                  # torch.Size([1, 6])
```

## Supported Models

DuoRT already supports `pi05`, `GR00T`, `LingBot-VLA2`, `SmolVLA`, `Spirit-v1.8`, `MolmoAct2`, `Lambda0`, `Reki`, and `X-VLA` out of the box, and makes it easy to integrate any custom dual-system VLA or WAM.

Below are the latency and concurrency gains across supported models on `1x RTX 4090` (`2 Hz` Slow, `20 Hz` Fast, `500 Hz` polling vs. PyTorch `SDPA`):

| Model (`Slow` + `Fast`) | 1-Robot Latency (`P50`) | Max Robots (`0` Underruns, `P99`) | Peak VRAM |
| :--- | :---: | :---: | :---: |
| `lerobot/pi05_base`<br>PaliGemma-2B + Gemma Expert | **19.1 ms** vs. 70.7 ms (3.7x) | **2** (**37.5 ms** vs. 115.0 ms) | 6.31 GB |
| `Spirit-AI-robotics/Spirit-v1.8-Franka`<br>Qwen3-VL-4B + MoT Gemma Expert | **16.3 ms** vs. 87.1 ms (5.4x) | **8** (**43.2 ms** vs. 170.0 ms) | 9.76 GB |
| `allenai/MolmoAct2-LIBERO`<br>Qwen3-4B + SigLIP2 + Flow DiT | **33.1 ms** vs. 163.4 ms (4.9x) | **1** (**34.6 ms** vs. 195.3 ms) | 10.36 GB |
| `nvidia/GR00T-N1.7-3B`<br>Qwen3-VL-2B + AlternateVL-DiT | **10.0 ms** vs. 28.7 ms (2.9x) | **8** (**33.8 ms** vs. 60.0 ms) | 4.84 GB |
| `nvidia/GR00T-N1.5-3B`<br>Eagle2-VLM + Cross-Attn DiT | **6.5 ms** vs. 23.4 ms (3.6x) | **20** (**33.5 ms** vs. 102.2 ms) | 3.89 GB |
| `kyutai/reki-2b-libero`<br>Qwen3.5-2B Hybrid + Stateful Flow DiT | **13.0 ms** vs. 38.5 ms (3.0x) | **20** (**39.6 ms** vs. 110.5 ms) | 4.09 GB |
| `lambda-humanoid/lambda0-midtrain-100k`<br>Qwen3.5-2B Hybrid + Layerwise Flow Head | **30.9 ms** vs. 38.2 ms (1.2x) | **1** (**32.4 ms** vs. 54.4 ms) | 4.70 GB |
| `lerobot/xvla-libero`<br>Florence-2 + Soft-Prompted Flow Head | **19.8 ms** vs. 30.6 ms (1.5x) | **2** (**38.1 ms** vs. 62.4 ms) | 1.42 GB |
| `lerobot/smolvla_base`<br>SmolVLM2 + SmolLM2 Expert | **8.4 ms** vs. 35.2 ms (4.2x) | **20** (**38.0 ms** vs. 96.7 ms) | 1.25 GB |

DuoRT also serves 6B Sparse-MoE [`robbyant/lingbot-vla-v2-6b`](https://huggingface.co/robbyant/lingbot-vla-v2-6b) (`Qwen3-VL-4B` + `32`-expert top-4 Action Expert) in `~10 GB` `FP8` VRAM on `1x RTX 4090`. On `LIBERO-Dynamic` ([`Fisher-Wang/lingbot-vla-v2-6b-libero-full-step6000`](https://huggingface.co/Fisher-Wang/lingbot-vla-v2-6b-libero-full-step6000)), DuoRT lifts success rate across `1` and `4` concurrent robots while cutting robot stall from `62–66%` to `<= 0.5%` and boosting fleet goodput by `3.2–3.3x`.

To integrate a custom dual-system VLA or WAM, subclass `SlowBackbone` and `FastHead` ([examples/custom_model.py](./examples/custom_model.py)), or compose custom multi-rate stages with `@engine.stage` ([examples/quickstart.py](./examples/quickstart.py)).

## Benchmarks

Beyond single-GPU serving, DuoRT disaggregates Slow and Fast stages (`1S : 1F`, `1S : 3F`), pipelines large Slow models across GPUs, and supports edge-cloud split serving ([examples/multi_gpu_serving.py](./examples/multi_gpu_serving.py))—cutting cluster VRAM by 45–59% with zero underruns:

| Model | Placement | Robots | Latency (`P99`) |
| :--- | :--- | :---: | :---: |
| `pi05` (3.3B) | `4x H100 SXM` (`Colocated`) | 4 | **26.8 ms** vs. 2.94 s (109.7x) |
| `GR00T-N1.5` (3B) | `4x H100 SXM` (`1S : 3F`) | 48 | **13.3 ms** vs. 447.9 ms (33.6x) |
| `SmolVLA` (450M) | `2x RTX PRO 6000` (`1S : 1F`) | 16 | **24.4 ms** vs. 294.5 ms (12.1x) |

Full benchmark tables and reproduction commands → [benchmarks/README.md](./benchmarks/README.md).

## License

Apache-2.0 — see [LICENSE](./LICENSE).

## Citation

If you use DuoRT in your research, please cite our paper:

```bibtex
@misc{duan2026duort,
  title     = {{DuoRT}: Real-Time Serving for Dual-System Robot Policies},
  author    = {Duan, Wei},
  year      = {2026},
  month     = dec,
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24944506},
  url       = {https://doi.org/10.5281/zenodo.24944506}
}
```
