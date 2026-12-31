# juzhen-bench

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/anewgithubname/juzhen-bench/blob/main/colab_bench.ipynb)

Cross-platform machine learning benchmark suite (CPU / NVIDIA CUDA / AMD ROCm / Apple Silicon Metal) powered by [Juzhen](https://github.com/anewgithubname/Juzhen).

## One-Line Run / 一键跑分

### PyPI / `uvx` (Recommended — zero repo clone, no shell script needed)

```bash
# CPU (Linux / Windows) or Apple Silicon GPU (macOS Metal)
pip install "juzhen-bench[cpu]" && juzhen-bench

# NVIDIA GPU (CUDA 12, Linux / Windows)
pip install "juzhen-bench[cu12]" && juzhen-bench
```

Or run in a disposable sandbox with [`uv`](https://docs.astral.sh/uv/) (nothing stays installed):

```bash
uvx --from "juzhen-bench[cpu]" juzhen-bench          # Apple Silicon Metal / CPU
uvx --from "juzhen-bench[cu12]" juzhen-bench         # NVIDIA CUDA 12 GPU
```

### Shell One-Liner (auto-detects Apple Silicon Metal / NVIDIA CUDA / CPU)

macOS & Linux:
```bash
curl -fsSL https://raw.githubusercontent.com/anewgithubname/juzhen-bench/main/scripts/bench.sh | bash
```

Windows (PowerShell):
```powershell
irm https://raw.githubusercontent.com/anewgithubname/juzhen-bench/main/scripts/bench.ps1 | iex
```

Pass flags after `--` on macOS/Linux (e.g., `--device cpu`, `--verbose`, `--json out.json`):
```bash
curl -fsSL https://raw.githubusercontent.com/anewgithubname/juzhen-bench/main/scripts/bench.sh | bash -s -- --device cpu
curl -fsSL https://raw.githubusercontent.com/anewgithubname/juzhen-bench/main/scripts/bench.sh | bash -s -- --verbose
```

### Google Colab

Click the **Open In Colab** badge above (or open the [Colab Notebook](https://colab.research.google.com/github/anewgithubname/juzhen-bench/blob/main/colab_bench.ipynb)), select `DEVICE = "gpu"` or `"cpu"`, and click **Runtime → Run all**.

## Example Output (Default Simple Mode)

```text
juzhen-bench  |  GPU: Apple M5 Pro (metal)
═══════════════════════════════════════════════════════════════════════
Basic (20)                                               Score   vs CPU
  GEMM 5000x5000               ███▎                       86.8     8.7×
  JVP Forward (Transformer)    ████████████▍             163.0    32.6×
  VJP Backward (Transformer)   ███████████▏              146.5    29.3×
───────────────────────────────────────────────────────────────────────
Fundamental (20)
  MLP Train (32x32)            ████████▌                 113.1    22.6×
  MLP Inference (32x32)        ███████                    92.8    18.6×
  CNN Train (1x32x32)          ████████████▍             164.0    32.8×
  CNN Inference (1x32x32)      ███████████████▍          202.6    40.5×
───────────────────────────────────────────────────────────────────────
Advanced (60)
  Continuous Diffusion Train   ████████████▉             341.4    34.1×
  Continuous Diffusion Infer   ██████████████████████    579.0    57.9×
  Discrete Diffusion Train     ████████████▎             323.8    32.4×
  Discrete Diffusion Infer     █████████████▌            355.9    35.6×
  Autoregressive CharLM Train  ████████████▉             338.2    33.8×
  Autoregressive CharLM Infer  █████                     133.7    13.4×
═══════════════════════════════════════════════════════════════════════
Total: 3,040.8 (30.4× ref CPU)
  Basic 396.3  |  Fundamental 572.5  |  Advanced 2,072.0
```

Pass `-v` / `--verbose` for full latency (`ms/step`), throughput (`TFLOPS`, `samples/s`, `tok/s`), hardware details, and category subtotals. If `juzhen-bench` is not on your `PATH`, run `python -m juzhen_bench`.

## Reference Leaderboard (Measured, Ref CPU = 100)

| Rank | Hardware & Backend | Basic (20) | Fundamental (20) | Advanced (60) | **Total** |
|---:|---|---:|---:|---:|---:|
| 1 | **NVIDIA RTX 4090 (CUDA)** | `1,641.3` | `5,525.8` | `6,792.1` | **`13,959.1`** |
| 2 | **NVIDIA L4 (CUDA)** | `613.0` | `1,954.8` | `3,021.4` | **`5,589.2`** |
| 3 | **NVIDIA RTX 4060 Laptop (CUDA)** | `393.8` | `1,155.1` | `2,106.9` | **`3,655.7`** |
| 4 | **Apple M5 Pro (Metal GPU)** | `396.3` | `572.5` | `2,072.0` | **`3,040.8`** |
| 5 | **NVIDIA Tesla T4 (CUDA)** | `318.7` | `805.9` | `1,524.3` | **`2,648.9`** |
| 6 | **Apple M5 Pro (CPU, Accelerate)** | `89.2` | `~145*` | `400.2` | **`~634`** |
| 7 | **AMD Zen 4 Laptop CPU (Windows)** | `28.1` | `28.5` | `106.1` | **`162.7`** |
| 8 | **Google Colab Intel Xeon @ 2.20GHz (CPU)** | `20.0` | `20.0` | `60.0` | **`100.0`** |
| 9 | **Google Colab 2-vCPU Xeon @ 2.00GHz (CPU)** | `8.3` | `12.4` | `46.2` | **`66.9`** |

*\*Apple M5 Pro CPU score normalized over 90/100 active weight (macOS `pyjuzhen` GPU build binds `Conv2d` to Metal).*

## Benchmark Suite (100 Total Weight)

| Category | Task | Weight | Workload Details |
|---|---|---:|---|
| **基础 / Basic (20)** | GEMM 5000×5000 | 10 | FP32 `5000 × 5000` matrix multiplication (250 GFLOPs) |
| | JVP Forward | 5 | Forward-mode Jacobian-vector product (`net.jvp`) on a 4-block Transformer |
| | VJP Backward | 5 | Reverse-mode `forward + backward` on the same 4-block Transformer |
| **基本 / Fundamental (20)** | MLP Train (`32×32`) | 5 | 3-hidden-layer MLP (`1024-1024-512`) + `softmax_cross_entropy` + `AdamW` (`batch=256`) |
| | MLP Inference (`32×32`) | 5 | Forward inference via `net.predict` (`batch=256`) |
| | CNN Train (`1×32×32`) | 5 | 3-layer `Conv2d` (`64-128-128`) + MLP + `softmax_cross_entropy` + `AdamW` (`batch=128`) |
| | CNN Inference (`1×32×32`) | 5 | Forward inference via `net.predict` (`batch=128`) |
| **高级 / Advanced (60)** | Continuous Diffusion Train | 10 | DiT Rectified Flow on `3×32×32` (`4×4` patches → 64 tokens, 4-block bidirectional Transformer, MSE) |
| | Continuous Diffusion Infer | 10 | 8-step Euler ODE denoising sampling (`batch=16`) |
| | Discrete Diffusion Train | 10 | Masked discrete diffusion (MDLM, `seq=128`, 4-block bidirectional Transformer, `masked_softmax_cross_entropy`) |
| | Discrete Diffusion Infer | 10 | 8-step parallel confidence-based unmasking (`batch=16`) |
| | Autoregressive CharLM Train | 10 | Causal character/byte-level Transformer (`seq=128`, `V=256`, `batch=16`) |
| | Autoregressive CharLM Infer | 10 | Autoregressive 16-token decoding loop (`batch=1`) |

## Scoring

Each benchmark uses Geekbench-style reference ratio scoring anchored to a **100.0-point baseline CPU** (Google Colab Intel Xeon @ 2.20 GHz, FP32):

$$\text{score}_i = w_i \times \frac{T_i^{\text{ref}}}{T_i}$$

- A machine matching the baseline Colab Xeon CPU scores **~100 points** (each item scores near its weight `10` or `5`).
- A machine 20× faster scores **~2,000 points** (no artificial ceiling, so high-end GPUs separate cleanly).
- Every task runs warmup iterations + adaptive timed iterations with `jz.synchronize()` on GPU and reports median latency.

## Local CLI Usage

Install the Juzhen wheel matching your target device first:

```bash
pip install pyjuzhen          # CPU (Linux/Windows) or CPU + Metal GPU (Apple Silicon)
# OR:
pip install pyjuzhen-cu12     # NVIDIA CUDA 12 GPU (Linux/Windows)
# OR (Windows AMD GPU, after installing AMD ROCm 7.2.1 wheels):
pip install pyjuzhen-rocm7
```

Then run:

```bash
# Compact score summary (default)
python run_bench.py --device gpu
python run_bench.py --device cpu

# Detailed table (latency, throughput, hardware info)
python run_bench.py --device gpu --verbose

# Or install the `juzhen-bench` CLI entrypoint
pip install -e .
juzhen-bench --device gpu --json results_gpu.json
juzhen-bench --device cpu --quick
```

> **Note on `Conv2d` across builds**: In Juzhen 0.1.2, GPU wheels (`pyjuzhen-cu12`, `pyjuzhen-rocm7`, and Apple Silicon `pyjuzhen`) bind `Conv2d` to the GPU device only, while Linux/Windows `pyjuzhen` binds `Conv2d` to CPU. If you run `--device cpu` inside a GPU wheel, `juzhen-bench` marks `CNN Train/Infer` as `SKIP` and normalizes the total score over the active weights.
