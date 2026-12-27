# juzhen-bench

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1q0nLO4TeKs-RnzgDah7FXXXscHgAuLZv)

Cross-platform machine learning benchmark suite (CPU / NVIDIA CUDA / AMD ROCm / Apple Silicon Metal) powered by [Juzhen](https://github.com/anewgithubname/Juzhen).

## One-Line Run / 一键跑分

### macOS & Linux (auto-detects Apple Silicon Metal / NVIDIA CUDA / CPU)

```bash
curl -fsSL https://raw.githubusercontent.com/anewgithubname/juzhen-bench/main/scripts/bench.sh | bash
```

Pass flags after `--` (e.g., force CPU or show detailed latencies):

```bash
curl -fsSL https://raw.githubusercontent.com/anewgithubname/juzhen-bench/main/scripts/bench.sh | bash -s -- --device cpu
curl -fsSL https://raw.githubusercontent.com/anewgithubname/juzhen-bench/main/scripts/bench.sh | bash -s -- --verbose
```

### Windows (PowerShell — auto-detects NVIDIA CUDA / CPU)

```powershell
irm https://raw.githubusercontent.com/anewgithubname/juzhen-bench/main/scripts/bench.ps1 | iex
```

Force CPU or AMD ROCm 7 on Windows:

```powershell
$env:JUZHEN_BENCH_DEVICE="cpu"; irm https://raw.githubusercontent.com/anewgithubname/juzhen-bench/main/scripts/bench.ps1 | iex
$env:JUZHEN_BENCH_BACKEND="rocm"; irm https://raw.githubusercontent.com/anewgithubname/juzhen-bench/main/scripts/bench.ps1 | iex
```

> Both scripts create an isolated cached virtual environment (`~/.cache/juzhen-bench` on macOS/Linux, `%LOCALAPPDATA%\juzhen-bench` on Windows), install the right `pyjuzhen` wheel for your hardware without touching your system Python, and run the benchmark immediately.

### Google Colab

Click the **Open In Colab** badge above (or open the [Colab Notebook](https://colab.research.google.com/drive/1q0nLO4TeKs-RnzgDah7FXXXscHgAuLZv)), select `DEVICE = "gpu"` or `"cpu"`, and click **Runtime → Run all**.

## Example Output (Default Simple Mode)

```text
juzhen-bench  |  GPU: Apple M5 Pro (metal)
════════════════════════════════════════════════════════════════
Basic (20)
  GEMM 5000x5000               ███▋░░░░░░░░░░░░░░░░░░░░     86.8
  JVP Forward (Transformer)    ██████▊░░░░░░░░░░░░░░░░░    163.0
  VJP Backward (Transformer)   ██████▏░░░░░░░░░░░░░░░░░    146.5
────────────────────────────────────────────────────────────────
Fundamental (20)
  MLP Train (32x32)            ████▊░░░░░░░░░░░░░░░░░░░    113.1
  MLP Inference (32x32)        ███▉░░░░░░░░░░░░░░░░░░░░     92.8
  CNN Train (1x32x32)          ██████▊░░░░░░░░░░░░░░░░░    164.0
  CNN Inference (1x32x32)      ████████▍░░░░░░░░░░░░░░░    202.6
────────────────────────────────────────────────────────────────
Advanced (60)
  Continuous Diffusion Train   ██████████████▏░░░░░░░░░    341.4
  Continuous Diffusion Infer   ████████████████████████    579.0
  Discrete Diffusion Train     █████████████▍░░░░░░░░░░    323.8
  Discrete Diffusion Infer     ██████████████▊░░░░░░░░░    355.9
  Autoregressive CharLM Train  ██████████████░░░░░░░░░░    338.2
  Autoregressive CharLM Infer  █████▌░░░░░░░░░░░░░░░░░░    133.7
════════════════════════════════════════════════════════════════
Total: 3,040.8 (ref CPU = 100)
  Basic 396.3  |  Fundamental 572.5  |  Advanced 2,072.0
```

Pass `-v` / `--verbose` for full latency (`ms/step`), throughput (`TFLOPS`, `samples/s`, `tok/s`), hardware details, and category subtotals.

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
