# juzhen-bench

Cross-platform machine learning benchmark suite (CPU / NVIDIA CUDA / AMD ROCm / Apple Silicon Metal) powered by [Juzhen](https://github.com/anewgithubname/Juzhen).

Pick a device (`cpu` or `gpu`) at startup, run a few timed iterations of each workload (with warmup & device synchronization), and get a structured 100-weight performance score report.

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

- A machine matching the baseline Colab Xeon CPU scores **~100 points**.
- A machine 20× faster scores **~2,000 points** (no artificial ceiling, so high-end GPUs separate cleanly).
- Every task runs warmup iterations + adaptive timed iterations with `jz.synchronize()` on GPU and reports median latency (`ms/step`) and throughput (`TFLOPS`, `samples/s`, `img/s`, `tok/s`).

## Quick Start

### 1. Google Colab

Open `colab_bench.ipynb` in Google Colab:
1. Choose **`device = "gpu"`** (on a T4/L4/A100 GPU runtime) or **`device = "cpu"`** (on a CPU runtime) in Cell 1.
2. Run all cells — it automatically installs `pyjuzhen-cu12` (for GPU) or `pyjuzhen` (for CPU), runs all 13 benchmarks, prints the full score table, and plots a visual summary chart.

### 2. Local CLI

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
# Run directly from the repository
python run_bench.py --device gpu
python run_bench.py --device cpu

# Or install the CLI entrypoint
pip install -e .
juzhen-bench --device gpu --json results_gpu.json
juzhen-bench --device cpu --quick
```

> **Note on `Conv2d` across builds**: In Juzhen 0.1.2, GPU wheels (`pyjuzhen-cu12`, `pyjuzhen-rocm7`, and Apple Silicon `pyjuzhen`) bind `Conv2d` to the GPU device only, while Linux/Windows `pyjuzhen` binds `Conv2d` to CPU. If you run `--device cpu` inside a GPU wheel, `juzhen-bench` gracefully skips `CNN Train/Infer` and reports both the raw score and normalized score.
