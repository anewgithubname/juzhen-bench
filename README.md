<p align="center">
  <img src="https://raw.githubusercontent.com/anewgithubname/juzhen-bench/main/assets/logo.png" alt="juzhen-bench" width="600" />
</p>

<p align="center">
  <a href="https://anewgithubname.github.io/juzhen-bench/"><img src="https://img.shields.io/badge/Website-juzhen--bench-B82924?style=flat" alt="Website" /></a>
  <a href="https://pypi.org/project/juzhen-bench/"><img src="https://img.shields.io/pypi/v/juzhen-bench" alt="PyPI" /></a>
  <a href="https://colab.research.google.com/github/anewgithubname/juzhen-bench/blob/main/colab_bench.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab" /></a>
</p>

**juzhen-bench** is a lightweight, cross-platform machine learning benchmark suite built on [Juzhen](https://github.com/anewgithubname/Juzhen). It measures real-world ML training and inference performance across **CPUs**, **NVIDIA GPUs (CUDA 12)**, **AMD GPUs (ROCm 7)**, and **Apple Silicon GPUs (Metal)** using the exact same workload code, and summarizes the results into a single comparable score anchored to a 100-point reference CPU.

---

## Running with `uvx`

Install [`uv`](https://docs.astral.sh/uv/) if you do not have it yet (`curl -LsSf https://astral.sh/uv/install.sh | sh` on macOS/Linux, or `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"` on Windows). `uvx` runs `juzhen-bench` in a disposable sandbox with zero permanent installation.

| Target Hardware | OS | Command |
|---|---|---|
| **Apple Silicon GPU (Metal)** | macOS (arm64) | `uvx --from "juzhen-bench[cpu]" juzhen-bench` |
| **Apple Silicon CPU** | macOS (arm64) | `uvx --from "juzhen-bench[cpu]" juzhen-bench --device cpu` |
| **CPU (x86_64)** | Linux / Windows | `uvx --from "juzhen-bench[cpu]" juzhen-bench` |
| **NVIDIA GPU (CUDA 12)** | Linux / Windows | `uvx --from "juzhen-bench[cu12]" juzhen-bench` |
| **AMD GPU (ROCm 7)** | Windows x64 | See command below |

**Windows AMD GPU (ROCm 7.2.1):**

```powershell
uvx --from "juzhen-bench[rocm7]" `
  --with "https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/rocm_sdk_core-7.2.1-py3-none-win_amd64.whl" `
  --with "https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/rocm_sdk_libraries_custom-7.2.1-py3-none-win_amd64.whl" `
  juzhen-bench
```

**Useful flags:**

```bash
# Detailed report (per-task ms/step, TFLOPS / samples/s / tok/s, full hardware info)
uvx --from "juzhen-bench[cu12]" juzhen-bench --verbose

# Quick smoke run (fewer iterations) & save JSON results
uvx --from "juzhen-bench[cpu]" juzhen-bench --quick --json result.json

# Force uvx to fetch the latest juzhen-bench release
uvx --refresh --from "juzhen-bench[cpu]" juzhen-bench
```

---

## Leaderboard

![juzhen-bench Leaderboard](https://raw.githubusercontent.com/anewgithubname/juzhen-bench/main/assets/leaderboard.png)

<details>
<summary>Detailed category scores table</summary>

| Rank | Hardware & Backend | Core Ops (20) | Classic Nets (20) | Generative (60) | **Total** | **vs Ref CPU** |
|---:|---|---:|---:|---:|---:|---:|
| 1 | **NVIDIA GeForce RTX 4090 (CUDA)** | `1,641.3` | `5,525.8` | `6,792.1` | **`13,959.1`** | `139.6×` |
| 2 | **NVIDIA L4 (CUDA)** | `613.0` | `1,954.8` | `3,021.4` | **`5,589.2`** | `55.9×` |
| 3 | **NVIDIA GeForce RTX 4060 Laptop (CUDA)** | `393.8` | `1,155.1` | `2,106.9` | **`3,655.7`** | `36.6×` |
| 4 | **Apple M5 Pro (Metal GPU)** | `396.3` | `572.5` | `2,072.0` | **`3,040.8`** | `30.4×` |
| 5 | **NVIDIA Tesla T4 (CUDA)** | `318.7` | `805.9` | `1,524.3` | **`2,648.9`** | `26.5×` |
| 6 | **AMD Radeon 8060S (ROCm GPU)** | `187.8` | `342.3` | `888.9` | **`1,419.0`** | `14.2×` |
| 7 | **Apple M5 Pro (CPU, Accelerate)** | `89.2` | `~145*` | `400.2` | **`~634`** | `6.3×` |
| 8 | **AMD Ryzen AI Max+ 395 (CPU, Zen 5)** | `49.4` | `29.1` | `104.9` | **`183.4`** | `1.8×` |
| 9 | **AMD Zen 4 Laptop CPU (Windows)** | `28.1` | `28.5` | `106.1` | **`162.7`** | `1.6×` |
| 10 | **Google Colab Intel Xeon @ 2.20GHz (CPU)** | `20.0` | `20.0` | `60.0` | **`100.0`** | `1.0×` |
| 11 | **Intel Core Ultra 7 258V (CPU, Lunar Lake)** | `9.9` | `14.6` | `54.0` | **`78.6`** | `0.8×` |
| 12 | **Google Colab 2-vCPU Xeon @ 2.00GHz (CPU)** | `8.3` | `12.4` | `46.2` | **`66.9`** | `0.7×` |

*\*Apple M5 Pro CPU score is normalized over 90/100 active weight because the macOS `pyjuzhen` Metal build binds `Conv2d` to the GPU.*

</details>

---

## Methodology & Benchmark Suite

### Testing Pipeline & Scoring

1. **Deterministic setup**: Each run initializes Juzhen and NumPy with a fixed seed (`--seed 42`) and synthesizes random FP32 tensors / token sequences on the target device (`cpu` or `gpu`).
2. **Warmup & synchronized timing**: Every task runs warmup iterations first (to trigger JIT/kernel caching and allocator warmup), then executes an adaptive number of timed iterations (at least `min_iters` and `min_seconds`, up to `max_iters`), calling `jz.synchronize()` after each GPU step so asynchronous kernels are accurately measured. The **median latency** (`ms/step`) is recorded to filter out OS/thermal jitter.
3. **Memory cleanup**: Between task groups, tensors and optimizers are freed and `jz.empty_cache()` is called so earlier benchmarks do not affect later ones.
4. **Reference-ratio scoring (100 total weight)**: Each task $i$ with weight $w_i$ and reference latency $T_i^{\text{ref}}$ (measured on the baseline Google Colab Intel Xeon @ 2.20 GHz CPU in FP32) is scored linearly:

$$\text{score}_i = w_i \times \frac{T_i^{\text{ref}}}{T_i}, \qquad \text{speedup}_i = \frac{T_i^{\text{ref}}}{T_i} = \frac{\text{score}_i}{w_i}$$

- A machine matching the baseline CPU scores **100.0** (`1.0×`); a machine 30× faster scores **3,000.0** (`30.0×`) with no artificial score ceiling.
- If a task is unavailable on the selected device/wheel (for example, running `--device cpu` with a GPU wheel where `Conv2d` is GPU-only), it is marked `SKIP` and the total score is normalized across active weights.

### Tasks & What Each Measures

#### 1. Core Ops (`20` pts) — Linear Algebra & Automatic Differentiation

| Task | Wt | Workload | Performance Dimension Tested |
|---|---:|---|---|
| **GEMM 5000×5000** | 10 | Single-precision (`FP32`) `5000 × 5000` matrix multiplication (`250 GFLOPs`) | Peak dense FP32 compute throughput and vendor BLAS / GPU GEMM efficiency (`cuBLAS`, `rocBLAS`, `MPS`, `OpenBLAS`/`Accelerate`) |
| **JVP Forward** | 5 | Forward-mode Jacobian-vector product (`net.jvp`) through a 4-block bidirectional Transformer (`batch=16, seq=64, d=256`) | Forward-mode AD efficiency and tangent-propagation overhead (critical for MeanFlow, PINNs, Neural ODEs, and Hessian-vector products) |
| **VJP Backward** | 5 | Reverse-mode forward + MSE loss + backward pass through the same 4-block Transformer | Standard backpropagation throughput, activation memory traffic, and gradient accumulation efficiency |

#### 2. Classic Nets (`20` pts, `32×32` synthetic data) — MLP & CNN Workloads

| Task | Wt | Workload | Performance Dimension Tested |
|---|---:|---|---|
| **MLP Train** | 5 | 3-hidden-layer MLP (`1024 → 1024 → 1024 → 512 → 10`, ReLU, `batch=256`) + `softmax_cross_entropy` + `AdamW` | Medium-matrix GEMM throughput, optimizer state update bandwidth, and per-step kernel launch overhead |
| **MLP Inference** | 5 | Forward pass (`net.predict`) of the same MLP (`batch=256`) | Pure forward-pass latency and memory bandwidth without gradient/optimizer overhead |
| **CNN Train** | 5 | 3-layer `Conv2d` (`1→64→128→128`, 3×3 kernels with strided downsampling) + MLP head (`batch=128`) + `AdamW` | Convolution kernel performance (`cuDNN`, `MIOpen`, `MPSGraph`, CPU im2col+GEMM), spatial cache locality, and feature-map memory bandwidth |
| **CNN Inference** | 5 | Forward pass (`net.predict`) of the same CNN (`batch=128`) | Batched vision inference throughput and convolution forward-kernel efficiency |

#### 3. Generative (`60` pts, `3×32×32` synthetic data) — Diffusion & Autoregressive Transformers

All six generative tasks use a 4-block Transformer backbone (`d_model=256, d_ff=1024, 4 heads`):

| Task | Wt | Workload | Performance Dimension Tested |
|---|---:|---|---|
| **Continuous Diffusion Train** | 10 | DiT Rectified Flow on `3×32×32` images (`4×4` patches → 64 tokens, bidirectional attention, velocity MSE + `AdamW`, `batch=16`) | Dense bidirectional Transformer training, QKV/FFN compute balance, and activation memory throughput |
| **Continuous Diffusion Infer** | 10 | 8-step Euler ODE denoising loop (`batch=16`) | Multi-step iterative batched inference throughput and sustained GPU/CPU utilization |
| **Discrete Diffusion Train** | 10 | Masked Discrete Diffusion (MDLM, `seq=128, V=256+MASK`, bidirectional attention, `masked_softmax_cross_entropy` + `AdamW`, `batch=16`) | Longer-sequence attention (`O(L²)` scaling), embedding lookup, and vocabulary projection throughput |
| **Discrete Diffusion Infer** | 10 | 8-step parallel confidence-based unmasking (`batch=16`, `softmax` + `argmax` + top-k selection per step) | Parallel iterative decoding, reduction/softmax ops, and host–device synchronization overhead |
| **Autoregressive CharLM Train** | 10 | Causal character/byte-level Transformer (`seq=128, V=256`, causal attention, `softmax_cross_entropy` + `AdamW`, `batch=16`) | Causal masked self-attention training and parallel token-level training throughput (LLM pretraining pattern) |
| **Autoregressive CharLM Infer** | 10 | Autoregressive 16-token sequential decoding loop (`batch=1`, sliding context window of 128 tokens) | Single-batch decode latency, kernel launch overhead, and memory-bandwidth-bound generation (LLM decode bottleneck) |
