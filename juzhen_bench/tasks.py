"""ML benchmark suite workloads built on Juzhen."""

from dataclasses import dataclass
import time
from typing import Callable, List, Optional

import numpy as np
import juzhen as jz
from juzhen import nn, optim


@dataclass
class TaskSpec:
    key: str
    category: str       # "core_ops" | "classic_nets" | "generative"
    name: str
    weight: float
    unit: str           # e.g. "TFLOPS", "samples/s", "img/s", "tok/s"
    ref_ms: float       # Baseline reference latency in ms (score = weight * ref_ms / ms)
    description: str


@dataclass
class TaskResult:
    spec: TaskSpec
    status: str         # "ok" | "skipped" | "error"
    ms_per_step: Optional[float] = None
    throughput: Optional[float] = None
    iters: int = 0
    score: Optional[float] = None
    note: str = ""


# Reference timings (ms/step) calibrated to a 100-point baseline CPU
# (Google Colab Intel Xeon @ 2.20 GHz, FP32). Faster hardware scales linearly above 100.
TASK_SPECS: List[TaskSpec] = [
    # Core Ops (GEMM & JVP/VJP: 20 pts)
    TaskSpec("gemm_5000", "core_ops", "GEMM 5000x5000", 10.0, "TFLOPS", 375.0,
             "FP32 5000x5000 matrix multiplication (250 GFLOPs)"),
    TaskSpec("jvp_fwd", "core_ops", "JVP Forward (Transformer)", 5.0, "samples/s", 180.0,
             "Forward-mode Jacobian-vector product on 4-block Transformer"),
    TaskSpec("jvp_bwd", "core_ops", "VJP Backward (Transformer)", 5.0, "samples/s", 210.0,
             "Reverse-mode forward+backward pass on 4-block Transformer"),

    # Classic Nets (MLP & CNN on random 32x32 data: 20 pts)
    TaskSpec("mlp_train", "classic_nets", "MLP Train (32x32)", 5.0, "samples/s", 40.0,
             "3-hidden-layer MLP training step (batch=256, 32x32 -> 1024-1024-512 -> 10)"),
    TaskSpec("mlp_infer", "classic_nets", "MLP Inference (32x32)", 5.0, "samples/s", 10.0,
             "3-hidden-layer MLP forward inference (batch=256, 32x32 -> 1024-1024-512 -> 10)"),
    TaskSpec("cnn_train", "classic_nets", "CNN Train (1x32x32)", 5.0, "samples/s", 620.0,
             "3-Conv (64-128-128) + MLP CNN training step (batch=128, 1x32x32 -> 10)"),
    TaskSpec("cnn_infer", "classic_nets", "CNN Inference (1x32x32)", 5.0, "samples/s", 180.0,
             "3-Conv (64-128-128) + MLP CNN forward inference (batch=128, 1x32x32 -> 10)"),

    # Generative (Transformers on random 3x32x32 data: 60 pts)
    TaskSpec("cont_diff_train", "generative", "Continuous Diffusion Train", 10.0, "img/s", 250.0,
             "DiT Rectified Flow training on 3x32x32 (4x4 patches, 4-block bidirectional Transformer)"),
    TaskSpec("cont_diff_infer", "generative", "Continuous Diffusion Infer", 10.0, "img/s", 970.0,
             "DiT 8-step Euler denoising sampling on 3x32x32 (batch=16)"),
    TaskSpec("disc_diff_train", "generative", "Discrete Diffusion Train", 10.0, "tok/s", 500.0,
             "Masked discrete diffusion (MDLM) training (seq=128, 4-block bidirectional Transformer)"),
    TaskSpec("disc_diff_infer", "generative", "Discrete Diffusion Infer", 10.0, "tok/s", 1800.0,
             "Masked discrete diffusion 8-step parallel unmasking (seq=128, batch=16)"),
    TaskSpec("ar_lm_train", "generative", "Autoregressive CharLM Train", 10.0, "tok/s", 520.0,
             "Causal char-level Transformer training (seq=128, V=256, batch=16)"),
    TaskSpec("ar_lm_infer", "generative", "Autoregressive CharLM Infer", 10.0, "tok/s", 310.0,
             "Causal char-level Transformer autoregressive generation (16 tokens, batch=1)"),
]

SPEC_BY_KEY = {s.key: s for s in TASK_SPECS}


def _sync(device):
    if device == "gpu":
        jz.synchronize()


def _measure(fn: Callable[[], None], device: str, warmup: int = 2,
             min_iters: int = 3, min_seconds: float = 0.6, max_iters: int = 50):
    """Run warmup, then time iterations with device sync; return (median_ms, count)."""
    for _ in range(warmup):
        fn()
    _sync(device)

    times_ms = []
    t_total_start = time.perf_counter()
    for _ in range(max_iters):
        t0 = time.perf_counter()
        fn()
        _sync(device)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        times_ms.append(dt_ms)
        if len(times_ms) >= min_iters and (time.perf_counter() - t_total_start) >= min_seconds:
            break

    times_ms.sort()
    mid = len(times_ms) // 2
    median_ms = times_ms[mid] if len(times_ms) % 2 == 1 else 0.5 * (times_ms[mid - 1] + times_ms[mid])
    return median_ms, len(times_ms)


def _timing_params(device: str, quick: bool, heavy: bool = False):
    if quick:
        return dict(warmup=1, min_iters=2, min_seconds=0.25, max_iters=15)
    if device == "cpu" and heavy:
        return dict(warmup=1, min_iters=2, min_seconds=0.5, max_iters=5)
    if device == "gpu":
        return dict(warmup=3, min_iters=5, min_seconds=0.8, max_iters=60)
    return dict(warmup=1, min_iters=3, min_seconds=0.6, max_iters=20)


def _ok(key: str, ms: float, throughput: float, iters: int, note: str = "") -> TaskResult:
    spec = SPEC_BY_KEY[key]
    score = spec.weight * (spec.ref_ms / max(ms, 1e-6))
    return TaskResult(spec=spec, status="ok", ms_per_step=ms, throughput=throughput,
                      iters=iters, score=score, note=note)


def _skip(key: str, note: str) -> TaskResult:
    return TaskResult(spec=SPEC_BY_KEY[key], status="skipped", note=note)


# ----------------------------------------------------------------------
# Category 1: 基础 (GEMM 5000x5000 + JVP Forward / VJP Backward)
# ----------------------------------------------------------------------


def bench_gemm(device: str, quick: bool) -> List[TaskResult]:
    n = 5000
    A = jz.randn(n, n, device=device)
    B = jz.randn(n, n, device=device)
    out = [None]

    def step():
        out[0] = A @ B

    ms, iters = _measure(step, device, **_timing_params(device, quick, heavy=True))
    tflops = (2.0 * n * n * n) / (ms * 1e9)
    del A, B, out
    jz.empty_cache()
    return [_ok("gemm_5000", ms, tflops, iters)]


def bench_jvp_pair(device: str, quick: bool) -> List[TaskResult]:
    # 4-block bidirectional Transformer operating on 3x32x32 image patches (64 tokens x 48 dims)
    batch, seq_len, patch_dim = 16, 64, 48
    d_model, d_ff, heads, blocks = 256, 1024, 4, 4

    net = nn.Sequential(
        nn.Dense(patch_dim, d_model, activation="relu"),
        nn.PositionEmbedding(seq_len),
        *[nn.Transformer(d_model, d_model, d_ff, seq_len, batch, heads=heads, causal=False) for _ in range(blocks)],
        nn.LayerNorm(),
        nn.Linear(patch_dim),
        device=device,
    )
    x = jz.randn(batch * seq_len, patch_dim, device=device)
    tangent = jz.randn(batch * seq_len, patch_dim, device=device)
    target = jz.randn(batch * seq_len, patch_dim, device=device)

    def fwd_jvp():
        _ = net.jvp(x, tangent)

    def bwd_vjp():
        y = net(x)
        loss = nn.mse(y, target)
        net.backward(loss.grad)

    tp = _timing_params(device, quick, heavy=True)
    ms_jvp, it_jvp = _measure(fwd_jvp, device, **tp)
    ms_bwd, it_bwd = _measure(bwd_vjp, device, **tp)

    del net, x, tangent, target
    jz.empty_cache()
    return [
        _ok("jvp_fwd", ms_jvp, batch / (ms_jvp / 1000.0), it_jvp),
        _ok("jvp_bwd", ms_bwd, batch / (ms_bwd / 1000.0), it_bwd),
    ]


# ----------------------------------------------------------------------
# Category 2: 基本 (MLP & CNN on random 32x32 data)
# ----------------------------------------------------------------------


def bench_mlp_pair(device: str, quick: bool, rng: np.random.Generator) -> List[TaskResult]:
    batch, dim, classes = 256, 32 * 32, 10
    net = nn.Sequential(
        nn.Dense(dim, 1024, activation="relu"),
        nn.Dense(1024, activation="relu"),
        nn.Dense(512, activation="relu"),
        nn.Linear(classes),
        device=device,
    )
    x = jz.randn(batch, dim, device=device)
    y = rng.integers(0, classes, size=batch, dtype=np.int64)
    # Build network before creating optimizer
    _ = net(x)
    opt = optim.AdamW(net.parameters(), lr=1e-3)

    def train_step():
        opt.zero_grad()
        loss = nn.softmax_cross_entropy(net(x), y)
        net.backward(loss.grad)
        opt.step()

    def infer_step():
        _ = net.predict(x)

    tp = _timing_params(device, quick, heavy=(device == "cpu"))
    ms_tr, it_tr = _measure(train_step, device, **tp)
    ms_in, it_in = _measure(infer_step, device, **tp)

    del net, opt, x
    jz.empty_cache()
    return [
        _ok("mlp_train", ms_tr, batch / (ms_tr / 1000.0), it_tr),
        _ok("mlp_infer", ms_in, batch / (ms_in / 1000.0), it_in),
    ]


def bench_cnn_pair(device: str, quick: bool, rng: np.random.Generator) -> List[TaskResult]:
    batch, classes = 128, 10
    try:
        net = nn.Sequential(
            nn.Conv2d(1, 64, 3, image_size=32, batch_size=batch, padding=1, stride=1, relu=True),
            nn.Conv2d(64, 128, 3, image_size=32, batch_size=batch, padding=1, stride=2, relu=True),
            nn.Conv2d(128, 128, 3, image_size=16, batch_size=batch, padding=1, stride=2, relu=True),
            nn.Dense(256, activation="relu"),
            nn.Linear(classes),
            device=device,
        )
        x = jz.randn(batch, 1 * 32 * 32, device=device)
        _ = net(x)
    except ValueError as exc:
        if "Conv2d is not available" in str(exc):
            msg = f"Conv2d unavailable on '{device}' in this build (use pyjuzhen CPU wheel for CPU Conv2d)"
            return [_skip("cnn_train", msg), _skip("cnn_infer", msg)]
        raise

    y = rng.integers(0, classes, size=batch, dtype=np.int64)
    opt = optim.AdamW(net.parameters(), lr=1e-3)

    def train_step():
        opt.zero_grad()
        loss = nn.softmax_cross_entropy(net(x), y)
        net.backward(loss.grad)
        opt.step()

    def infer_step():
        _ = net.predict(x)

    tp = _timing_params(device, quick, heavy=(device == "cpu"))
    ms_tr, it_tr = _measure(train_step, device, **tp)
    ms_in, it_in = _measure(infer_step, device, **tp)

    del net, opt, x
    jz.empty_cache()
    return [
        _ok("cnn_train", ms_tr, batch / (ms_tr / 1000.0), it_tr),
        _ok("cnn_infer", ms_in, batch / (ms_in / 1000.0), it_in),
    ]


# ----------------------------------------------------------------------
# Category 3: 高级 (Transformers on random 3x32x32 data)
# ----------------------------------------------------------------------


def bench_continuous_diffusion(device: str, quick: bool) -> List[TaskResult]:
    # Random 3x32x32 images patchified into 4x4 patches -> seq_len=64, patch_dim=48 (64*48 = 3072)
    batch, seq_len, patch_dim = 16, 64, 48
    d_model, d_ff, heads, blocks = 256, 1024, 4, 4
    n_euler_steps = 8

    net = nn.Sequential(
        nn.Dense(patch_dim + 1, d_model, activation="relu"),
        nn.PositionEmbedding(seq_len),
        *[nn.Transformer(d_model, d_model, d_ff, seq_len, batch, heads=heads, causal=False) for _ in range(blocks)],
        nn.LayerNorm(),
        nn.Linear(patch_dim),
        device=device,
    )

    # Generate random 3x32x32 clean data and Gaussian noise, reshaped as (batch * 64, 48)
    x1 = jz.randn(batch * seq_len, patch_dim, device=device)
    x0 = jz.randn(batch * seq_len, patch_dim, device=device)
    t_col = jz.rand(batch * seq_len, 1, device=device)
    _ = net(jz.hstack([x0, t_col]))
    opt = optim.AdamW(net.parameters(), lr=3e-4)

    def train_step():
        xt = x0 * (1.0 - t_col) + x1 * t_col
        opt.zero_grad()
        pred = net(jz.hstack([xt, t_col]))
        loss = nn.mse(pred, x1 - x0)
        net.backward(loss.grad)
        opt.step()

    t_grid = [jz.ones(batch * seq_len, 1, device=device) * (s / n_euler_steps) for s in range(n_euler_steps)]
    dt = 1.0 / n_euler_steps

    def infer_step():
        x = x0
        for s in range(n_euler_steps):
            v = net.predict(jz.hstack([x, t_grid[s]]))
            x = x + v * dt

    tp = _timing_params(device, quick, heavy=True)
    ms_tr, it_tr = _measure(train_step, device, **tp)
    ms_in, it_in = _measure(infer_step, device, **tp)

    del net, opt, x0, x1, t_col, t_grid
    jz.empty_cache()
    return [
        _ok("cont_diff_train", ms_tr, batch / (ms_tr / 1000.0), it_tr),
        _ok("cont_diff_infer", ms_in, batch / (ms_in / 1000.0), it_in, note=f"{n_euler_steps} Euler steps"),
    ]


def bench_discrete_diffusion(device: str, quick: bool, rng: np.random.Generator) -> List[TaskResult]:
    # Quantized discrete tokens derived from random 3x32x32 data (seq_len=128, V=256 + MASK=256)
    batch, seq_len, vocab = 16, 128, 256
    mask_id = vocab
    d_model, d_ff, heads, blocks = 256, 1024, 4, 4
    n_unmask_steps = 8

    net = nn.Sequential(
        nn.Embedding(vocab + 1, d_model),
        nn.PositionEmbedding(seq_len),
        *[nn.Transformer(d_model, d_model, d_ff, seq_len, batch, heads=heads, causal=False) for _ in range(blocks)],
        nn.LayerNorm(),
        nn.Linear(vocab),
        device=device,
    )

    # Synthesize 3x32x32 random bytes and stride-sample 128 discrete tokens per sample
    raw_imgs = rng.integers(0, vocab, size=(batch, 3 * 32 * 32), dtype=np.int64)
    clean_ids = np.ascontiguousarray(raw_imgs[:, ::24])       # (batch, 128)
    mask_flags = rng.random((batch, seq_len)) < 0.5
    corrupted_ids = np.where(mask_flags, mask_id, clean_ids)
    weights = np.where(mask_flags.ravel(), 2.0 / (batch * seq_len), 0.0).astype(np.float32)
    weights_jz = jz.array(weights.reshape(-1, 1), device=device)
    clean_flat = clean_ids.ravel()

    _ = net(corrupted_ids)
    opt = optim.AdamW(net.parameters(), lr=3e-4)

    def train_step():
        opt.zero_grad()
        logits = net(corrupted_ids)
        loss = nn.masked_softmax_cross_entropy(logits, clean_flat, weights_jz)
        net.backward(loss.grad)
        opt.step()

    tokens_per_step = seq_len // n_unmask_steps

    def infer_step():
        cur = np.full((batch, seq_len), mask_id, dtype=np.int64)
        for step in range(n_unmask_steps):
            logits = net.predict(cur)
            probs = jz.softmax(logits, axis=1)
            conf = jz.max(probs, axis=1).numpy().reshape(batch, seq_len)
            preds = jz.argmax(logits).reshape(batch, seq_len)
            # Only consider still-masked positions
            conf = np.where(cur == mask_id, conf, -1.0)
            k = seq_len - step * tokens_per_step if step == n_unmask_steps - 1 else tokens_per_step
            pick = np.argpartition(conf, -k, axis=1)[:, -k:]
            rows = np.arange(batch)[:, None]
            cur[rows, pick] = preds[rows, pick]

    tp = _timing_params(device, quick, heavy=True)
    ms_tr, it_tr = _measure(train_step, device, **tp)
    ms_in, it_in = _measure(infer_step, device, **tp)

    del net, opt, weights_jz
    jz.empty_cache()
    return [
        _ok("disc_diff_train", ms_tr, (batch * seq_len) / (ms_tr / 1000.0), it_tr),
        _ok("disc_diff_infer", ms_in, (batch * seq_len) / (ms_in / 1000.0), it_in, note=f"{n_unmask_steps} unmask steps"),
    ]


def bench_autoregressive_lm(device: str, quick: bool, rng: np.random.Generator) -> List[TaskResult]:
    # Causal character/byte-level Transformer (V=256, seq_len=128) on random 3x32x32 byte streams
    batch, seq_len, vocab = 16, 128, 256
    d_model, d_ff, heads, blocks = 256, 1024, 4, 4
    n_gen_tokens = 16

    net = nn.Sequential(
        nn.Embedding(vocab, d_model),
        nn.PositionEmbedding(seq_len),
        *[nn.Transformer(d_model, d_model, d_ff, seq_len, batch, heads=heads, causal=True) for _ in range(blocks)],
        nn.LayerNorm(),
        nn.Linear(vocab),
        device=device,
    )

    raw_bytes = rng.integers(0, vocab, size=(batch, 3 * 32 * 32), dtype=np.int64)
    seq = np.ascontiguousarray(raw_bytes[:, :seq_len + 1])
    x_in = np.ascontiguousarray(seq[:, :-1])
    y_tgt = np.ascontiguousarray(seq[:, 1:]).ravel()

    _ = net(x_in)
    opt = optim.AdamW(net.parameters(), lr=3e-4)

    def train_step():
        opt.zero_grad()
        logits = net(x_in)
        loss = nn.softmax_cross_entropy(logits, y_tgt)
        net.backward(loss.grad)
        opt.step()

    gen = net.copy(batch_size=1)
    init_window = np.ascontiguousarray(x_in[0:1, :])

    def infer_step():
        window = init_window.copy()
        for _ in range(n_gen_tokens):
            logits = gen.predict(window)
            next_id = int(jz.argmax(logits[-1])[0])
            window[0, :-1] = window[0, 1:]
            window[0, -1] = next_id

    tp = _timing_params(device, quick, heavy=True)
    ms_tr, it_tr = _measure(train_step, device, **tp)
    ms_in, it_in = _measure(infer_step, device, **tp)

    del net, gen, opt
    jz.empty_cache()
    return [
        _ok("ar_lm_train", ms_tr, (batch * seq_len) / (ms_tr / 1000.0), it_tr),
        _ok("ar_lm_infer", ms_in, n_gen_tokens / (ms_in / 1000.0), it_in, note=f"{n_gen_tokens} gen tokens, batch=1"),
    ]


def run_all_benchmarks(device: str, quick: bool = False, seed: int = 42,
                       on_result: Optional[Callable[[TaskResult], None]] = None) -> List[TaskResult]:
    jz.manual_seed(seed)
    rng = np.random.default_rng(seed)

    runners = [
        lambda: bench_gemm(device, quick),
        lambda: bench_jvp_pair(device, quick),
        lambda: bench_mlp_pair(device, quick, rng),
        lambda: bench_cnn_pair(device, quick, rng),
        lambda: bench_continuous_diffusion(device, quick),
        lambda: bench_discrete_diffusion(device, quick, rng),
        lambda: bench_autoregressive_lm(device, quick, rng),
    ]

    results: List[TaskResult] = []
    for run in runners:
        batch_res = run()
        for r in batch_res:
            results.append(r)
            if on_result is not None:
                on_result(r)
    return results
