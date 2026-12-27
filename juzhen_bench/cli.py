"""Command-line interface for juzhen-bench."""

import argparse
import json
import sys
import time

import juzhen as jz

from .hardware import collect_system_info
from .scoring import (
    build_json_payload,
    format_report,
    format_simple_footer,
    format_simple_header,
    format_simple_line,
    summarize_scores,
)
from .tasks import run_all_benchmarks


def run_benchmark(device=None, quick=False, seed=42, json_out=None, verbose=False, quiet=False):
    """Programmatic entrypoint (convenient for Jupyter / Google Colab).

    By default prints the compact score summary (item score / baseline, ---, Total).
    Pass verbose=True for per-step latencies, throughputs, and category subtotals.
    """
    if device is None or device == "auto":
        device = "gpu" if jz.has_gpu() else "cpu"
    if device not in ("cpu", "gpu"):
        raise ValueError(f"device must be 'cpu', 'gpu', or 'auto', got {device!r}")
    if device == "gpu" and not jz.has_gpu():
        raise RuntimeError(
            "Requested --device gpu, but Juzhen reports has_gpu() == False. "
            "Make sure you installed pyjuzhen-cu12 (NVIDIA), pyjuzhen-rocm7 (AMD), or pyjuzhen on Apple Silicon, "
            "and that a GPU runtime is attached."
        )

    sys_info = collect_system_info(jz, device)
    if not quiet:
        if verbose:
            print(f"Running juzhen-bench on device='{device}' "
                  f"(backend={sys_info['juzhen_backend']}, pkg={sys_info['juzhen_package']})")
            if device == "gpu":
                print(f"GPU: {sys_info['gpu_name']}")
            else:
                print(f"CPU: {sys_info['cpu_model']} ({sys_info['cpu_cores']} threads)")
            print()
        else:
            print(format_simple_header(sys_info), flush=True)

    def _progress(r):
        if quiet:
            return
        if verbose:
            if r.status == "ok":
                print(f"  [done] {r.spec.name:<28} {r.ms_per_step:8.2f} ms  "
                      f"({r.throughput:8.2f} {r.spec.unit})  -> {r.score:6.1f} pts", flush=True)
            else:
                print(f"  [skip] {r.spec.name:<28} {r.note}", flush=True)
        else:
            print(format_simple_line(r), flush=True)

    t0 = time.perf_counter()
    results = run_all_benchmarks(device=device, quick=quick, seed=seed, on_result=_progress)
    elapsed = time.perf_counter() - t0
    summary = summarize_scores(results)

    if not quiet:
        if verbose:
            print()
            print(format_report(sys_info, results, summary, elapsed))
        else:
            print(format_simple_footer(summary))

    payload = build_json_payload(sys_info, results, summary, elapsed)
    if json_out:
        with open(json_out, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        if not quiet and verbose:
            print(f"Saved JSON report to {json_out}")
    return payload


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="juzhen-bench",
        description="Cross-platform ML benchmark suite (CPU / CUDA / ROCm / Metal) powered by Juzhen.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "gpu"],
        help="Target device to benchmark (default: auto -> gpu if available else cpu).",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run fewer iterations per task for a faster smoke test.",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Print detailed latency, throughput, and hardware table.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    parser.add_argument("--json", dest="json_out", help="Write full results to a JSON file.")
    args = parser.parse_args(argv)

    try:
        run_benchmark(
            device=args.device,
            quick=args.quick,
            seed=args.seed,
            json_out=args.json_out,
            verbose=args.verbose,
        )
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
