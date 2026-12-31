"""Score aggregation and formatted reporting for juzhen-bench."""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, List

if TYPE_CHECKING:
    from .tasks import TaskResult

CATEGORY_META = [
    ("core_ops", "Core Ops (GEMM & JVP/VJP)", 20.0),
    ("classic_nets", "Classic Nets (MLP & CNN)", 20.0),
    ("generative", "Generative (Diffusion & CharLM Transformers)", 60.0),
]


def summarize_scores(results: List[TaskResult]) -> Dict:
    categories = {}
    total_score = 0.0
    total_active_weight = 0.0
    total_possible_weight = 0.0

    for cat_key, cat_label, cat_weight in CATEGORY_META:
        cat_items = [r for r in results if r.spec.category == cat_key]
        active = [r for r in cat_items if r.status == "ok" and r.score is not None]
        raw_score = sum(r.score for r in active)
        active_w = sum(r.spec.weight for r in active)
        possible_w = sum(r.spec.weight for r in cat_items)
        normalized = (raw_score * (possible_w / active_w)) if active_w > 0 else 0.0

        categories[cat_key] = {
            "label": cat_label,
            "weight": cat_weight,
            "active_weight": active_w,
            "raw_score": raw_score,
            "normalized_score": normalized,
        }
        total_score += raw_score
        total_active_weight += active_w
        total_possible_weight += possible_w

    normalized_total = (
        total_score * (total_possible_weight / total_active_weight)
        if total_active_weight > 0 else 0.0
    )

    return {
        "categories": categories,
        "raw_total_score": total_score,
        "normalized_total_score": normalized_total,
        "active_weight": total_active_weight,
        "possible_weight": total_possible_weight,
    }


def _fmt_throughput(value: float, unit: str) -> str:
    if unit == "TFLOPS":
        return f"{value:6.3f} TFLOPS"
    if value >= 10000:
        return f"{value / 1000.0:6.1f}k {unit}"
    if value >= 100:
        return f"{value:7.1f} {unit}"
    return f"{value:7.2f} {unit}"


import os
import sys

# Ink-Black (native foreground) / Ash-Grey / Cinnabar-Red palette
# Matches leaderboard.png, logo.png, and website; uses native terminal foreground
# for Core Ops so it renders as crisp black on light terminals and readable ivory/white
# on dark terminals (never invisible black-on-black).
# Each entry: (cat_key, display_title, (r, g, b) | None, xterm_256_fallback | None)
SIMPLE_CATEGORIES = [
    ("core_ops", "Core Ops", None, None),                  # Native Ink (black on light / bright on dark)
    ("classic_nets", "Classic Nets", (132, 128, 122), 244),  # Warm Ash Grey (#84807A)
    ("generative", "Generative", (194, 52, 46), 160),      # Cinnabar Red (#C2342E)
]
_TOTAL_COLOR = ((194, 52, 46), 160)  # Cinnabar Red (#C2342E)


def _use_color(color=None) -> bool:
    if color is not None:
        return bool(color)
    if os.environ.get("NO_COLOR") is not None:
        return False
    return bool(getattr(sys.stdout, "isatty", lambda: False)() or "ipykernel" in sys.modules)


def _supports_truecolor() -> bool:
    ct = os.environ.get("COLORTERM", "").lower()
    if ct in ("truecolor", "24bit"):
        return True
    if os.environ.get("WT_SESSION") or "ipykernel" in sys.modules:
        return True
    tp = os.environ.get("TERM_PROGRAM", "")
    return tp in ("iTerm.app", "WezTerm", "vscode", "ghostty", "Hyper")


def _fg(rgb, idx_256, enabled: bool, truecolor: bool) -> str:
    if not enabled or (rgb is None and idx_256 is None):
        return ""
    if truecolor and rgb is not None:
        r, g, b = rgb
        return f"\033[38;2;{r};{g};{b}m"
    if idx_256 is not None:
        return f"\033[38;5;{idx_256}m"
    return ""


def _supports_unicode_blocks() -> bool:
    enc = getattr(sys.stdout, "encoding", None) or "utf-8"
    try:
        "█▏▌×".encode(enc)
        return True
    except (UnicodeEncodeError, LookupError):
        return False


def _render_bar(value: float, max_value: float, width: int = 22, use_unicode: bool = True) -> str:
    if max_value <= 0 or value <= 0:
        return " " * width
    ratio = min(max(value / max_value, 0.0), 1.0)
    if not use_unicode:
        filled = max(1, int(round(ratio * width)))
        return "#" * filled + " " * (width - filled)
    eighths = max(1, int(round(ratio * width * 8)))
    full, rem = divmod(eighths, 8)
    partials = ("", "▏", "▎", "▍", "▌", "▋", "▊", "▉")
    if full >= width:
        return "█" * width
    bar = "█" * full
    if rem > 0:
        bar += partials[rem]
        pad = width - full - 1
    else:
        pad = width - full
    return bar + " " * max(0, pad)


def format_simple_header(sys_info: Dict) -> str:
    dev = sys_info["device"].upper()
    hw = sys_info["gpu_name"] if sys_info["device"] == "gpu" else sys_info["cpu_model"]
    return f"juzhen-bench  |  {dev}: {hw} ({sys_info['juzhen_backend']})"


def format_simple_report(sys_info: Dict, results: List[TaskResult], summary: Dict,
                         bar_width: int = 22, color=None) -> str:
    use_clr = _use_color(color)
    use_tc = _supports_truecolor() if use_clr else False
    use_uni = _supports_unicode_blocks()

    RST = "\033[0m" if use_clr else ""
    BOLD = "\033[1m" if use_clr else ""
    DIM = "\033[2m" if use_clr else ""
    TOTAL_CLR = _fg(_TOTAL_COLOR[0], _TOTAL_COLOR[1], use_clr, use_tc)
    mul = "×" if use_uni else "x"

    # Scale bars by speedup vs baseline CPU (score / weight) so weight-5 and
    # weight-10 tasks are visually comparable on the same footing.
    speedups = [
        r.score / r.spec.weight
        for r in results
        if r.status == "ok" and r.score is not None and r.spec.weight > 0
    ]
    max_speedup = max(speedups) if speedups else 1.0

    # Row layout: "  <28> <bar_width> <8>  <7>" -> 2+28+1+bar_width+1+8+2+7 = bar_width + 49
    prefix_w = 2 + 28 + 1 + bar_width + 1
    line_w = prefix_w + 8 + 2 + 7
    top_sep = ("═" if use_uni else "=") * line_w
    mid_sep = ("─" if use_uni else "-") * line_w

    lines = [
        f"{BOLD}{format_simple_header(sys_info)}{RST}",
        f"{DIM}{top_sep}{RST}",
    ]

    for idx, (cat_key, cat_title, cat_rgb, cat_256) in enumerate(SIMPLE_CATEGORIES):
        clr = _fg(cat_rgb, cat_256, use_clr, use_tc)
        cat_info = summary["categories"][cat_key]
        plain_head = f"{cat_title} ({cat_info['weight']:.0f})"
        styled_head = f"{BOLD}{clr}{cat_title}{RST} {DIM}({cat_info['weight']:.0f}){RST}"
        if idx == 0:
            pad = " " * max(1, prefix_w - len(plain_head))
            lines.append(f"{styled_head}{pad}{DIM}{'Score':>8}  {'vs CPU':>7}{RST}")
        else:
            lines.append(styled_head)
        for r in results:
            if r.spec.category != cat_key:
                continue
            if r.status == "ok" and r.score is not None:
                speedup = r.score / r.spec.weight if r.spec.weight > 0 else 0.0
                bar = _render_bar(speedup, max_speedup, width=bar_width, use_unicode=use_uni)
                sp_str = f"{speedup:.1f}{mul}"
                lines.append(
                    f"  {r.spec.name:<28} {clr}{bar}{RST} {BOLD}{r.score:8.1f}{RST}  {DIM}{sp_str:>7}{RST}"
                )
            else:
                empty = " " * bar_width
                lines.append(f"  {r.spec.name:<28} {DIM}{empty} {'SKIP':>8}  {'-':>7}{RST}")
        if idx < len(SIMPLE_CATEGORIES) - 1:
            lines.append(f"{DIM}{mid_sep}{RST}")

    lines.append(f"{DIM}{top_sep}{RST}")

    if summary["active_weight"] < summary["possible_weight"]:
        tot = summary["normalized_total_score"]
        suffix = (
            f" {DIM}({tot / 100.0:.1f}{mul} ref CPU, "
            f"{summary['active_weight']:.0f}/{summary['possible_weight']:.0f} active){RST}"
        )
    else:
        tot = summary["raw_total_score"]
        suffix = f" {DIM}({tot / 100.0:.1f}{mul} ref CPU){RST}"

    c_sc = summary["categories"]["core_ops"]["normalized_score"]
    n_sc = summary["categories"]["classic_nets"]["normalized_score"]
    g_sc = summary["categories"]["generative"]["normalized_score"]
    lines.append(
        f"{BOLD}{TOTAL_CLR}Total: {tot:,.1f}{RST}{suffix}"
    )
    lines.append(
        f"  {DIM}Core Ops {c_sc:,.1f}  |  Classic Nets {n_sc:,.1f}  |  Generative {g_sc:,.1f}{RST}"
    )
    return "\n".join(lines)


def format_report(sys_info: Dict, results: List[TaskResult], summary: Dict, total_elapsed_s: float) -> str:
    lines = []
    sep = "=" * 92
    sub = "-" * 92
    lines.append(sep)
    lines.append("  JUZHEN-BENCH  |  Cross-Platform ML Performance Report")
    lines.append(sep)
    lines.append(f"  Device tested   : {sys_info['device'].upper()}  (backend: {sys_info['juzhen_backend']}, has_gpu: {sys_info['has_gpu']})")
    lines.append(f"  Juzhen package  : {sys_info['juzhen_package']}")
    lines.append(f"  GPU             : {sys_info['gpu_name']}")
    lines.append(f"  CPU             : {sys_info['cpu_model']} ({sys_info['cpu_cores']} threads, OPENBLAS={sys_info['openblas_threads']})")
    lines.append(f"  OS / Python     : {sys_info['os']} / Python {sys_info['python']}")
    lines.append(sep)
    lines.append(f"  {'Benchmark':<30} {'Wt':>4} {'Latency':>12} {'Throughput':>18} {'Score':>9}  Note")
    lines.append(sub)

    for cat_key, cat_label, _ in CATEGORY_META:
        lines.append(f"  [{cat_label}]")
        for r in results:
            if r.spec.category != cat_key:
                continue
            if r.status == "ok":
                lat = f"{r.ms_per_step:9.2f} ms"
                thr = _fmt_throughput(r.throughput, r.spec.unit)
                sc = f"{r.score:9.1f}"
                note = f"({r.iters} iters" + (f", {r.note})" if r.note else ")")
            else:
                lat = f"{'SKIPPED':>12}"
                thr = f"{'-':>18}"
                sc = f"{'-':>9}"
                note = r.note
            lines.append(f"    {r.spec.name:<28} {r.spec.weight:4.0f} {lat} {thr:>18} {sc}  {note}")
        cat = summary["categories"][cat_key]
        if cat["active_weight"] < cat["weight"]:
            lines.append(f"    -> Category Subtotal: {cat['raw_score']:.1f} (normalized {cat['normalized_score']:.1f}, "
                         f"{cat['active_weight']:.0f}/{cat['weight']:.0f} wt active)")
        else:
            lines.append(f"    -> Category Subtotal: {cat['raw_score']:.1f}  (baseline ref = {cat['weight']:.0f}.0)")
        lines.append(sub)

    raw_tot = summary["raw_total_score"]
    norm_tot = summary["normalized_total_score"]
    if summary["active_weight"] < summary["possible_weight"]:
        lines.append(
            f"  FINAL SCORE ({sys_info['device'].upper()}):  {norm_tot:8.1f}  "
            f"(raw {raw_tot:.1f} over {summary['active_weight']:.0f}/{summary['possible_weight']:.0f} weight; "
            f"baseline CPU ref = 100.0)"
        )
    else:
        lines.append(
            f"  FINAL SCORE ({sys_info['device'].upper()}):  {raw_tot:8.1f}  "
            f"(baseline CPU ref = 100.0; higher is faster)"
        )
    lines.append(f"  Total benchmark wall time: {total_elapsed_s:.1f} s")
    lines.append(sep)
    return "\n".join(lines)


def build_json_payload(sys_info: Dict, results: List[TaskResult], summary: Dict, total_elapsed_s: float) -> Dict:
    return {
        "system": sys_info,
        "summary": summary,
        "total_elapsed_s": total_elapsed_s,
        "results": [
            {
                "key": r.spec.key,
                "category": r.spec.category,
                "name": r.spec.name,
                "weight": r.spec.weight,
                "ref_ms": r.spec.ref_ms,
                "unit": r.spec.unit,
                "status": r.status,
                "ms_per_step": r.ms_per_step,
                "throughput": r.throughput,
                "iters": r.iters,
                "score": r.score,
                "note": r.note,
            }
            for r in results
        ],
    }
