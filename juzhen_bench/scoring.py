"""Score aggregation and formatted reporting for juzhen-bench."""

from typing import Dict, List
from .tasks import TaskResult

CATEGORY_META = [
    ("basic", "Basic / 基础 (GEMM & JVP)", 20.0),
    ("fundamental", "Fundamental / 基本 (MLP & CNN)", 20.0),
    ("advanced", "Advanced / 高级 (Transformers)", 60.0),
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


def format_simple_header(sys_info: Dict) -> str:
    dev = sys_info["device"].upper()
    hw = sys_info["gpu_name"] if sys_info["device"] == "gpu" else sys_info["cpu_model"]
    return f"juzhen-bench  |  {dev}: {hw} ({sys_info['juzhen_backend']})"


def format_simple_line(r: TaskResult) -> str:
    if r.status == "ok":
        return f"{r.spec.name:<28} {r.score:8.1f} / {r.spec.weight:.0f}"
    return f"{r.spec.name:<28} {'SKIP':>8} / {r.spec.weight:.0f}"


def format_simple_footer(summary: Dict) -> str:
    sep = "-" * 44
    if summary["active_weight"] < summary["possible_weight"]:
        tot = summary["normalized_total_score"]
        extra = f"  ({summary['active_weight']:.0f}/{summary['possible_weight']:.0f} active)"
    else:
        tot = summary["raw_total_score"]
        extra = ""
    return f"{sep}\n{'Total':<28} {tot:8.1f} / {summary['possible_weight']:.0f}{extra}"


def format_simple_report(sys_info: Dict, results: List[TaskResult], summary: Dict) -> str:
    lines = [format_simple_header(sys_info)]
    lines.extend(format_simple_line(r) for r in results)
    lines.append(format_simple_footer(summary))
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
