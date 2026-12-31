#!/usr/bin/env python3
"""Render the juzhen-bench cross-platform leaderboard bar chart (assets/leaderboard.png)."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

# Measured leaderboard data: (name, backend_label, backend_kind, basic, fundamental, advanced, total, note_star)
DEVICES = [
    ("NVIDIA GeForce RTX 4090", "CUDA", "cuda", 1641.3, 5525.8, 6792.1, 13959.1, False),
    ("NVIDIA L4", "CUDA", "cuda", 613.0, 1954.8, 3021.4, 5589.2, False),
    ("NVIDIA GeForce RTX 4060 Laptop", "CUDA", "cuda", 393.8, 1155.1, 2106.9, 3655.7, False),
    ("Apple M5 Pro", "Metal GPU", "metal", 396.3, 572.5, 2072.0, 3040.8, False),
    ("NVIDIA Tesla T4", "CUDA", "cuda", 318.7, 805.9, 1524.3, 2648.9, False),
    ("Apple M5 Pro", "CPU · Accelerate", "cpu", 89.2, 145.0, 400.2, 634.4, True),
    ("AMD Zen 4 Laptop", "CPU · Windows", "cpu", 28.1, 28.5, 106.1, 162.7, False),
    ("Intel Xeon @ 2.20GHz", "CPU · Colab Ref", "cpu", 20.0, 20.0, 60.0, 100.0, False),
    ("Intel Xeon 2-vCPU @ 2.00GHz", "CPU · Colab", "cpu", 8.3, 12.4, 46.2, 66.9, False),
]

COLORS = {
    "bg": "#0d1117",
    "card": "#131924",
    "border": "#263042",
    "grid": "#1e293b",
    "text": "#f1f5f9",
    "muted": "#94a3b8",
    "dim": "#64748b",
    "basic": "#22d3ee",        # cyan
    "fundamental": "#3b82f6",  # blue
    "advanced": "#a855f7",     # purple
}

BADGE_STYLES = {
    "cuda": ("#064e3b", "#34d399"),
    "metal": ("#0c4a6e", "#38bdf8"),
    "cpu": ("#27272a", "#cbd5e1"),
}

RANK_COLORS = {
    1: "#fbbf24",  # gold
    2: "#e2e8f0",  # silver
    3: "#f59e0b",  # bronze
}


def render_chart(out_path: Path) -> None:
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False

    n = len(DEVICES)
    fig_w, fig_h = 12.0, 7.1
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=200, facecolor=COLORS["bg"])

    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor=COLORS["bg"])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Outer rounded card
    card = FancyBboxPatch(
        (0.015, 0.022), 0.97, 0.956,
        boxstyle="round,pad=0.0,rounding_size=0.020",
        facecolor=COLORS["card"],
        edgecolor=COLORS["border"],
        linewidth=1.2,
    )
    ax.add_patch(card)

    # Title & subtitle
    ax.text(
        0.045, 0.924, "JUZHEN-BENCH  LEADERBOARD",
        color=COLORS["text"], fontsize=16.5, fontweight="bold",
        va="center", ha="left",
    )
    ax.text(
        0.045, 0.883,
        "Cross-Platform ML Benchmark  ·  Reference CPU = 100  ·  Higher is Faster",
        color=COLORS["muted"], fontsize=9.8, va="center", ha="left",
    )

    # Stacked category legend (top-right, cleanly spaced and right-aligned)
    legend_items = [
        ("Core Ops (20)", COLORS["basic"], 0.548),
        ("Classic Nets (20)", COLORS["fundamental"], 0.680),
        ("Generative (60)", COLORS["advanced"], 0.832),
    ]
    ly = 0.922
    for label, col, lx in legend_items:
        pill = FancyBboxPatch(
            (lx, ly - 0.0085), 0.014, 0.017,
            boxstyle="round,pad=0.0,rounding_size=0.004",
            facecolor=col, edgecolor="none",
        )
        ax.add_patch(pill)
        ax.text(
            lx + 0.020, ly, label,
            color=COLORS["text"], fontsize=9.0, fontweight="normal",
            va="center", ha="left",
        )

    # Subtle header divider
    ax.plot([0.045, 0.955], [0.852, 0.852], color=COLORS["border"], linewidth=0.9)

    # Bar plot geometry
    x_rank = 0.054
    x_label = 0.084
    x_bar_left = 0.360
    x_bar_right = 0.835
    bar_span = x_bar_right - x_bar_left
    max_val = 14500.0

    # Row Y positions (with breathing room below header divider and between GPU / CPU)
    y_top = 0.778
    row_step = 0.070
    gpu_cpu_gap = 0.032

    ys = []
    for i in range(n):
        extra = gpu_cpu_gap if i >= 5 else 0.0
        ys.append(y_top - i * row_step - extra)

    y_bottom_grid = ys[-1] - 0.036
    y_top_grid = ys[0] + 0.032

    # Column header labels sitting cleanly between header divider (0.852) and row #1
    y_col_hdr = 0.824
    ax.text(
        x_label, y_col_hdr, "Hardware",
        color=COLORS["dim"], fontsize=8.3, fontweight="bold",
        va="center", ha="left",
    )
    ax.text(
        0.903, y_col_hdr, "Score",
        color=COLORS["dim"], fontsize=8.3, fontweight="bold",
        va="center", ha="right",
    )
    ax.text(
        0.955, y_col_hdr, "vs CPU",
        color=COLORS["dim"], fontsize=8.3, fontweight="bold",
        va="center", ha="right",
    )

    # Vertical gridlines & axis ticks
    ticks = [0, 2000, 4000, 6000, 8000, 10000, 12000, 14000]
    for t in ticks:
        xt = x_bar_left + (t / max_val) * bar_span
        ax.plot(
            [xt, xt], [y_bottom_grid, y_top_grid],
            color=COLORS["grid"], linewidth=0.85,
            linestyle="-" if t == 0 else "--", zorder=1,
        )
        lbl = "0" if t == 0 else f"{t // 1000}k"
        ax.text(
            xt, y_bottom_grid - 0.013, lbl,
            color=COLORS["dim"], fontsize=8.4, va="top", ha="center",
            family="DejaVu Sans Mono",
        )

    # Subtle GPU / CPU tier divider
    y_sep = 0.5 * (ys[4] + ys[5])
    ax.plot(
        [0.045, 0.955], [y_sep, y_sep],
        color=COLORS["border"], linewidth=0.85, linestyle=":", zorder=2,
    )
    ax.text(
        0.955, y_sep + 0.008, "▲ GPU",
        color=COLORS["dim"], fontsize=7.4, fontweight="bold", va="bottom", ha="right",
    )
    ax.text(
        0.955, y_sep - 0.008, "▼ CPU",
        color=COLORS["dim"], fontsize=7.4, fontweight="bold", va="top", ha="right",
    )

    bar_h = 0.036

    for idx, (name, backend, kind, b_sc, f_sc, a_sc, total, starred) in enumerate(DEVICES):
        rank = idx + 1
        y = ys[idx]

        # Rank number
        r_col = RANK_COLORS.get(rank, COLORS["dim"])
        ax.text(
            x_rank, y, f"#{rank}",
            color=r_col, fontsize=10.5 if rank <= 3 else 9.5,
            fontweight="bold", va="center", ha="center",
            family="DejaVu Sans Mono",
        )

        # Chip name + backend pill
        ax.text(
            x_label, y + 0.011, name,
            color=COLORS["text"], fontsize=9.8, fontweight="bold",
            va="center", ha="left",
        )
        bg_b, fg_b = BADGE_STYLES[kind]
        ax.text(
            x_label, y - 0.014, f" {backend} ",
            color=fg_b, fontsize=7.3, fontweight="bold",
            va="center", ha="left",
            bbox=dict(
                boxstyle="round,pad=0.18,rounding_size=0.25",
                facecolor=bg_b, edgecolor="none",
            ),
        )

        # Honest linear stacked bar width (no background track; narrow bars keep proportional visual order)
        total_w = max(0.0022, (total / max_val) * bar_span)
        seg_sum = b_sc + f_sc + a_sc
        w_b = (b_sc / seg_sum) * total_w
        w_f = (f_sc / seg_sum) * total_w
        w_a = (a_sc / seg_sum) * total_w

        # Rounded right cap (adaptive rounding for narrow CPU bars so segments stay sharp)
        rnd = min(0.0045, total_w * 0.35)
        clip_pill = FancyBboxPatch(
            (x_bar_left, y - bar_h / 2), total_w, bar_h,
            boxstyle=f"round,pad=0.0,rounding_size={rnd}",
            facecolor="none", edgecolor="none", zorder=3,
        )
        ax.add_patch(clip_pill)

        x_cur = x_bar_left
        for seg_w, seg_col in (
            (w_b, COLORS["basic"]),
            (w_f, COLORS["fundamental"]),
            (w_a, COLORS["advanced"]),
        ):
            rect = Rectangle(
                (x_cur, y - bar_h / 2), seg_w, bar_h,
                facecolor=seg_col, edgecolor="none", zorder=3,
            )
            rect.set_clip_path(clip_pill)
            ax.add_patch(rect)
            x_cur += seg_w

        # Right-column score & vs CPU multiplier
        score_str = f"~{total:,.0f}*" if starred else f"{total:,.1f}"
        mult_str = f"{total / 100.0:.1f}×"

        ax.text(
            0.903, y, score_str,
            color=COLORS["text"], fontsize=10.0, fontweight="bold",
            va="center", ha="right", family="DejaVu Sans Mono",
        )
        ax.text(
            0.955, y, mult_str,
            color=COLORS["muted"], fontsize=8.8,
            va="center", ha="right", family="DejaVu Sans Mono",
        )

    # Footer footnote
    ax.text(
        0.045, 0.045,
        "* Apple M5 Pro CPU normalized over 90/100 active weight (macOS wheel binds Conv2d to Metal GPU).  "
        "Powered by Juzhen (FP32).",
        color=COLORS["dim"], fontsize=8.0, va="center", ha="left",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, facecolor=COLORS["bg"])
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    repo = Path(__file__).resolve().parent.parent
    render_chart(repo / "assets" / "leaderboard.png")
