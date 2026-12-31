#!/usr/bin/env python3
"""Render the juzhen-bench cross-platform leaderboard bar chart (assets/leaderboard.png).

Color palette sourced from Traditional Colors of Japan (日本の伝統色):
https://en.wikipedia.org/wiki/Traditional_colors_of_Japan
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

# Measured leaderboard data: (name, backend_label, backend_kind, core_ops, classic_nets, generative, total, note_star)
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

# Traditional Colors of Japan (日本の伝統色, exact Wikipedia hex values)
COLORS = {
    "bg": "#171412",           # 黒色 Kokushoku (Black)
    "card": "#252321",         # 黒橡 Kurotsurubami (Black chestnut oak / warm sumi)
    "border": "#393432",       # 藍墨茶 Aisumicha (Indigo ink brown)
    "grid": "#352925",         # 檳榔子染 Binrōjizome (Subtle warm grid)
    "text": "#EBF6F7",         # 藍白 Aijiro (Indigo white)
    "muted": "#B9A193",        # 白鼠 Shironezumi (White mouse)
    "dim": "#97867C",          # 銀鼠 Ginnezumi (Silver-grey)
    "core_ops": "#48929B",     # 浅葱色 Asagi-iro (Mineral light blue-teal)
    "classic_nets": "#D3B17D", # 蒸栗色 Mushikuri-iro (Steamed chestnut gold)
    "generative": "#CB6649",   # 遠州茶 Enshūcha (Warm terracotta)
}

BADGE_STYLES = {
    "cuda": ("#374231", "#A5BA93"),   # 千歳緑 Chitosemidori / 白緑 Byakuroku
    "metal": ("#264348", "#86ABA5"),  # 藍色 Ai-iro / 水色 Mizu-iro
    "cpu": ("#393432", "#C6C2B6"),    # 藍墨茶 Aisumicha / 瓶覗 Kamenozoki
}

RANK_COLORS = {
    1: "#E3B130",  # 菜の花色 Nanohanacha (Antique gold)
    2: "#C6C2B6",  # 瓶覗 Kamenozoki (Porcelain silver)
    3: "#BE7F51",  # 黄土色 Ōdo-iro (Ochre bronze)
}


def _pick_font(candidates: list[str], fallback: str) -> str:
    available = {f.name for f in fm.fontManager.ttflist}
    for name in candidates:
        if name in available:
            return name
    return fallback


def render_chart(out_path: Path) -> None:
    font_title = _pick_font(["IBM Plex Serif", "Inter Display", "Inter"], "DejaVu Serif")
    font_sans = _pick_font(["IBM Plex Sans", "Inter", "Helvetica Neue"], "DejaVu Sans")
    font_mono = _pick_font(["IBM Plex Mono", "JetBrains Mono", "SF Mono"], "DejaVu Sans Mono")

    plt.rcParams["font.family"] = font_sans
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

    # Title & subtitle (refined editorial serif title + clean humanist sans subtitle)
    ax.text(
        0.045, 0.924, "Juzhen-Bench Leaderboard",
        color=COLORS["text"], fontsize=18.5, fontweight="semibold",
        family=font_title, va="center", ha="left",
    )
    ax.text(
        0.045, 0.880,
        "Cross-Platform ML Performance  ·  Reference CPU = 100  ·  Higher is Faster",
        color=COLORS["muted"], fontsize=9.6, fontweight="normal",
        family=font_sans, va="center", ha="left",
    )

    # Stacked category legend (top-right, cleanly spaced and flush with right edge)
    legend_items = [
        ("Core Ops (20)", COLORS["core_ops"], 0.588),
        ("Classic Nets (20)", COLORS["classic_nets"], 0.715),
        ("Generative (60)", COLORS["generative"], 0.855),
    ]
    ly = 0.922
    for label, col, lx in legend_items:
        pill = FancyBboxPatch(
            (lx, ly - 0.008), 0.013, 0.016,
            boxstyle="round,pad=0.0,rounding_size=0.004",
            facecolor=col, edgecolor="none",
        )
        ax.add_patch(pill)
        ax.text(
            lx + 0.019, ly, label,
            color=COLORS["text"], fontsize=9.2, fontweight="medium",
            family=font_sans, va="center", ha="left",
        )

    # Subtle header divider
    ax.plot([0.045, 0.955], [0.850, 0.850], color=COLORS["border"], linewidth=0.9)

    # Bar plot geometry
    x_rank = 0.054
    x_label = 0.084
    x_bar_left = 0.352
    x_bar_right = 0.835
    bar_span = x_bar_right - x_bar_left
    max_val = 14500.0

    y_top = 0.778
    row_step = 0.070
    gpu_cpu_gap = 0.032

    ys = []
    for i in range(n):
        extra = gpu_cpu_gap if i >= 5 else 0.0
        ys.append(y_top - i * row_step - extra)

    y_bottom_grid = ys[-1] - 0.036
    y_top_grid = ys[0] + 0.032

    # Column header labels
    y_col_hdr = 0.823
    ax.text(
        x_label, y_col_hdr, "HARDWARE",
        color=COLORS["dim"], fontsize=8.0, fontweight="semibold",
        family=font_sans, va="center", ha="left",
    )
    ax.text(
        0.903, y_col_hdr, "SCORE",
        color=COLORS["dim"], fontsize=8.0, fontweight="semibold",
        family=font_sans, va="center", ha="right",
    )
    ax.text(
        0.955, y_col_hdr, "VS CPU",
        color=COLORS["dim"], fontsize=8.0, fontweight="semibold",
        family=font_sans, va="center", ha="right",
    )

    # Vertical gridlines & axis ticks
    ticks = [0, 2000, 4000, 6000, 8000, 10000, 12000, 14000]
    for t in ticks:
        xt = x_bar_left + (t / max_val) * bar_span
        ax.plot(
            [xt, xt], [y_bottom_grid, y_top_grid],
            color=COLORS["border"] if t == 0 else COLORS["grid"],
            linewidth=0.9 if t == 0 else 0.85,
            linestyle="-" if t == 0 else "--", zorder=1,
        )
        lbl = "0" if t == 0 else f"{t // 1000}k"
        ax.text(
            xt, y_bottom_grid - 0.013, lbl,
            color=COLORS["dim"], fontsize=8.4, fontweight="normal",
            va="top", ha="center", family=font_mono,
        )

    # Subtle GPU / CPU tier divider
    y_sep = 0.5 * (ys[4] + ys[5])
    ax.plot(
        [0.045, 0.955], [y_sep, y_sep],
        color=COLORS["border"], linewidth=0.9, linestyle=":", zorder=2,
    )
    ax.text(
        0.955, y_sep + 0.008, "↑ GPU",
        color=COLORS["dim"], fontsize=7.6, fontweight="semibold",
        family=font_sans, va="bottom", ha="right",
    )
    ax.text(
        0.955, y_sep - 0.008, "↓ CPU",
        color=COLORS["dim"], fontsize=7.6, fontweight="semibold",
        family=font_sans, va="top", ha="right",
    )

    bar_h = 0.035

    for idx, (name, backend, kind, c_sc, n_sc, g_sc, total, starred) in enumerate(DEVICES):
        rank = idx + 1
        y = ys[idx]

        # Rank number
        r_col = RANK_COLORS.get(rank, COLORS["dim"])
        ax.text(
            x_rank, y, f"#{rank}",
            color=r_col, fontsize=10.2 if rank <= 3 else 9.4,
            fontweight="semibold" if rank <= 3 else "medium",
            va="center", ha="center", family=font_mono,
        )

        # Chip name + backend pill
        ax.text(
            x_label, y + 0.011, name,
            color=COLORS["text"], fontsize=10.2, fontweight="semibold",
            family=font_sans, va="center", ha="left",
        )
        bg_b, fg_b = BADGE_STYLES[kind]
        ax.text(
            x_label, y - 0.015, f" {backend} ",
            color=fg_b, fontsize=7.4, fontweight="medium",
            family=font_sans, va="center", ha="left",
            bbox=dict(
                boxstyle="round,pad=0.18,rounding_size=0.25",
                facecolor=bg_b, edgecolor="none",
            ),
        )

        # Honest linear stacked bar width
        total_w = max(0.0022, (total / max_val) * bar_span)
        seg_sum = c_sc + n_sc + g_sc
        w_c = (c_sc / seg_sum) * total_w
        w_n = (n_sc / seg_sum) * total_w
        w_g = (g_sc / seg_sum) * total_w

        rnd = min(0.0045, total_w * 0.35)
        clip_pill = FancyBboxPatch(
            (x_bar_left, y - bar_h / 2), total_w, bar_h,
            boxstyle=f"round,pad=0.0,rounding_size={rnd}",
            facecolor="none", edgecolor="none", zorder=3,
        )
        ax.add_patch(clip_pill)

        x_cur = x_bar_left
        for seg_w, seg_col in (
            (w_c, COLORS["core_ops"]),
            (w_n, COLORS["classic_nets"]),
            (w_g, COLORS["generative"]),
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
            color=COLORS["text"], fontsize=10.2, fontweight="semibold",
            va="center", ha="right", family=font_mono,
        )
        ax.text(
            0.955, y, mult_str,
            color=COLORS["muted"], fontsize=8.8, fontweight="normal",
            va="center", ha="right", family=font_mono,
        )

    # Footer footnote
    ax.text(
        0.045, 0.045,
        "* Apple M5 Pro CPU normalized over 90/100 active weight (macOS wheel binds Conv2d to Metal GPU).  "
        "Powered by Juzhen (FP32).",
        color=COLORS["dim"], fontsize=8.1, fontweight="normal",
        family=font_sans, va="center", ha="left",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, facecolor=COLORS["bg"])
    plt.close(fig)
    print(f"Saved {out_path} (fonts: title={font_title}, sans={font_sans}, mono={font_mono})")


if __name__ == "__main__":
    repo = Path(__file__).resolve().parent.parent
    render_chart(repo / "assets" / "leaderboard.png")
