#!/usr/bin/env python3
"""Render the juzhen-bench cross-platform leaderboard bar chart (assets/leaderboard.png).

Clean crisp stacked horizontal bars in Black (Core Ops) / Grey (Classic Nets) / Red (Generative)
on a serene warm-ivory card with calligraphy 「矩」 + red chop seal in the bottom-right corner.
"""

from pathlib import Path
import numpy as np
from PIL import Image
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
    ("AMD Radeon 8060S", "ROCm GPU", "rocm", 187.8, 342.3, 888.9, 1419.0, False),
    ("Apple M5 Pro", "CPU · Accelerate", "cpu", 89.2, 145.0, 400.2, 634.4, True),
    ("AMD Ryzen AI Max+ 395", "CPU · Zen 5", "cpu", 49.4, 29.1, 104.9, 183.4, False),
    ("AMD Zen 4 Laptop", "CPU · Windows", "cpu", 28.1, 28.5, 106.1, 162.7, False),
    ("Intel Xeon @ 2.20GHz", "CPU · Colab Ref", "cpu", 20.0, 20.0, 60.0, 100.0, False),
    ("Intel Core Ultra 7 258V", "CPU · Lunar Lake", "cpu", 9.9, 14.6, 54.0, 78.6, False),
    ("Intel Xeon 2-vCPU @ 2.00GHz", "CPU · Colab", "cpu", 8.3, 12.4, 46.2, 66.9, False),
]

# Dunhuang Mineral Palette (敦煌岩彩 · 石青 / 雌黄 / 朱砂) on warm Xuan paper
COLORS = {
    "card": "#F8F5EE",
    "paper_light": "#F8F5EE",
    "border": "#D6D0C5",
    "divider": "#E2DDD4",
    "grid": "#EAE5DC",
    "black": "#1A1917",       # Sumi Ink text & Ouyang Xun 「矩」
    "azurite": "#3B7A9E",     # 石青 · Core Ops (20)
    "ochre": "#D49B4B",       # 雌黄 · Classic Nets (20)
    "red": "#C44536",         # 朱砂 · Generative (60) & Seal
    "muted": "#6F6B65",
    "dim": "#969188",
}

BADGE_STYLES = {
    "cuda": ("#242220", "#F6F2EA"),
    "metal": ("#F5E5E2", "#A33629"),
    "rocm": ("#E3EDF2", "#285B78"),
    "cpu": ("#E9E4DC", "#55524D"),
}

RANK_COLORS = {
    1: "#C44536",
    2: "#1A1917",
    3: "#68645E",
}


def _pick_font(candidates: list[str], fallback: str) -> str:
    available = {f.name for f in fm.fontManager.ttflist}
    for name in candidates:
        if name in available:
            return name
    return fallback


def _cjk_serif_prop() -> fm.FontProperties:
    for path in (
        "/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc",
        "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
    ):
        if Path(path).exists():
            return fm.FontProperties(fname=path)
    return fm.FontProperties(family=_pick_font(["Noto Serif CJK SC", "Songti SC"], "DejaVu Serif"), weight="bold")


def _hex_to_rgb01(hex_str: str) -> np.ndarray:
    h = hex_str.lstrip("#")
    return np.array([int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)], dtype=np.float32) / 255.0


def draw_cinnabar_seal(ax, cx: float, cy: float, size: float, char: str = "矩") -> None:
    ax.add_patch(FancyBboxPatch(
        (cx - size / 2, cy - size / 2), size, size,
        boxstyle=f"round,pad=0.0,rounding_size={size * 0.10}",
        facecolor=COLORS["red"], edgecolor="none", zorder=5,
    ))
    inset = size * 0.09
    ax.add_patch(FancyBboxPatch(
        (cx - size / 2 + inset, cy - size / 2 + inset),
        size - 2 * inset, size - 2 * inset,
        boxstyle=f"round,pad=0.0,rounding_size={size * 0.04}",
        facecolor="none", edgecolor=COLORS["paper_light"],
        linewidth=0.75, alpha=0.88, zorder=6,
    ))
    ax.text(
        cx, cy - size * 0.025, char,
        color=COLORS["paper_light"], fontsize=size * 44.0,
        fontproperties=_cjk_serif_prop(), va="center", ha="center", zorder=7,
    )


def render_chart(out_path: Path) -> None:
    repo = out_path.parent.parent
    ju_path = repo / "assets" / "brushes" / "calligraphy_ju.png"
    ju_alpha = (
        np.asarray(Image.open(ju_path).convert("RGBA"), dtype=np.float32)[:, :, 3] / 255.0
        if ju_path.exists() else None
    )

    font_title = _pick_font(["IBM Plex Serif", "Inter Display", "Inter"], "DejaVu Serif")
    font_sans = _pick_font(["IBM Plex Sans", "Inter", "Helvetica Neue"], "DejaVu Sans")
    font_mono = _pick_font(["IBM Plex Mono", "JetBrains Mono", "SF Mono"], "DejaVu Sans Mono")

    plt.rcParams["font.family"] = font_sans
    plt.rcParams["axes.unicode_minus"] = False

    n = len(DEVICES)
    n_gpu = sum(1 for d in DEVICES if d[2] != "cpu")
    fig_w, fig_h = 12.0, 8.65
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=200, facecolor="none")

    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor="none")
    ax.set_xlim(0, fig_w)
    ax.set_ylim(0, fig_h)
    ax.set_aspect("equal")
    ax.axis("off")

    # Clean rounded warm-ivory card (transparent outer corners for GitHub Light & Dark)
    pad = 0.14
    card_w, card_h = fig_w - 2 * pad, fig_h - 2 * pad
    ax.add_patch(FancyBboxPatch(
        (pad, pad), card_w, card_h,
        boxstyle="round,pad=0.0,rounding_size=0.20",
        facecolor=COLORS["card"], edgecolor=COLORS["border"], linewidth=1.3, zorder=1,
    ))

    left_m = 0.54
    right_m = fig_w - 0.54

    # Header
    y_title = fig_h - 0.60
    ax.text(
        left_m, y_title, "Juzhen-Bench Leaderboard",
        color=COLORS["black"], fontsize=18.5, fontweight="semibold",
        family=font_title, va="center", ha="left", zorder=4,
    )
    ax.text(
        left_m, y_title - 0.33,
        "Cross-Platform ML Performance  ·  Reference CPU = 100  ·  Higher is Faster",
        color=COLORS["muted"], fontsize=9.6, fontweight="normal",
        family=font_sans, va="center", ha="left", zorder=4,
    )

    # Clean solid legend pills (Dunhuang Mineral)
    legend_items = [
        ("Core Ops (20)", COLORS["azurite"], 7.06),
        ("Classic Nets (20)", COLORS["ochre"], 8.58),
        ("Generative (60)", COLORS["red"], 10.26),
    ]
    for label, col, lx in legend_items:
        ax.add_patch(FancyBboxPatch(
            (lx, y_title - 0.06), 0.15, 0.12,
            boxstyle="round,pad=0.0,rounding_size=0.035",
            facecolor=col, edgecolor="none", zorder=4,
        ))
        ax.text(
            lx + 0.22, y_title, label,
            color=COLORS["black"], fontsize=9.2, fontweight="medium",
            family=font_sans, va="center", ha="left", zorder=4,
        )

    y_hdr_line = fig_h - 1.14
    ax.plot([left_m, right_m], [y_hdr_line, y_hdr_line], color=COLORS["divider"], linewidth=1.0, zorder=2)

    x_rank = 0.65
    x_label = 1.00
    x_bar_left = 4.22
    x_bar_right = 10.02
    bar_span = x_bar_right - x_bar_left
    max_val = 14500.0
    x_score = 10.84
    x_mult = right_m

    y_top = fig_h - 1.66
    row_step = 0.495
    gpu_cpu_gap = 0.24

    ys = []
    for i in range(n):
        extra = gpu_cpu_gap if i >= n_gpu else 0.0
        ys.append(y_top - i * row_step - extra)

    y_bottom_grid = ys[-1] - 0.25
    y_top_grid = ys[0] + 0.23

    y_col_hdr = y_hdr_line - 0.19
    ax.text(x_label, y_col_hdr, "HARDWARE", color=COLORS["dim"], fontsize=8.0,
            fontweight="semibold", family=font_sans, va="center", ha="left", zorder=4)
    ax.text(x_score, y_col_hdr, "SCORE", color=COLORS["dim"], fontsize=8.0,
            fontweight="semibold", family=font_sans, va="center", ha="right", zorder=4)
    ax.text(x_mult, y_col_hdr, "VS CPU", color=COLORS["dim"], fontsize=8.0,
            fontweight="semibold", family=font_sans, va="center", ha="right", zorder=4)

    ticks = [0, 2000, 4000, 6000, 8000, 10000, 12000, 14000]
    for t in ticks:
        xt = x_bar_left + (t / max_val) * bar_span
        ax.plot(
            [xt, xt], [y_bottom_grid, y_top_grid],
            color=COLORS["border"] if t == 0 else COLORS["grid"],
            linewidth=1.0 if t == 0 else 0.85,
            linestyle="-" if t == 0 else "--", zorder=1.8,
        )
        lbl = "0" if t == 0 else f"{t // 1000}k"
        ax.text(
            xt, y_bottom_grid - 0.09, lbl,
            color=COLORS["dim"], fontsize=8.4, fontweight="normal",
            va="top", ha="center", family=font_mono, zorder=4,
        )

    y_sep = 0.5 * (ys[n_gpu - 1] + ys[n_gpu])
    ax.plot([left_m, right_m], [y_sep, y_sep], color=COLORS["divider"], linewidth=0.95, linestyle=":", zorder=2)
    ax.text(right_m, y_sep + 0.055, "↑ GPU", color=COLORS["dim"], fontsize=7.6,
            fontweight="semibold", family=font_sans, va="bottom", ha="right", zorder=4)
    ax.text(right_m, y_sep - 0.055, "↓ CPU", color=COLORS["dim"], fontsize=7.6,
            fontweight="semibold", family=font_sans, va="top", ha="right", zorder=4)

    bar_h = 0.245

    for idx, (name, backend, kind, c_sc, n_sc, g_sc, total, starred) in enumerate(DEVICES):
        rank = idx + 1
        y = ys[idx]

        r_col = RANK_COLORS.get(rank, COLORS["dim"])
        ax.text(
            x_rank, y, f"#{rank}",
            color=r_col, fontsize=10.2 if rank <= 3 else 9.4,
            fontweight="semibold" if rank <= 3 else "medium",
            va="center", ha="center", family=font_mono, zorder=4,
        )

        ax.text(
            x_label, y + 0.082, name,
            color=COLORS["black"], fontsize=10.1, fontweight="semibold",
            family=font_sans, va="center", ha="left", zorder=4,
        )
        bg_b, fg_b = BADGE_STYLES[kind]
        ax.text(
            x_label, y - 0.105, f" {backend} ",
            color=fg_b, fontsize=7.4, fontweight="medium",
            family=font_sans, va="center", ha="left", zorder=4,
            bbox=dict(
                boxstyle="round,pad=0.18,rounding_size=0.22",
                facecolor=bg_b, edgecolor="none",
            ),
        )

        # Clean solid stacked horizontal bar (Black / Grey / Red)
        total_w = max(0.028, (total / max_val) * bar_span)
        seg_sum = c_sc + n_sc + g_sc
        w_c = (c_sc / seg_sum) * total_w
        w_n = (n_sc / seg_sum) * total_w
        w_g = (g_sc / seg_sum) * total_w

        rnd = min(0.045, total_w * 0.35)
        clip_pill = FancyBboxPatch(
            (x_bar_left, y - bar_h / 2), total_w, bar_h,
            boxstyle=f"round,pad=0.0,rounding_size={rnd}",
            facecolor="none", edgecolor="none", zorder=3,
        )
        ax.add_patch(clip_pill)

        x_cur = x_bar_left
        for seg_w, seg_col in (
            (w_c, COLORS["azurite"]),
            (w_n, COLORS["ochre"]),
            (w_g, COLORS["red"]),
        ):
            rect = Rectangle(
                (x_cur, y - bar_h / 2), seg_w, bar_h,
                facecolor=seg_col, edgecolor="none", zorder=3,
            )
            rect.set_clip_path(clip_pill)
            ax.add_patch(rect)
            x_cur += seg_w

        score_str = f"~{total:,.0f}*" if starred else f"{total:,.1f}"
        mult_str = f"{total / 100.0:.1f}×"

        ax.text(
            x_score, y, score_str,
            color=COLORS["black"], fontsize=10.2, fontweight="semibold",
            va="center", ha="right", family=font_mono, zorder=4,
        )
        ax.text(
            x_mult, y, mult_str,
            color=COLORS["muted"], fontsize=8.8, fontweight="normal",
            va="center", ha="right", family=font_mono, zorder=4,
        )

    # Calligraphic 「矩」 + small red chop in the lower-right negative space
    if ju_alpha is not None:
        ju_h = 1.62
        ju_w = ju_h * (ju_alpha.shape[1] / float(ju_alpha.shape[0]))
        ju_cx = 8.48
        ju_cy = 1.98
        ju_rgba = np.zeros((ju_alpha.shape[0], ju_alpha.shape[1], 4), dtype=np.float32)
        ju_rgba[:, :, :3] = _hex_to_rgb01(COLORS["black"])[None, None, :]
        ju_rgba[:, :, 3] = ju_alpha * 0.86
        ax.imshow(
            ju_rgba,
            extent=[ju_cx - ju_w / 2, ju_cx + ju_w / 2, ju_cy - ju_h / 2, ju_cy + ju_h / 2],
            origin="upper", interpolation="bilinear", zorder=3.5,
        )
        draw_cinnabar_seal(ax, cx=ju_cx + ju_w / 2 + 0.16, cy=ju_cy - ju_h / 2 + 0.20, size=0.25, char="矩")

    ax.text(
        left_m, 0.38,
        "* Apple M5 Pro CPU normalized over 90/100 active weight (macOS wheel binds Conv2d to Metal GPU).  "
        "Powered by Juzhen (FP32).",
        color=COLORS["dim"], fontsize=8.1, fontweight="normal",
        family=font_sans, va="center", ha="left", zorder=4,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, transparent=True)
    plt.close(fig)
    print(f"Saved {out_path} (fonts: title={font_title}, sans={font_sans}, mono={font_mono})")


if __name__ == "__main__":
    repo = Path(__file__).resolve().parent.parent
    render_chart(repo / "assets" / "leaderboard.png")
