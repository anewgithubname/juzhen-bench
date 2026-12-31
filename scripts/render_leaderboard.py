#!/usr/bin/env python3
"""Render the juzhen-bench leaderboard bar chart in Chinese Ink-Wash Painting (中国水墨画) style.

Palette: Xuan Paper (宣纸) + Five Shades of Ink (墨分五色) + Qianjiang Landscape Mineral Pigments
(黛青 Azurite Indigo · 赭石 Mineral Ochre · 朱砂 Cinnabar Vermilion).
"""

from pathlib import Path
import numpy as np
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

# Chinese Ink-Wash Painting & Mineral Pigments (水墨丹青)
COLORS = {
    "paper_light": "#F7F3EA",  # 宣纸高光
    "paper": "#F3EDE1",        # 温润宣纸
    "border": "#CFC4B0",       # 绢边淡墨
    "divider": "#DDD4C4",      # 浅墨分隔线
    "grid": "#E2DACB",         # 清墨刻度线
    "ink_dark": "#1D1C1A",     # 焦墨 (Primary text)
    "ink_mid": "#4A4640",      # 重墨 (Secondary)
    "ink_muted": "#756E64",    # 淡墨 (Subtitles / multipliers)
    "ink_dim": "#91897E",      # 极淡墨 (Ticks / footnotes)
    "core_ops": "#2E5B62",     # 黛青 (Mineral indigo-teal)
    "classic_nets": "#B68756", # 赭石 (Mineral ochre)
    "generative": "#B83B2A",   # 朱砂 (Cinnabar vermilion)
    "seal": "#B83B2A",         # 朱砂印泥
}

# Subtle mineral-wash ink pills on Xuan paper
BADGE_STYLES = {
    "cuda": ("#E3ECE5", "#2B5941"),   # 浅竹青底 / 松绿字
    "metal": ("#E0EAEC", "#265058"),  # 浅石青底 / 黛青字
    "cpu": ("#EAE3D6", "#5E574E"),    # 浅绢底 / 重墨字
}

RANK_COLORS = {
    1: "#B83B2A",  # 朱砂 (Cinnabar #1)
    2: "#2E5B62",  # 黛青 (Azurite #2)
    3: "#9D6C3B",  # 赭石 (Ochre #3)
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


def make_scroll_canvas(w_px: int, h_px: int, seed: int = 23) -> np.ndarray:
    """Synthesize Xuan paper scroll texture + faint Song-style misty mountains in the bottom-right negative space."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h_px, 0:w_px].astype(np.float32)
    xn = xx / max(w_px - 1, 1)
    yn = yy / max(h_px - 1, 1)

    c_top = np.array([248, 244, 236], dtype=np.float32) / 255.0
    c_bot = np.array([239, 232, 218], dtype=np.float32) / 255.0
    grad = 0.60 * yn + 0.40 * xn
    rgb = c_top[None, None, :] * (1.0 - grad[:, :, None]) + c_bot[None, None, :] * grad[:, :, None]

    # Gentle handmade paper fiber texture
    grain = rng.normal(0.0, 0.006, size=(h_px, w_px)).astype(np.float32)
    fibers = rng.normal(0.0, 0.0035, size=(h_px, 1)).astype(np.float32)
    rgb = np.clip(rgb + grain[:, :, None] + fibers[:, :, None], 0.0, 1.0)

    # Distant misty ink-wash mountains rising softly in the natural 留白 space (lower-right behind CPU rows)
    x_row = np.linspace(0.0, 1.0, w_px, dtype=np.float32)
    # Envelope keeps left hardware labels completely clean and rises gracefully across x in [0.38, 0.96]
    env = np.clip((x_row - 0.36) / 0.56, 0.0, 1.0) ** 1.35 * (1.0 - 0.35 * np.clip((x_row - 0.88) / 0.12, 0.0, 1.0))

    layers = [
        (0.83, 0.25, [(1.6, 0.4, 0.56), (3.8, 1.7, 0.28), (7.5, 0.3, 0.10)],
         np.array([62, 68, 66]) / 255.0, 0.070, 5.8),
        (0.90, 0.20, [(2.1, 2.5, 0.58), (4.6, 0.8, 0.26), (9.2, 1.5, 0.09)],
         np.array([45, 47, 45]) / 255.0, 0.095, 6.8),
        (0.96, 0.13, [(2.8, 1.1, 0.55), (6.1, 2.9, 0.28), (11.5, 0.4, 0.09)],
         np.array([32, 31, 29]) / 255.0, 0.115, 8.0),
    ]

    for base_y, amp, harmonics, ink_col, max_a, decay in layers:
        ridge = np.zeros_like(x_row)
        for freq, phase, wt in harmonics:
            ridge += wt * np.sin(2.0 * np.pi * freq * x_row + phase)
        ridge = (ridge - ridge.min()) / max(ridge.max() - ridge.min(), 1e-6)
        crest_y = base_y - amp * ridge * env

        depth = yn - crest_y[None, :]
        edge = np.clip(depth * 110.0, 0.0, 1.0)
        mist = np.exp(-np.maximum(depth, 0.0) * decay)
        alpha = (edge * mist * max_a * env[None, :]).astype(np.float32)
        rgb = rgb * (1.0 - alpha[:, :, None]) + ink_col[None, None, :] * alpha[:, :, None]

    rgba = np.ones((h_px, w_px, 4), dtype=np.float32)
    rgba[:, :, :3] = np.clip(rgb, 0.0, 1.0)
    return rgba


def draw_cinnabar_seal(ax, cx: float, cy: float, size: float, char: str = "矩") -> None:
    """Draw a small red cinnabar chop seal (朱砂印章) in 1:1 inch coordinates."""
    outer = FancyBboxPatch(
        (cx - size / 2, cy - size / 2), size, size,
        boxstyle=f"round,pad=0.0,rounding_size={size * 0.10}",
        facecolor=COLORS["seal"], edgecolor="none", zorder=5,
    )
    ax.add_patch(outer)
    inset = size * 0.09
    inner = FancyBboxPatch(
        (cx - size / 2 + inset, cy - size / 2 + inset),
        size - 2 * inset, size - 2 * inset,
        boxstyle=f"round,pad=0.0,rounding_size={size * 0.04}",
        facecolor="none", edgecolor=COLORS["paper_light"],
        linewidth=0.75, alpha=0.85, zorder=6,
    )
    ax.add_patch(inner)
    cjk_prop = _cjk_serif_prop()
    ax.text(
        cx, cy - size * 0.025, char,
        color=COLORS["paper_light"],
        fontsize=size * 44.0,
        fontproperties=cjk_prop,
        va="center", ha="center", zorder=7,
    )


def render_chart(out_path: Path) -> None:
    font_title = _pick_font(["IBM Plex Serif", "Inter Display", "Inter"], "DejaVu Serif")
    font_sans = _pick_font(["IBM Plex Sans", "Inter", "Helvetica Neue"], "DejaVu Sans")
    font_mono = _pick_font(["IBM Plex Mono", "JetBrains Mono", "SF Mono"], "DejaVu Sans Mono")

    plt.rcParams["font.family"] = font_sans
    plt.rcParams["axes.unicode_minus"] = False

    n = len(DEVICES)
    fig_w, fig_h = 12.0, 7.15
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=200, facecolor="none")

    # 1:1 inch coordinates for distortion-free rounded corners & seals
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor="none")
    ax.set_xlim(0, fig_w)
    ax.set_ylim(0, fig_h)
    ax.set_aspect("equal")
    ax.axis("off")

    # Outer rounded Xuan paper scroll card (transparent corners -> clean on GitHub Light & Dark)
    pad = 0.14
    card_w, card_h = fig_w - 2 * pad, fig_h - 2 * pad
    card_clip = FancyBboxPatch(
        (pad, pad), card_w, card_h,
        boxstyle="round,pad=0.0,rounding_size=0.20",
        facecolor="none", edgecolor="none", zorder=1,
    )
    ax.add_patch(card_clip)

    tex = make_scroll_canvas(int(fig_w * 150), int(fig_h * 150), seed=23)
    im = ax.imshow(tex, extent=[pad, pad + card_w, pad, pad + card_h], origin="upper", zorder=1.1)
    im.set_clip_path(card_clip)

    # Double scroll hairline border
    ax.add_patch(FancyBboxPatch(
        (pad, pad), card_w, card_h,
        boxstyle="round,pad=0.0,rounding_size=0.20",
        facecolor="none", edgecolor=COLORS["border"], linewidth=1.35, zorder=2,
    ))
    in_p = pad + 0.075
    ax.add_patch(FancyBboxPatch(
        (in_p, in_p), fig_w - 2 * in_p, fig_h - 2 * in_p,
        boxstyle="round,pad=0.0,rounding_size=0.14",
        facecolor="none", edgecolor=COLORS["border"], linewidth=0.65, alpha=0.65, zorder=2,
    ))

    # Helpers to map fractional layout nicely into inch coords
    left_m = 0.54
    right_m = fig_w - 0.54

    # Title + red cinnabar chop seal 「矩」
    y_title = fig_h - 0.60
    ax.text(
        left_m, y_title, "Juzhen-Bench Leaderboard",
        color=COLORS["ink_dark"], fontsize=18.5, fontweight="semibold",
        family=font_title, va="center", ha="left", zorder=4,
    )
    draw_cinnabar_seal(ax, cx=left_m + 3.78, cy=y_title + 0.01, size=0.30, char="矩")

    ax.text(
        left_m, y_title - 0.33,
        "Cross-Platform ML Performance  ·  Reference CPU = 100  ·  Higher is Faster",
        color=COLORS["ink_muted"], fontsize=9.6, fontweight="normal",
        family=font_sans, va="center", ha="left", zorder=4,
    )

    # Stacked category legend (top-right, flush with right margin)
    legend_items = [
        ("Core Ops (20)", COLORS["core_ops"], 7.06),
        ("Classic Nets (20)", COLORS["classic_nets"], 8.58),
        ("Generative (60)", COLORS["generative"], 10.26),
    ]
    for label, col, lx in legend_items:
        ax.add_patch(FancyBboxPatch(
            (lx, y_title - 0.06), 0.15, 0.12,
            boxstyle="round,pad=0.0,rounding_size=0.035",
            facecolor=col, edgecolor="none", zorder=4,
        ))
        ax.text(
            lx + 0.22, y_title, label,
            color=COLORS["ink_dark"], fontsize=9.2, fontweight="medium",
            family=font_sans, va="center", ha="left", zorder=4,
        )

    # Header divider
    y_hdr_line = fig_h - 1.14
    ax.plot([left_m, right_m], [y_hdr_line, y_hdr_line], color=COLORS["divider"], linewidth=1.0, zorder=2)

    # Bar plot geometry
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
        extra = gpu_cpu_gap if i >= 5 else 0.0
        ys.append(y_top - i * row_step - extra)

    y_bottom_grid = ys[-1] - 0.25
    y_top_grid = ys[0] + 0.23

    # Column header labels
    y_col_hdr = y_hdr_line - 0.19
    ax.text(x_label, y_col_hdr, "HARDWARE", color=COLORS["ink_dim"], fontsize=8.0,
            fontweight="semibold", family=font_sans, va="center", ha="left", zorder=4)
    ax.text(x_score, y_col_hdr, "SCORE", color=COLORS["ink_dim"], fontsize=8.0,
            fontweight="semibold", family=font_sans, va="center", ha="right", zorder=4)
    ax.text(x_mult, y_col_hdr, "VS CPU", color=COLORS["ink_dim"], fontsize=8.0,
            fontweight="semibold", family=font_sans, va="center", ha="right", zorder=4)

    # Vertical ink-wash gridlines & axis ticks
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
            color=COLORS["ink_dim"], fontsize=8.4, fontweight="normal",
            va="top", ha="center", family=font_mono, zorder=4,
        )

    # GPU / CPU tier divider
    y_sep = 0.5 * (ys[4] + ys[5])
    ax.plot([left_m, right_m], [y_sep, y_sep], color=COLORS["divider"], linewidth=0.95, linestyle=":", zorder=2)
    ax.text(right_m, y_sep + 0.055, "↑ GPU", color=COLORS["ink_dim"], fontsize=7.6,
            fontweight="semibold", family=font_sans, va="bottom", ha="right", zorder=4)
    ax.text(right_m, y_sep - 0.055, "↓ CPU", color=COLORS["ink_dim"], fontsize=7.6,
            fontweight="semibold", family=font_sans, va="top", ha="right", zorder=4)

    bar_h = 0.245

    for idx, (name, backend, kind, c_sc, n_sc, g_sc, total, starred) in enumerate(DEVICES):
        rank = idx + 1
        y = ys[idx]

        # Rank number
        r_col = RANK_COLORS.get(rank, COLORS["ink_dim"])
        ax.text(
            x_rank, y, f"#{rank}",
            color=r_col, fontsize=10.2 if rank <= 3 else 9.4,
            fontweight="semibold" if rank <= 3 else "medium",
            va="center", ha="center", family=font_mono, zorder=4,
        )

        # Chip name + ink-wash backend pill
        ax.text(
            x_label, y + 0.082, name,
            color=COLORS["ink_dark"], fontsize=10.1, fontweight="semibold",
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

        # Linear stacked bar (黛青 + 赭石 + 朱砂)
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
            (w_c, COLORS["core_ops"]),
            (w_n, COLORS["classic_nets"]),
            (w_g, COLORS["generative"]),
        ):
            rect = Rectangle(
                (x_cur, y - bar_h / 2), seg_w, bar_h,
                facecolor=seg_col, edgecolor="none", alpha=0.94, zorder=3,
            )
            rect.set_clip_path(clip_pill)
            ax.add_patch(rect)
            x_cur += seg_w

        # Right-column score & vs CPU multiplier
        score_str = f"~{total:,.0f}*" if starred else f"{total:,.1f}"
        mult_str = f"{total / 100.0:.1f}×"

        ax.text(
            x_score, y, score_str,
            color=COLORS["ink_dark"], fontsize=10.2, fontweight="semibold",
            va="center", ha="right", family=font_mono, zorder=4,
        )
        ax.text(
            x_mult, y, mult_str,
            color=COLORS["ink_muted"], fontsize=8.8, fontweight="normal",
            va="center", ha="right", family=font_mono, zorder=4,
        )

    # Footer footnote
    ax.text(
        left_m, 0.38,
        "* Apple M5 Pro CPU normalized over 90/100 active weight (macOS wheel binds Conv2d to Metal GPU).  "
        "Powered by Juzhen (FP32).",
        color=COLORS["ink_dim"], fontsize=8.1, fontweight="normal",
        family=font_sans, va="center", ha="left", zorder=4,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, transparent=True)
    plt.close(fig)
    print(f"Saved {out_path} (fonts: title={font_title}, sans={font_sans}, mono={font_mono})")


if __name__ == "__main__":
    repo = Path(__file__).resolve().parent.parent
    render_chart(repo / "assets" / "leaderboard.png")
