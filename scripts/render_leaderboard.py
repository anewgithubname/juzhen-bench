#!/usr/bin/env python3
"""Render the juzhen-bench leaderboard bar chart in Red / Black / Grey Chinese Ink-Splash (泼墨) style.

Palette:
  - Xuan Paper (宣纸): #F7F3EC / #EFE9DE
  - Core Ops (20):     Charred Ink Black (焦墨黑)  #1B1A18
  - Classic Nets (20): Ink Wash Grey (淡墨灰)      #7E7B75
  - Generative (60):   Cinnabar Red (朱砂红)       #B82924
"""

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyBboxPatch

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

# Strictly Red / Black / Grey on Xuan Paper (红 · 黑 · 灰 泼墨)
COLORS = {
    "paper_light": "#F7F3EC",
    "paper": "#F3EEE4",
    "border": "#CFC9BE",
    "divider": "#DCD6CB",
    "grid": "#E2DDD4",
    "black": "#1B1A18",       # 焦墨黑 (Core Ops + Primary text)
    "dark_grey": "#45423E",   # 浓墨灰
    "grey": "#7E7B75",        # 淡墨灰 (Classic Nets)
    "muted": "#726E68",       # 淡墨辅助字
    "dim": "#948F87",         # 极淡墨刻度
    "red": "#B82924",         # 朱砂红 (Generative + Seal)
}

# Backend tags strictly in Red / Black / Grey
BADGE_STYLES = {
    "cuda": ("#242220", "#F5F1E9"),   # 焦墨黑底 / 宣纸白字
    "metal": ("#F2E2E0", "#9E221E"),  # 浅朱砂洗底 / 朱砂红字
    "cpu": ("#E7E2D9", "#55524D"),    # 浅灰底 / 重墨灰字
}

RANK_COLORS = {
    1: "#B82924",  # 朱砂红 (#1)
    2: "#1B1A18",  # 焦墨黑 (#2)
    3: "#68645E",  # 浓墨灰 (#3)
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


def _smooth_noise_2d(h: int, w: int, sigma_px: float, rng: np.random.Generator) -> np.ndarray:
    raw = rng.normal(0.0, 1.0, size=(h, w)).astype(np.float32)
    rad = max(2, int(sigma_px * 2.5))
    x = np.arange(-rad, rad + 1, dtype=np.float32)
    k = np.exp(-0.5 * (x / max(sigma_px, 1e-3)) ** 2)
    k /= k.sum()
    tmp = np.apply_along_axis(lambda m: np.convolve(m, k, mode="same"), 1, raw)
    out = np.apply_along_axis(lambda m: np.convolve(m, k, mode="same"), 0, tmp)
    std = out.std()
    return out / std if std > 1e-6 else out


def _apply_ink_splash(
    rgb: np.ndarray,
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    ink_rgb: np.ndarray,
    max_alpha: float,
    rng: np.random.Generator,
    noise_field: np.ndarray,
    n_droplets: int = 30,
    angle: float = 0.0,
) -> np.ndarray:
    """Organic splashed ink (泼墨) + radial ink splatters (墨点)."""
    h, w, _ = rgb.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xn = xx / max(w - 1, 1)
    yn = yy / max(h - 1, 1)

    dx, dy = xn - cx, yn - cy
    ca, sa = np.cos(angle), np.sin(angle)
    ux = (dx * ca + dy * sa) / max(rx, 1e-4)
    uy = (-dx * sa + dy * ca) / max(ry, 1e-4)
    r = np.sqrt(ux * ux + uy * uy)
    theta = np.arctan2(uy, ux)

    lobes = (
        1.0
        + 0.25 * np.sin(2.0 * theta + rng.uniform(0, 6.28))
        + 0.19 * np.sin(3.0 * theta + rng.uniform(0, 6.28))
        + 0.14 * np.sin(5.0 * theta + rng.uniform(0, 6.28))
        + 0.08 * np.sin(7.0 * theta + rng.uniform(0, 6.28))
        + 0.17 * noise_field
    )
    norm_r = r / np.maximum(lobes, 0.25)

    core = np.clip(1.0 - norm_r, 0.0, 1.0) ** 0.72
    halo = np.exp(-((norm_r - 0.89) / 0.10) ** 2) * 0.26
    mottle = np.clip(0.75 + 0.30 * noise_field, 0.35, 1.15)
    alpha = np.clip((core * 0.85 + halo) * mottle, 0.0, 1.0) * max_alpha

    aspect = float(w) / max(float(h), 1.0)
    for _ in range(n_droplets):
        ang = rng.uniform(0, 2.0 * np.pi)
        dist = rng.uniform(0.68, 1.58)
        dcx = cx + np.cos(ang - angle) * rx * dist
        dcy = cy + np.sin(ang - angle) * ry * dist
        dr_base = rng.uniform(0.0022, 0.0085) * (1.25 / max(dist, 0.75))
        dr_along = dr_base * rng.uniform(1.0, 1.45)
        dr_perp = dr_base * rng.uniform(0.82, 1.05)
        ddx = (xn - dcx) * aspect
        ddy = yn - dcy
        ca2, sa2 = np.cos(ang), np.sin(ang)
        dux = (ddx * ca2 + ddy * sa2) / max(dr_along, 1e-4)
        duy = (-ddx * sa2 + ddy * ca2) / max(dr_perp, 1e-4)
        dr = np.sqrt(dux * dux + duy * duy)
        d_alpha = np.clip((1.0 - dr) * 5.0, 0.0, 1.0) * rng.uniform(0.24, 0.56)
        alpha = np.maximum(alpha, d_alpha)

    return rgb * (1.0 - alpha[:, :, None]) + ink_rgb[None, None, :] * alpha[:, :, None]


def make_pomo_scroll_canvas(w_px: int, h_px: int, seed: int = 53) -> np.ndarray:
    """Synthesize Xuan paper + expressive bottom-right Chinese ink-splash (泼墨山水)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h_px, 0:w_px].astype(np.float32)
    xn = xx / max(w_px - 1, 1)
    yn = yy / max(h_px - 1, 1)

    c_top = np.array([248, 245, 239], dtype=np.float32) / 255.0
    c_bot = np.array([240, 235, 226], dtype=np.float32) / 255.0
    grad = 0.58 * yn + 0.42 * xn
    rgb = c_top[None, None, :] * (1.0 - grad[:, :, None]) + c_bot[None, None, :] * grad[:, :, None]

    # Subtle Xuan paper grain & horizontal mulberry fibers
    grain = rng.normal(0.0, 0.0055, size=(h_px, w_px)).astype(np.float32)
    fibers = rng.normal(0.0, 0.003, size=(h_px, 1)).astype(np.float32)
    rgb = np.clip(rgb + grain[:, :, None] + fibers[:, :, None], 0.0, 1.0)

    n1 = _smooth_noise_2d(h_px, w_px, sigma_px=min(h_px, w_px) * 0.055, rng=rng)
    n2 = _smooth_noise_2d(h_px, w_px, sigma_px=min(h_px, w_px) * 0.038, rng=rng)

    ink_black = _hex_to_rgb01(COLORS["black"])
    ink_grey = _hex_to_rgb01(COLORS["grey"])
    ink_red = _hex_to_rgb01(COLORS["red"])

    # Expressive 泼墨 washes blooming naturally in the lower-right 留白 negative space (behind CPU rows)
    rgb = _apply_ink_splash(rgb, 0.72, 0.79, 0.20, 0.23, ink_grey, 0.17, rng, n1, n_droplets=30, angle=-0.35)
    rgb = _apply_ink_splash(rgb, 0.79, 0.85, 0.15, 0.17, ink_black, 0.20, rng, n2, n_droplets=26, angle=0.25)
    rgb = _apply_ink_splash(rgb, 0.62, 0.84, 0.09, 0.12, ink_red, 0.13, rng, n1, n_droplets=14, angle=-0.5)
    # Faint balancing grey ink wisp in upper-right behind legend
    rgb = _apply_ink_splash(rgb, 0.86, 0.14, 0.11, 0.10, ink_grey, 0.08, rng, n2, n_droplets=10, angle=0.4)

    rgba = np.ones((h_px, w_px, 4), dtype=np.float32)
    rgba[:, :, :3] = np.clip(rgb, 0.0, 1.0)
    return rgba


def make_brush_bar_rgba(
    w_px: int,
    h_px: int,
    frac_c: float,
    frac_n: float,
    seed: int,
) -> np.ndarray:
    """Render a stacked horizontal bar with authentic Chinese ink-brush texture (笔触飞白) & organic brush tip."""
    w_px = max(12, w_px)
    h_px = max(12, h_px)
    rng = np.random.default_rng(seed)

    yy, xx = np.mgrid[0:h_px, 0:w_px].astype(np.float32)
    xn = xx / max(w_px - 1, 1)
    yn = yy / max(h_px - 1, 1)

    c_black = _hex_to_rgb01(COLORS["black"])
    c_grey = _hex_to_rgb01(COLORS["grey"])
    c_red = _hex_to_rgb01(COLORS["red"])

    # Assign 3 segments with tiny organic wet-ink bleed at segment boundaries (2-3 px soft blend)
    x1 = frac_c
    x2 = frac_c + frac_n
    bleed = min(0.012, 2.5 / max(w_px, 1))

    w_mid = np.clip((xn - (x1 - bleed)) / max(2 * bleed, 1e-5), 0.0, 1.0)
    w_end = np.clip((xn - (x2 - bleed)) / max(2 * bleed, 1e-5), 0.0, 1.0)
    rgb = (
        c_black[None, None, :] * (1.0 - w_mid[:, :, None])
        + c_grey[None, None, :] * (w_mid[:, :, None] * (1.0 - w_end[:, :, None]))
        + c_red[None, None, :] * w_end[:, :, None]
    )

    # Longitudinal dry-brush bristle streaks (飞白笔触) along the sweep direction
    bristle = rng.normal(0.0, 1.0, size=(h_px, 1)).astype(np.float32)
    # Smooth slightly vertically so bristles look natural
    bristle = np.convolve(bristle[:, 0], np.array([0.2, 0.6, 0.2]), mode="same")[:, None]
    wave = np.sin(xn * rng.uniform(5.0, 11.0) + rng.uniform(0, 6.28)) * 0.03
    ink_var = 1.0 + 0.065 * bristle + wave
    # Slight ink pooling darker near top/bottom edges of brush stroke
    edge_pool = 1.0 - 0.06 * (1.0 - np.abs(2.0 * yn - 1.0))
    rgb = np.clip(rgb * (ink_var * edge_pool)[:, :, None], 0.0, 1.0)

    # Organic hand-brushed alpha mask: clean left start, subtly feathered top/bottom, dry-brush right tip (收笔飞白)
    alpha = np.ones((h_px, w_px), dtype=np.float32)
    # Softly organic top & bottom brush edge wobble
    x_grid = np.linspace(0, 1, w_px, dtype=np.float32)
    top_wob = 0.055 + 0.025 * np.sin(2.0 * np.pi * 3.0 * x_grid + rng.uniform(0, 6.28))
    bot_wob = 0.945 + 0.025 * np.sin(2.0 * np.pi * 2.5 * x_grid + rng.uniform(0, 6.28))
    alpha *= np.clip((yn - top_wob[None, :]) / 0.07, 0.0, 1.0)
    alpha *= np.clip((bot_wob[None, :] - yn) / 0.07, 0.0, 1.0)

    # Organic brush-flick right tip (feathered by individual bristle lengths on the last ~6% of wide bars)
    if w_px > 60:
        tip_len = min(0.06, 16.0 / w_px)
        bristle_reach = 1.0 - tip_len * (0.2 + 0.8 * np.clip(0.5 + 0.45 * bristle[:, 0], 0.0, 1.0))
        # Slight taper toward top & bottom corners like a round brush tip
        corner_taper = 0.018 * ((2.0 * yn[:, 0] - 1.0) ** 2)
        end_x = bristle_reach - corner_taper
        tip_mask = np.clip((end_x[:, None] - xn) / max(tip_len * 0.45, 1e-4), 0.0, 1.0)
        alpha *= tip_mask

    rgba = np.zeros((h_px, w_px, 4), dtype=np.float32)
    rgba[:, :, :3] = rgb
    rgba[:, :, 3] = np.clip(alpha * 0.96, 0.0, 1.0)
    return rgba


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
    font_title = _pick_font(["IBM Plex Serif", "Inter Display", "Inter"], "DejaVu Serif")
    font_sans = _pick_font(["IBM Plex Sans", "Inter", "Helvetica Neue"], "DejaVu Sans")
    font_mono = _pick_font(["IBM Plex Mono", "JetBrains Mono", "SF Mono"], "DejaVu Sans Mono")

    plt.rcParams["font.family"] = font_sans
    plt.rcParams["axes.unicode_minus"] = False

    n = len(DEVICES)
    fig_w, fig_h = 12.0, 7.15
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=200, facecolor="none")

    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor="none")
    ax.set_xlim(0, fig_w)
    ax.set_ylim(0, fig_h)
    ax.set_aspect("equal")
    ax.axis("off")

    pad = 0.14
    card_w, card_h = fig_w - 2 * pad, fig_h - 2 * pad
    card_clip = FancyBboxPatch(
        (pad, pad), card_w, card_h,
        boxstyle="round,pad=0.0,rounding_size=0.20",
        facecolor="none", edgecolor="none", zorder=1,
    )
    ax.add_patch(card_clip)

    tex = make_pomo_scroll_canvas(int(fig_w * 150), int(fig_h * 150), seed=53)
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

    left_m = 0.54
    right_m = fig_w - 0.54

    # Title + red cinnabar chop seal 「矩」
    y_title = fig_h - 0.60
    ax.text(
        left_m, y_title, "Juzhen-Bench Leaderboard",
        color=COLORS["black"], fontsize=18.5, fontweight="semibold",
        family=font_title, va="center", ha="left", zorder=4,
    )
    draw_cinnabar_seal(ax, cx=left_m + 3.78, cy=y_title + 0.01, size=0.30, char="矩")

    ax.text(
        left_m, y_title - 0.33,
        "Cross-Platform ML Performance  ·  Reference CPU = 100  ·  Higher is Faster",
        color=COLORS["muted"], fontsize=9.6, fontweight="normal",
        family=font_sans, va="center", ha="left", zorder=4,
    )

    # Legend (Black / Grey / Red)
    legend_items = [
        ("Core Ops (20)", COLORS["black"], 7.06),
        ("Classic Nets (20)", COLORS["grey"], 8.58),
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
        extra = gpu_cpu_gap if i >= 5 else 0.0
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

    y_sep = 0.5 * (ys[4] + ys[5])
    ax.plot([left_m, right_m], [y_sep, y_sep], color=COLORS["divider"], linewidth=0.95, linestyle=":", zorder=2)
    ax.text(right_m, y_sep + 0.055, "↑ GPU", color=COLORS["dim"], fontsize=7.6,
            fontweight="semibold", family=font_sans, va="bottom", ha="right", zorder=4)
    ax.text(right_m, y_sep - 0.055, "↓ CPU", color=COLORS["dim"], fontsize=7.6,
            fontweight="semibold", family=font_sans, va="top", ha="right", zorder=4)

    bar_h = 0.255
    splatter_rng = np.random.default_rng(101)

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

        # Brushed ink-splash stacked bar (Black / Grey / Red)
        total_w = max(0.032, (total / max_val) * bar_span)
        seg_sum = c_sc + n_sc + g_sc
        frac_c = c_sc / seg_sum
        frac_n = n_sc / seg_sum

        bar_w_px = max(14, int(round(total_w * 140)))
        bar_h_px = int(round(bar_h * 140))
        bar_img = make_brush_bar_rgba(bar_w_px, bar_h_px, frac_c, frac_n, seed=300 + idx)

        ax.imshow(
            bar_img,
            extent=[x_bar_left, x_bar_left + total_w, y - bar_h / 2, y + bar_h / 2],
            origin="upper", interpolation="bilinear", zorder=3,
        )

        # Delicate ink-flick droplets (飞墨点) trailing right past the brush tip of GPU bars
        if idx < 5:
            tip_x = x_bar_left + total_w
            n_dots = 6 if idx == 0 else 4
            for d_i in range(n_dots):
                dx = splatter_rng.uniform(0.015, 0.16 if idx > 0 else 0.13)
                # Ensure droplets never touch the score column
                if tip_x + dx > x_bar_right + 0.08:
                    continue
                dy = splatter_rng.uniform(-bar_h * 0.45, bar_h * 0.45)
                dw = splatter_rng.uniform(0.022, 0.055) * (1.0 - d_i * 0.10)
                dh = dw * splatter_rng.uniform(0.45, 0.85)
                dot_col = COLORS["red"] if d_i % 3 != 2 else COLORS["black"]
                ax.add_patch(Ellipse(
                    (tip_x + dx, y + dy), width=dw, height=dh,
                    angle=splatter_rng.uniform(-22, 22),
                    facecolor=dot_col, edgecolor="none",
                    alpha=splatter_rng.uniform(0.45, 0.82), zorder=3.2,
                ))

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
