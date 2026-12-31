#!/usr/bin/env python3
"""Render the juzhen-bench leaderboard bar chart with authentic Chinese calligraphy brushstrokes.

Design:
  - Clean warm Xuan paper (宣纸) scroll — no splatter/splash blobs
  - Three colored calligraphic brushstrokes per row (Black / Grey / Red) with 3-slice 飞白 dry-brush tips
  - Master brush calligraphy 「矩」 in the lower-right open space (留白)
"""

from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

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

# Red / Black / Grey on Clean Xuan Paper (红 · 黑 · 灰 书法墨迹)
COLORS = {
    "paper_light": "#F8F4ED",
    "paper": "#F3EEE4",
    "border": "#D1CBBF",
    "divider": "#DFD9CE",
    "grid": "#E5E0D6",
    "black": "#1A1917",       # 焦墨黑 (Core Ops)
    "dark_grey": "#45423E",   # 浓墨灰
    "grey": "#7B7872",        # 淡墨灰 (Classic Nets)
    "muted": "#726E68",       # 淡墨辅助字
    "dim": "#969188",         # 极淡墨刻度
    "red": "#B82924",         # 朱砂红 (Generative & Seal)
}

BADGE_STYLES = {
    "cuda": ("#242220", "#F6F2EA"),   # 焦墨黑底 / 宣纸白字
    "metal": ("#F2E2E0", "#9E221E"),  # 浅朱砂底 / 朱砂红字
    "cpu": ("#E8E3DA", "#55524D"),    # 浅墨灰底 / 重墨灰字
}

RANK_COLORS = {
    1: "#B82924",  # 朱砂红 (#1)
    2: "#1A1917",  # 焦墨黑 (#2)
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


def make_clean_xuan_paper(w_px: int, h_px: int, seed: int = 11) -> np.ndarray:
    """Synthesize clean, serene handmade Xuan paper (宣纸) without any splatter or blobs."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h_px, 0:w_px].astype(np.float32)
    xn = xx / max(w_px - 1, 1)
    yn = yy / max(h_px - 1, 1)

    c_top = np.array([249, 246, 240], dtype=np.float32) / 255.0
    c_bot = np.array([241, 236, 227], dtype=np.float32) / 255.0
    grad = 0.58 * yn + 0.42 * xn
    rgb = c_top[None, None, :] * (1.0 - grad[:, :, None]) + c_bot[None, None, :] * grad[:, :, None]

    # Ultra-subtle handmade paper texture
    grain = rng.normal(0.0, 0.0045, size=(h_px, w_px)).astype(np.float32)
    fibers = rng.normal(0.0, 0.0028, size=(h_px, 1)).astype(np.float32)
    rgb = np.clip(rgb + grain[:, :, None] + fibers[:, :, None], 0.0, 1.0)

    rgba = np.ones((h_px, w_px, 4), dtype=np.float32)
    rgba[:, :, :3] = rgb
    return rgba


def _resize_alpha(alpha_2d: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    im = Image.fromarray((np.clip(alpha_2d, 0.0, 1.0) * 255.0).round().astype(np.uint8), mode="L")
    im = im.resize((max(1, target_w), max(1, target_h)), Image.Resampling.LANCZOS)
    return np.asarray(im, dtype=np.float32) / 255.0


def build_three_slice_stroke(
    stroke_alpha: np.ndarray,
    target_w_px: int,
    target_h_px: int,
    color_hex: str,
    keep_entry: bool = True,
    keep_tail: bool = True,
) -> np.ndarray:
    """3-slice scale a real calligraphic brushstroke so 起笔 and 飞白 bristles stay razor-sharp."""
    sh, sw = stroke_alpha.shape
    # Inner segments skip the protruding left 起笔 ear so 3 colored strokes align along a smooth horizontal baseline
    x_start = 0 if keep_entry else int(round(sw * 0.14))
    src = stroke_alpha[:, x_start:]
    sh, sw = src.shape
    scale = target_h_px / float(sh)

    s_l = int(round(sw * (0.14 if keep_entry else 0.08)))
    s_r = int(round(sw * 0.66))

    cap_l = src[:, :max(2, s_l)]
    belly = src[:, max(2, s_l):s_r]
    cap_r = src[:, s_r:] if keep_tail else src[:, s_r:int(round(sw * 0.80))]

    nat_l = max(2, int(round(cap_l.shape[1] * scale)))
    nat_r = max(2, int(round(cap_r.shape[1] * scale)))

    if target_w_px <= nat_l + nat_r + 2:
        if target_w_px <= 14:
            alpha = _resize_alpha(src[:, int(sw * 0.05):int(sw * 0.78)], target_w_px, target_h_px)
        else:
            frac_l = nat_l / float(nat_l + nat_r)
            wl = max(2, int(round(target_w_px * frac_l * 0.70)))
            wr = max(2, int(round(target_w_px * (1.0 - frac_l) * 0.82)))
            wb = max(1, target_w_px - wl - wr)
            a_l = _resize_alpha(cap_l, wl, target_h_px)
            a_b = _resize_alpha(belly, wb, target_h_px)
            a_r = _resize_alpha(cap_r, wr, target_h_px)
            alpha = np.concatenate([a_l, a_b, a_r], axis=1)
    else:
        wb = target_w_px - nat_l - nat_r
        a_l = _resize_alpha(cap_l, nat_l, target_h_px)
        a_b = _resize_alpha(belly, wb, target_h_px)
        a_r = _resize_alpha(cap_r, nat_r, target_h_px)
        alpha = np.concatenate([a_l, a_b, a_r], axis=1)

    rgb = _hex_to_rgb01(color_hex)
    rgba = np.zeros((alpha.shape[0], alpha.shape[1], 4), dtype=np.float32)
    rgba[:, :, :3] = rgb[None, None, :]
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
    repo = out_path.parent.parent
    brush_dir = repo / "assets" / "brushes"
    strokes = [
        np.asarray(Image.open(brush_dir / f"stroke_{i}.png").convert("RGBA"), dtype=np.float32)[:, :, 3] / 255.0
        for i in range(3)
    ]
    ju_alpha = np.asarray(Image.open(brush_dir / "calligraphy_ju.png").convert("RGBA"), dtype=np.float32)[:, :, 3] / 255.0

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

    # Clean handmade Xuan paper (NO splatter blobs or droplets)
    tex = make_clean_xuan_paper(int(fig_w * 150), int(fig_h * 150), seed=11)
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

    # Title (clean, no duplicate red chop here since the bold calligraphy 「矩」 anchors bottom-right)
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

    # Legend with mini real calligraphic ink-stroke swatches!
    legend_items = [
        ("Core Ops (20)", COLORS["black"], 6.86, 0),
        ("Classic Nets (20)", COLORS["grey"], 8.46, 1),
        ("Generative (60)", COLORS["red"], 10.22, 2),
    ]
    for label, col, lx, s_idx in legend_items:
        swatch = build_three_slice_stroke(strokes[s_idx], 70, 22, col, keep_tail=True)
        ax.imshow(
            swatch,
            extent=[lx, lx + 0.30, y_title - 0.065, y_title + 0.065],
            origin="upper", interpolation="bilinear", zorder=4,
        )
        ax.text(
            lx + 0.35, y_title, label,
            color=COLORS["black"], fontsize=9.2, fontweight="medium",
            family=font_sans, va="center", ha="left", zorder=4,
        )

    y_hdr_line = fig_h - 1.14
    ax.plot([left_m, right_m], [y_hdr_line, y_hdr_line], color=COLORS["divider"], linewidth=1.0, zorder=2)

    x_rank = 0.65
    x_label = 1.00
    x_bar_left = 4.22
    x_bar_right = 9.95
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

    # Render each row as 3 consecutive differently-colored calligraphic brushstrokes (Black -> Grey -> Red)
    bar_h = 0.34  # slightly taller box since brushstroke alpha has subtle top/bottom taper
    px_per_in = 220
    bar_h_px = int(round(bar_h * px_per_in))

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

        total_w = max(0.045, (total / max_val) * bar_span)
        seg_sum = c_sc + n_sc + g_sc
        w_c = (c_sc / seg_sum) * total_w
        w_n = (n_sc / seg_sum) * total_w
        w_g = (g_sc / seg_sum) * total_w

        # Draw 3 distinct colored calligraphic strokes (Core Ops Black -> Classic Nets Grey -> Generative Red)
        # Segment 1 carries the bold left 起笔; segments 2 & 3 continue smoothly along the same horizontal stroke line
        # with crisp dry-brush overlap, and Segment 3 sweeps out into dramatic 飞白 bristle hairlines.
        segments = [
            (x_bar_left, w_c, COLORS["black"], strokes[idx % 3], True, False),
            (x_bar_left + w_c, w_n, COLORS["grey"], strokes[(idx + 1) % 3], False, False),
            (x_bar_left + w_c + w_n, w_g, COLORS["red"], strokes[(idx + 2) % 3], False, True),
        ]

        for s_idx, (sx, sw_in, col, tmpl, is_first, is_last) in enumerate(segments):
            if is_last and idx < 5:
                tail_ext = min(0.24, max(0.08, x_bar_right + 0.18 - (sx + sw_in)))
                draw_w = sw_in + max(0.0, tail_ext)
            elif not is_last and sw_in > 0.07:
                draw_w = sw_in + 0.05
            else:
                draw_w = max(0.015, sw_in)

            w_px = max(8, int(round(draw_w * px_per_in)))
            stroke_img = build_three_slice_stroke(
                tmpl, w_px, bar_h_px, col,
                keep_entry=is_first, keep_tail=is_last,
            )
            ax.imshow(
                stroke_img,
                extent=[sx, sx + draw_w, y - bar_h / 2, y + bar_h / 2],
                origin="upper", interpolation="bilinear",
                zorder=3.0 + s_idx * 0.05,
            )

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

    # Authentic master brush-written 「矩」 in the serene lower-right 留白 negative space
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
    # Traditional small red artist seal tucked beside the lower-right foot of 「矩」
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
