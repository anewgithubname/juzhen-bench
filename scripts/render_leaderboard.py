#!/usr/bin/env python3
"""Render the juzhen-bench leaderboard bar chart with authentic Chinese calligraphy brushstrokes.

Design:
  - Clean warm Xuan paper (宣纸) scroll — no splatter/splash blobs
  - Each row is composed of three colored calligraphic brushstrokes (Black / Grey / Red)
    with feathered 飞白 dry-brush ink texture on BOTH ends so joints interweave smoothly
  - Master brush calligraphy 「矩」 + red chop seal in the lower-right open space (留白)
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


def _normalize_stroke_template(alpha: np.ndarray) -> np.ndarray:
    """Level and vertically center a stroke template (trimming protruding left ear) so any two segments align smoothly."""
    sh, sw = alpha.shape
    # Use clean horizontal body + full 飞白 dry-brush tail (columns 16%..100%)
    body_tail = alpha[:, int(round(sw * 0.16)):]
    # Compute vertical bounds of the solid ink core (first half of body_tail)
    core = body_tail[:, :body_tail.shape[1] // 2]
    row_mass = core.mean(axis=1)
    active = np.where(row_mass > 0.04)[0]
    y0, y1 = max(0, active.min() - 4), min(sh, active.max() + 5)
    cropped = body_tail[y0:y1, :]
    # Level slight vertical tilt by measuring left-core vs right-core ink centroid and shifting columns gently
    ch, cw = cropped.shape
    yy = np.arange(ch, dtype=np.float32)
    left_c = cropped[:, :max(1, cw // 5)].mean(axis=1)
    right_c = cropped[:, int(cw * 0.45):int(cw * 0.65)].mean(axis=1)
    yc_l = float((yy * left_c).sum() / max(left_c.sum(), 1e-6))
    yc_r = float((yy * right_c).sum() / max(right_c.sum(), 1e-6))
    target_yc = (ch - 1) * 0.5
    out = np.zeros_like(cropped)
    for x in range(cw):
        t = min(1.0, x / max(cw * 0.55, 1.0))
        yc = yc_l * (1.0 - t) + yc_r * t
        shift = int(round(target_yc - yc))
        if shift == 0:
            out[:, x] = cropped[:, x]
        elif shift > 0:
            out[shift:, x] = cropped[:ch - shift, x]
        else:
            out[:ch + shift, x] = cropped[-shift:, x]
    return out


def _concat_crossfade(a: np.ndarray, b: np.ndarray, fade_px: int) -> np.ndarray:
    """Concatenate two 2D alpha masks horizontally with a smooth linear crossfade overlap."""
    ov = min(fade_px, a.shape[1] // 2, b.shape[1] // 2)
    if ov <= 1:
        return np.concatenate([a, b], axis=1)
    t = np.linspace(0.0, 1.0, ov, dtype=np.float32)[None, :]
    mid = a[:, -ov:] * (1.0 - t) + b[:, :ov] * t
    return np.concatenate([a[:, :-ov], mid, b[:, ov:]], axis=1)


def build_double_ended_stroke(
    norm_stroke: np.ndarray,
    target_w_px: int,
    target_h_px: int,
    left_tail_ratio: float = 0.55,
    right_tail_ratio: float = 1.0,
) -> np.ndarray:
    """Build a single-channel [0, 1] alpha mask with seamless dry-brush 飞白 ink texture on BOTH ends.

    Uses a pure horizontal mirror of the right tail paired with the matching-thickness uniform belly
    and crossfaded seams so there is zero internal thickness step.
    """
    sh, sw = norm_stroke.shape
    scale = target_h_px / float(sh)

    # Uniform-thickness middle belly [25% .. 60%] meets the right tail [60% .. 100%] seamlessly
    b_start = int(round(sw * 0.25))
    split = int(round(sw * 0.60))
    belly_half = norm_stroke[:, b_start:split]
    # Make belly symmetric (mirrored left-to-right then right-to-left) so BOTH ends match tail_r_src[:, 0] identically!
    belly_sym = _concat_crossfade(belly_half[:, ::-1], belly_half, fade_px=max(8, belly_half.shape[1] // 4))
    tail_r_src = norm_stroke[:, split:]
    tail_l_src = tail_r_src[:, ::-1]

    nat_r = max(2, int(round(tail_r_src.shape[1] * scale * right_tail_ratio)))
    nat_l = max(2, int(round(tail_l_src.shape[1] * scale * left_tail_ratio)))

    if target_w_px <= nat_l + nat_r + 4:
        if target_w_px <= 10:
            alpha = _resize_alpha(belly_sym, target_w_px, target_h_px)
            if target_w_px >= 4:
                alpha[:, 0] *= 0.65
                alpha[:, -1] *= 0.65
            return alpha
        total_t = nat_l + nat_r
        wl = max(2, int(round(target_w_px * (nat_l / total_t) * 0.80)))
        wr = max(2, int(round(target_w_px * (nat_r / total_t) * 0.80)))
        wb = max(2, target_w_px - wl - wr)
    else:
        wl, wr = nat_l, nat_r
        wb = target_w_px - wl - wr

    ov = min(6, max(2, wb // 3))
    a_l = _resize_alpha(tail_l_src, wl + ov // 2, target_h_px)
    a_b = _resize_alpha(belly_sym, wb + ov, target_h_px)
    a_r = _resize_alpha(tail_r_src, wr + ov // 2, target_h_px)

    joined = _concat_crossfade(_concat_crossfade(a_l, a_b, fade_px=ov), a_r, fade_px=ov)
    if joined.shape[1] != target_w_px:
        joined = _resize_alpha(joined, target_w_px, target_h_px)
    return np.clip(joined, 0.0, 1.0)


def render_three_segment_bar(
    norm_strokes: list[np.ndarray],
    row_idx: int,
    w_c_px: int,
    w_n_px: int,
    w_g_px: int,
    h_px: int,
    lead_l_px: int,
    tail_r_px: int,
) -> np.ndarray:
    """Composite 3 double-ended calligraphic ink strokes (Black / Grey / Red) smoothly onto one RGBA buffer.

    Every segment has authentic dry-brush 飞白 ink trails on BOTH ends; adjacent segments interlock
    with a gentle wet-ink bristle overlap so transitions are silky and completely free of hard seams.
    """
    total_w = lead_l_px + w_c_px + w_n_px + w_g_px + tail_r_px
    total_w = max(12, total_w)

    # Choose stroke template per row so all 3 segments share identical stroke thickness & baseline
    s_base = norm_strokes[row_idx % len(norm_strokes)]
    s_alt = norm_strokes[(row_idx + 1) % len(norm_strokes)]

    # Overlap width between adjacent colored strokes so their feathered 飞白 ends weave together naturally
    ov_cn = min(max(4, int(round(h_px * 0.28))), max(2, min(w_c_px, w_n_px) // 2))
    ov_ng = min(max(4, int(round(h_px * 0.28))), max(2, min(w_n_px, w_g_px) // 2))

    # Segment 1 (Black): starts at 0 (includes left dry-brush ink entry), extends slightly into Grey
    x1_0 = 0
    w1 = max(4, lead_l_px + w_c_px + ov_cn // 2)
    a1 = build_double_ended_stroke(
        s_base, w1, h_px,
        left_tail_ratio=0.58 if lead_l_px > 6 else 0.28,
        right_tail_ratio=0.40 if w_c_px > 18 else 0.22,
    )

    # Segment 2 (Grey): feathered left meets Black, feathered right meets Red
    x2_0 = max(0, lead_l_px + w_c_px - ov_cn // 2)
    w2 = max(4, w_n_px + ov_cn // 2 + ov_ng // 2)
    a2 = build_double_ended_stroke(
        s_alt, w2, h_px,
        left_tail_ratio=0.38 if w_n_px > 18 else 0.20,
        right_tail_ratio=0.40 if w_n_px > 18 else 0.20,
    )

    # Segment 3 (Red): feathered left meets Grey, dramatic full 飞白 bristle tail on the right
    x3_0 = max(0, lead_l_px + w_c_px + w_n_px - ov_ng // 2)
    w3 = max(4, total_w - x3_0)
    a3 = build_double_ended_stroke(
        s_base, w3, h_px,
        left_tail_ratio=0.38 if w_g_px > 18 else 0.20,
        right_tail_ratio=0.95 if tail_r_px > 10 else 0.45,
    )

    # Place each segment's alpha mask on the full-row canvas
    m1 = np.zeros((h_px, total_w), dtype=np.float32)
    m2 = np.zeros((h_px, total_w), dtype=np.float32)
    m3 = np.zeros((h_px, total_w), dtype=np.float32)

    m1[:, x1_0:min(total_w, x1_0 + w1)] = a1[:, :min(w1, total_w - x1_0)]
    m2[:, x2_0:min(total_w, x2_0 + w2)] = a2[:, :min(w2, total_w - x2_0)]
    m3[:, x3_0:min(total_w, x3_0 + w3)] = a3[:, :min(w3, total_w - x3_0)]

    # Smooth wet-ink Porter-Duff-style weighted blending where bristles overlap (no abrupt edge!)
    c1 = _hex_to_rgb01(COLORS["black"])
    c2 = _hex_to_rgb01(COLORS["grey"])
    c3 = _hex_to_rgb01(COLORS["red"])

    # Combine alpha smoothly (screen-like ink union so overlapping bristles feel like wet pigment mixing)
    a_tot = 1.0 - (1.0 - m1) * (1.0 - m2) * (1.0 - m3)
    w_sum = np.maximum(m1 + m2 + m3, 1e-6)
    rgb = (
        c1[None, None, :] * m1[:, :, None]
        + c2[None, None, :] * m2[:, :, None]
        + c3[None, None, :] * m3[:, :, None]
    ) / w_sum[:, :, None]

    rgba = np.zeros((h_px, total_w, 4), dtype=np.float32)
    rgba[:, :, :3] = np.clip(rgb, 0.0, 1.0)
    rgba[:, :, 3] = np.clip(a_tot * 0.96, 0.0, 1.0)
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
    norm_strokes = [
        _normalize_stroke_template(
            np.asarray(Image.open(brush_dir / f"stroke_{i}.png").convert("RGBA"), dtype=np.float32)[:, :, 3] / 255.0
        )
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

    # Legend with double-ended mini calligraphic strokes
    legend_items = [
        ("Core Ops (20)", COLORS["black"], 6.84, 0),
        ("Classic Nets (20)", COLORS["grey"], 8.44, 1),
        ("Generative (60)", COLORS["red"], 10.20, 2),
    ]
    for label, col, lx, s_idx in legend_items:
        sw_a = build_double_ended_stroke(norm_strokes[s_idx], 84, 24, left_tail_ratio=0.45, right_tail_ratio=0.75)
        sw_img = np.zeros((sw_a.shape[0], sw_a.shape[1], 4), dtype=np.float32)
        sw_img[:, :, :3] = _hex_to_rgb01(col)[None, None, :]
        sw_img[:, :, 3] = sw_a * 0.96
        ax.imshow(
            sw_img,
            extent=[lx, lx + 0.32, y_title - 0.065, y_title + 0.065],
            origin="upper", interpolation="bilinear", zorder=4,
        )
        ax.text(
            lx + 0.37, y_title, label,
            color=COLORS["black"], fontsize=9.2, fontweight="medium",
            family=font_sans, va="center", ha="left", zorder=4,
        )

    y_hdr_line = fig_h - 1.14
    ax.plot([left_m, right_m], [y_hdr_line, y_hdr_line], color=COLORS["divider"], linewidth=1.0, zorder=2)

    x_rank = 0.65
    x_label = 1.00
    x_bar_left = 4.28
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

    bar_h = 0.285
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

        total_w = max(0.055, (total / max_val) * bar_span)
        seg_sum = c_sc + n_sc + g_sc
        w_c = (c_sc / seg_sum) * total_w
        w_n = (n_sc / seg_sum) * total_w
        w_g = (g_sc / seg_sum) * total_w

        # Add subtle left dry-brush ink entry (starting right at x_bar_left) & right 飞白 exit
        lead_l_in = 0.08 if idx < 5 else (0.04 if idx == 5 else 0.0)
        tail_r_in = min(0.26, max(0.10, x_bar_right + 0.22 - (x_bar_left + total_w))) if idx < 5 else (0.07 if idx == 5 else 0.02)

        w_c_px = max(3, int(round(w_c * px_per_in)))
        w_n_px = max(3, int(round(w_n * px_per_in)))
        w_g_px = max(4, int(round(w_g * px_per_in)))
        lead_l_px = int(round(lead_l_in * px_per_in))
        tail_r_px = int(round(tail_r_in * px_per_in))

        bar_rgba = render_three_segment_bar(
            norm_strokes, idx, w_c_px, w_n_px, w_g_px, bar_h_px, lead_l_px, tail_r_px
        )
        # Anchor the solid visual body right at x_bar_left (allowing tiny left dry-brush wisps slightly left of 0 line)
        x_draw_left = x_bar_left - lead_l_in * 0.45
        draw_total_w = bar_rgba.shape[1] / float(px_per_in)
        ax.imshow(
            bar_rgba,
            extent=[x_draw_left, x_draw_left + draw_total_w, y - bar_h / 2, y + bar_h / 2],
            origin="upper", interpolation="bilinear", zorder=3,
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

    # Authentic master brush-written 「矩」 + small red chop in the lower-right 留白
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
