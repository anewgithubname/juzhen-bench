#!/usr/bin/env python3
"""Generate juzhen-bench logo assets in a Red / Black / Grey Chinese Ink-Splash (泼墨) style.

Palette:
  - Xuan Paper (宣纸): #F6F2EA / #EEE8DC
  - Charred Ink Black (焦墨黑): #1B1A18   -> Core Ops (20)
  - Ink Wash Grey (淡墨灰): #7E7B75       -> Classic Nets (20)
  - Cinnabar Red (朱砂红): #B82924        -> Generative (60) & Seal 「矩」
"""

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyBboxPatch, Polygon

COLORS = {
    "paper_light": "#F7F3EC",
    "paper": "#F3EEE4",
    "border": "#CFC9BE",
    "ghost": "#E2DDD4",
    "black": "#1B1A18",       # 焦墨黑 (Core Ops)
    "dark_grey": "#42403D",   # 浓墨灰
    "grey": "#7E7B75",        # 淡墨灰 (Classic Nets)
    "light_grey": "#A8A39B",  # 清墨灰
    "red": "#B82924",         # 朱砂红 (Generative & Seal)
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


def _smooth_noise_2d(h: int, w: int, sigma_px: float, rng: np.random.Generator) -> np.ndarray:
    """Fast separable Gaussian-smoothed 2D noise in pure NumPy."""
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
    n_droplets: int = 24,
    angle: float = 0.0,
) -> np.ndarray:
    """Composite a wet-on-wet organic ink splash (泼墨) + directional ink droplets (墨点)."""
    h, w, _ = rgb.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xn = xx / max(w - 1, 1)
    yn = yy / max(h - 1, 1)

    dx = xn - cx
    dy = yn - cy
    ca, sa = np.cos(angle), np.sin(angle)
    ux = (dx * ca + dy * sa) / max(rx, 1e-4)
    uy = (-dx * sa + dy * ca) / max(ry, 1e-4)
    r = np.sqrt(ux * ux + uy * uy)
    theta = np.arctan2(uy, ux)

    # Organic lobed splash contour via angular harmonics + smooth noise
    lobes = (
        1.0
        + 0.24 * np.sin(2.0 * theta + rng.uniform(0, 6.28))
        + 0.18 * np.sin(3.0 * theta + rng.uniform(0, 6.28))
        + 0.13 * np.sin(5.0 * theta + rng.uniform(0, 6.28))
        + 0.08 * np.sin(7.0 * theta + rng.uniform(0, 6.28))
        + 0.16 * noise_field
    )
    norm_r = r / np.maximum(lobes, 0.25)

    # Soft feathered wash core + subtle capillary wet-edge halo (水痕)
    core = np.clip(1.0 - norm_r, 0.0, 1.0) ** 0.72
    halo = np.exp(-((norm_r - 0.88) / 0.11) ** 2) * 0.28
    # Internal wash variation (墨韵浓淡)
    mottle = np.clip(0.75 + 0.30 * noise_field, 0.35, 1.15)
    alpha = np.clip((core * 0.85 + halo) * mottle, 0.0, 1.0) * max_alpha

    # Aspect-corrected pixel-scale droplets (飞墨点) so droplets are crisp & never stretched
    aspect = float(w) / max(float(h), 1.0)
    for _ in range(n_droplets):
        ang = rng.uniform(0, 2.0 * np.pi)
        dist = rng.uniform(0.68, 1.55)
        dcx = cx + np.cos(ang - angle) * rx * dist
        dcy = cy + np.sin(ang - angle) * ry * dist
        # Radius in y-normalized units; divide x by aspect to keep true circles/teardrops
        dr_base = rng.uniform(0.004, 0.016) * (1.25 / max(dist, 0.75))
        dr_along = dr_base * rng.uniform(1.0, 1.45)
        dr_perp = dr_base * rng.uniform(0.82, 1.05)
        ddx = (xn - dcx) * aspect
        ddy = yn - dcy
        ca2, sa2 = np.cos(ang), np.sin(ang)
        dux = (ddx * ca2 + ddy * sa2) / max(dr_along, 1e-4)
        duy = (-ddx * sa2 + ddy * ca2) / max(dr_perp, 1e-4)
        dr = np.sqrt(dux * dux + duy * duy)
        d_alpha = np.clip((1.0 - dr) * 5.0, 0.0, 1.0) * rng.uniform(0.28, 0.65)
        alpha = np.maximum(alpha, d_alpha)

    return rgb * (1.0 - alpha[:, :, None]) + ink_rgb[None, None, :] * alpha[:, :, None]


def make_ink_splash_canvas(w_px: int, h_px: int, mode: str = "banner", seed: int = 42) -> np.ndarray:
    """Create warm Xuan paper textured background with artistic Red/Black/Grey ink splashes (泼墨)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h_px, 0:w_px].astype(np.float32)
    xn = xx / max(w_px - 1, 1)
    yn = yy / max(h_px - 1, 1)

    c_top = np.array([248, 244, 237], dtype=np.float32) / 255.0
    c_bot = np.array([239, 234, 224], dtype=np.float32) / 255.0
    grad = 0.55 * yn + 0.45 * xn
    rgb = c_top[None, None, :] * (1.0 - grad[:, :, None]) + c_bot[None, None, :] * grad[:, :, None]

    # Subtle Xuan paper grain & horizontal mulberry fibers
    grain = rng.normal(0.0, 0.006, size=(h_px, w_px)).astype(np.float32)
    fibers = rng.normal(0.0, 0.0035, size=(h_px, 1)).astype(np.float32)
    rgb = np.clip(rgb + grain[:, :, None] + fibers[:, :, None], 0.0, 1.0)

    n1 = _smooth_noise_2d(h_px, w_px, sigma_px=min(h_px, w_px) * 0.065, rng=rng)
    n2 = _smooth_noise_2d(h_px, w_px, sigma_px=min(h_px, w_px) * 0.04, rng=rng)

    ink_black = np.array([24, 23, 21], dtype=np.float32) / 255.0
    ink_grey = np.array([92, 89, 84], dtype=np.float32) / 255.0
    ink_red = np.array([184, 41, 36], dtype=np.float32) / 255.0

    if mode == "icon":
        # Bold diagonal ink-splash behind the emblem (焦墨 + 淡墨 + 朱砂点染)
        rgb = _apply_ink_splash(rgb, 0.28, 0.74, 0.36, 0.28, ink_grey, 0.22, rng, n1, n_droplets=18, angle=-0.45)
        rgb = _apply_ink_splash(rgb, 0.68, 0.26, 0.30, 0.24, ink_black, 0.20, rng, n2, n_droplets=18, angle=0.35)
        rgb = _apply_ink_splash(rgb, 0.77, 0.21, 0.14, 0.12, ink_red, 0.22, rng, n1, n_droplets=10, angle=-0.2)
    else:
        # Banner: dramatic splashed ink framing left emblem + graceful ink wash & cinnabar mist on right
        rgb = _apply_ink_splash(rgb, 0.12, 0.54, 0.14, 0.44, ink_black, 0.22, rng, n1, n_droplets=24, angle=-0.25)
        rgb = _apply_ink_splash(rgb, 0.20, 0.78, 0.17, 0.32, ink_grey, 0.18, rng, n2, n_droplets=18, angle=0.25)
        rgb = _apply_ink_splash(rgb, 0.88, 0.74, 0.16, 0.38, ink_grey, 0.18, rng, n1, n_droplets=20, angle=-0.35)
        rgb = _apply_ink_splash(rgb, 0.84, 0.36, 0.08, 0.22, ink_red, 0.15, rng, n2, n_droplets=12, angle=0.4)

    rgba = np.ones((h_px, w_px, 4), dtype=np.float32)
    rgba[:, :, :3] = np.clip(rgb, 0.0, 1.0)
    return rgba


def draw_cinnabar_seal(ax, cx: float, cy: float, size: float, char: str = "矩") -> None:
    """Draw traditional vermilion red chop seal 「矩」."""
    ax.add_patch(FancyBboxPatch(
        (cx - size / 2, cy - size / 2), size, size,
        boxstyle=f"round,pad=0.0,rounding_size={size * 0.09}",
        facecolor=COLORS["red"], edgecolor="none", zorder=5,
    ))
    inset = size * 0.09
    ax.add_patch(FancyBboxPatch(
        (cx - size / 2 + inset, cy - size / 2 + inset),
        size - 2 * inset, size - 2 * inset,
        boxstyle=f"round,pad=0.0,rounding_size={size * 0.04}",
        facecolor="none", edgecolor=COLORS["paper_light"],
        linewidth=0.85, alpha=0.88, zorder=6,
    ))
    ax.text(
        cx, cy - size * 0.025, char,
        color=COLORS["paper_light"], fontsize=size * 44.0,
        fontproperties=_cjk_serif_prop(), va="center", ha="center", zorder=7,
    )


def write_icon_svg(out_path: Path) -> None:
    """Write pure-vector 512x512 Red/Black/Grey ink-splash emblem on Xuan paper."""
    cols = [
        (2, COLORS["black"]),  # Core Ops (焦墨黑)
        (3, COLORS["grey"]),   # Classic Nets (淡墨灰)
        (4, COLORS["red"]),    # Generative (朱砂红)
    ]
    cell_w, cell_h = 56, 52
    gap_x, gap_y = 18, 14
    x0 = (512 - (3 * cell_w + 2 * gap_x)) / 2
    y0 = (512 - (4 * cell_h + 3 * gap_y)) / 2

    rects = []
    for c_idx, (active_rows, color) in enumerate(cols):
        cx = x0 + c_idx * (cell_w + gap_x)
        for r_from_bottom in range(4):
            row_from_top = 3 - r_from_bottom
            cy = y0 + row_from_top * (cell_h + gap_y)
            fill = color if r_from_bottom < active_rows else COLORS["ghost"]
            opacity = "0.96" if r_from_bottom < active_rows else "0.78"
            rects.append(
                f'    <rect x="{cx:.0f}" y="{cy:.0f}" width="{cell_w}" height="{cell_h}" '
                f'rx="10" fill="{fill}" fill-opacity="{opacity}"/>'
            )

    b_top, b_bot, b_arm = 104, 408, 32
    b_lx, b_rx = 98, 414

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512" width="512" height="512" role="img" aria-label="juzhen-bench ink-splash logo">
  <defs>
    <linearGradient id="xuanPaper" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#F8F4ED"/>
      <stop offset="100%" stop-color="#ECE6DA"/>
    </linearGradient>
    <radialGradient id="inkWash1" cx="50%" cy="50%" r="50%">
      <stop offset="0%" stop-color="#1B1A18" stop-opacity="0.16"/>
      <stop offset="70%" stop-color="#1B1A18" stop-opacity="0.06"/>
      <stop offset="100%" stop-color="#1B1A18" stop-opacity="0"/>
    </radialGradient>
    <radialGradient id="redWash" cx="50%" cy="50%" r="50%">
      <stop offset="0%" stop-color="#B82924" stop-opacity="0.18"/>
      <stop offset="75%" stop-color="#B82924" stop-opacity="0.05"/>
      <stop offset="100%" stop-color="#B82924" stop-opacity="0"/>
    </radialGradient>
    <clipPath id="tileClip">
      <rect x="16" y="16" width="480" height="480" rx="106"/>
    </clipPath>
  </defs>

  <rect x="16" y="16" width="480" height="480" rx="106" fill="url(#xuanPaper)" stroke="{COLORS['border']}" stroke-width="5"/>

  <!-- Organic ink-splash (泼墨) washes & splatter droplets -->
  <g clip-path="url(#tileClip)">
    <ellipse cx="155" cy="365" rx="170" ry="125" transform="rotate(-18 155 365)" fill="url(#inkWash1)"/>
    <ellipse cx="365" cy="145" rx="145" ry="110" transform="rotate(22 365 145)" fill="url(#inkWash1)"/>
    <ellipse cx="395" cy="120" rx="80" ry="65" fill="url(#redWash)"/>
    <circle cx="88" cy="396" r="7" fill="#1B1A18" fill-opacity="0.24"/>
    <circle cx="64" cy="366" r="4" fill="#1B1A18" fill-opacity="0.20"/>
    <circle cx="118" cy="436" r="5" fill="#7E7B75" fill-opacity="0.25"/>
    <circle cx="428" cy="96" r="6" fill="#B82924" fill-opacity="0.32"/>
    <circle cx="446" cy="134" r="3.5" fill="#1B1A18" fill-opacity="0.24"/>
    <circle cx="388" cy="70" r="4" fill="#B82924" fill-opacity="0.26"/>
  </g>

  <rect x="34" y="34" width="444" height="444" rx="90" fill="none" stroke="{COLORS['border']}" stroke-width="2" stroke-opacity="0.55"/>

  <!-- Charred-ink Matrix Brackets [  ] -->
  <path d="M {b_lx + b_arm} {b_top} H {b_lx} V {b_bot} H {b_lx + b_arm}"
        fill="none" stroke="{COLORS['black']}" stroke-width="15" stroke-linecap="round" stroke-linejoin="round"/>
  <path d="M {b_rx - b_arm} {b_top} H {b_rx} V {b_bot} H {b_rx - b_arm}"
        fill="none" stroke="{COLORS['black']}" stroke-width="15" stroke-linecap="round" stroke-linejoin="round"/>

  <!-- 3x4 Matrix Benchmark Cells (焦墨黑 / 淡墨灰 / 朱砂红) -->
  <g>
{chr(10).join(rects)}
  </g>
</svg>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(svg, encoding="utf-8")
    print(f"Saved {out_path}")


def draw_emblem(ax, ox: float, oy: float, size: float, show_tile: bool = True) -> None:
    """Draw the Red/Black/Grey [ 3x4 matrix-bar ] emblem in 1:1 inch coordinates."""
    if show_tile:
        ax.add_patch(FancyBboxPatch(
            (ox, oy), size, size,
            boxstyle=f"round,pad=0.0,rounding_size={size * 0.21}",
            facecolor=COLORS["paper_light"], edgecolor=COLORS["border"],
            linewidth=1.35, alpha=0.88, zorder=2,
        ))
        inset = size * 0.042
        ax.add_patch(FancyBboxPatch(
            (ox + inset, oy + inset), size - 2 * inset, size - 2 * inset,
            boxstyle=f"round,pad=0.0,rounding_size={size * 0.175}",
            facecolor="none", edgecolor=COLORS["border"],
            linewidth=0.7, alpha=0.65, zorder=2.5,
        ))

    def px(u: float) -> float:
        return ox + (u / 512.0) * size

    def py(v: float) -> float:
        return oy + ((512.0 - v) / 512.0) * size

    b_top, b_bot, b_arm = 104, 408, 32
    b_lx, b_rx = 98, 414
    lw_pt = (15.0 / 512.0) * size * 72.0
    ax.plot(
        [px(b_lx + b_arm), px(b_lx), px(b_lx), px(b_lx + b_arm)],
        [py(b_top), py(b_top), py(b_bot), py(b_bot)],
        color=COLORS["black"], linewidth=lw_pt,
        solid_capstyle="round", solid_joinstyle="round", zorder=3,
    )
    ax.plot(
        [px(b_rx - b_arm), px(b_rx), px(b_rx), px(b_rx - b_arm)],
        [py(b_top), py(b_top), py(b_bot), py(b_bot)],
        color=COLORS["black"], linewidth=lw_pt,
        solid_capstyle="round", solid_joinstyle="round", zorder=3,
    )

    cols = [
        (2, COLORS["black"]),
        (3, COLORS["grey"]),
        (4, COLORS["red"]),
    ]
    cell_w, cell_h = 56, 52
    gap_x, gap_y = 18, 14
    x0 = (512 - (3 * cell_w + 2 * gap_x)) / 2
    y0 = (512 - (4 * cell_h + 3 * gap_y)) / 2

    for c_idx, (active_rows, color) in enumerate(cols):
        cx = x0 + c_idx * (cell_w + gap_x)
        for r_from_bottom in range(4):
            row_from_top = 3 - r_from_bottom
            cy_top = y0 + row_from_top * (cell_h + gap_y)
            cy_bot = cy_top + cell_h
            active = r_from_bottom < active_rows
            ax.add_patch(FancyBboxPatch(
                (px(cx), py(cy_bot)),
                (cell_w / 512.0) * size,
                (cell_h / 512.0) * size,
                boxstyle=f"round,pad=0.0,rounding_size={(10.0 / 512.0) * size}",
                facecolor=color if active else COLORS["ghost"],
                alpha=0.96 if active else 0.78,
                edgecolor="none",
                zorder=4,
            ))


def render_icon_png(out_path: Path) -> None:
    """Render 512x512 square PNG emblem with wet-on-wet ink splash (泼墨)."""
    fig_s = 4.0
    fig = plt.figure(figsize=(fig_s, fig_s), dpi=128, facecolor="none")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor="none")
    ax.set_xlim(0, fig_s)
    ax.set_ylim(0, fig_s)
    ax.set_aspect("equal")
    ax.axis("off")

    pad = 0.14
    size = fig_s - 2 * pad
    clip_tile = FancyBboxPatch(
        (pad, pad), size, size,
        boxstyle=f"round,pad=0.0,rounding_size={size * 0.21}",
        facecolor="none", edgecolor="none", zorder=1,
    )
    ax.add_patch(clip_tile)

    tex = make_ink_splash_canvas(512, 512, mode="icon", seed=17)
    im = ax.imshow(tex, extent=[pad, pad + size, pad, pad + size], origin="upper", zorder=1.5)
    im.set_clip_path(clip_tile)

    ax.add_patch(FancyBboxPatch(
        (pad, pad), size, size,
        boxstyle=f"round,pad=0.0,rounding_size={size * 0.21}",
        facecolor="none", edgecolor=COLORS["border"], linewidth=1.8, zorder=2.2,
    ))
    inset = size * 0.042
    ax.add_patch(FancyBboxPatch(
        (pad + inset, pad + inset), size - 2 * inset, size - 2 * inset,
        boxstyle=f"round,pad=0.0,rounding_size={size * 0.175}",
        facecolor="none", edgecolor=COLORS["border"], linewidth=0.8, alpha=0.6, zorder=2.3,
    ))

    draw_emblem(ax, ox=pad, oy=pad, size=size, show_tile=False)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=128, transparent=True)
    plt.close(fig)
    print(f"Saved {out_path}")


def render_banner_png(out_path: Path) -> None:
    """Render horizontal README hero logo banner with Red/Black/Grey ink-splash (泼墨)."""
    font_title = _pick_font(["IBM Plex Serif", "Inter Display", "Inter"], "DejaVu Serif")
    font_mono = _pick_font(["IBM Plex Mono", "JetBrains Mono", "SF Mono"], "DejaVu Sans Mono")

    fig_w, fig_h = 7.9, 2.22
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=220, facecolor="none")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor="none")
    ax.set_xlim(0, fig_w)
    ax.set_ylim(0, fig_h)
    ax.set_aspect("equal")
    ax.axis("off")

    margin = 0.07
    card_w, card_h = fig_w - 2 * margin, fig_h - 2 * margin
    card_clip = FancyBboxPatch(
        (margin, margin), card_w, card_h,
        boxstyle="round,pad=0.0,rounding_size=0.18",
        facecolor="none", edgecolor="none", zorder=1,
    )
    ax.add_patch(card_clip)

    tex = make_ink_splash_canvas(int(fig_w * 160), int(fig_h * 160), mode="banner", seed=31)
    im = ax.imshow(
        tex, extent=[margin, margin + card_w, margin, margin + card_h],
        origin="upper", zorder=1.2,
    )
    im.set_clip_path(card_clip)

    # Scroll double hairline border
    ax.add_patch(FancyBboxPatch(
        (margin, margin), card_w, card_h,
        boxstyle="round,pad=0.0,rounding_size=0.18",
        facecolor="none", edgecolor=COLORS["border"], linewidth=1.4, zorder=2,
    ))
    in_m = margin + 0.065
    ax.add_patch(FancyBboxPatch(
        (in_m, in_m), fig_w - 2 * in_m, fig_h - 2 * in_m,
        boxstyle="round,pad=0.0,rounding_size=0.13",
        facecolor="none", edgecolor=COLORS["border"], linewidth=0.65, alpha=0.65, zorder=2,
    ))

    # Left square emblem (semi-translucent paper tile so ink splash peeks organically behind it)
    emblem_size = 1.36
    emblem_x = 0.44
    emblem_y = (fig_h - emblem_size) / 2.0
    draw_emblem(ax, ox=emblem_x, oy=emblem_y, size=emblem_size, show_tile=True)

    # Wordmark: juzhen-bench
    tx = emblem_x + emblem_size + 0.36
    ax.text(
        tx, fig_h * 0.59, "juzhen-bench",
        color=COLORS["black"], fontsize=38.0, fontweight="semibold",
        family=font_title, va="center", ha="left", zorder=4,
    )

    # Cinnabar red seal 「矩」
    draw_cinnabar_seal(ax, cx=tx + 4.02, cy=fig_h * 0.60, size=0.42, char="矩")

    # Subtitle
    ax.text(
        tx + 0.03, fig_h * 0.295,
        "CROSS-PLATFORM ML BENCHMARK  ·  CPU · CUDA · ROCM · METAL",
        color=COLORS["dark_grey"], fontsize=9.1, fontweight="medium",
        family=font_mono, va="center", ha="left", zorder=4,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, transparent=True)
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    repo = Path(__file__).resolve().parent.parent
    write_icon_svg(repo / "assets" / "icon.svg")
    render_icon_png(repo / "assets" / "icon.png")
    render_banner_png(repo / "assets" / "logo.png")
