#!/usr/bin/env python3
"""Generate juzhen-bench logo assets in a Chinese Ink-Wash Painting (中国水墨画) aesthetic.

Outputs:
  - assets/icon.svg  (pure geometric vector emblem on Xuan paper)
  - assets/icon.png  (512x512 square emblem with subtle Xuan paper grain)
  - assets/logo.png  (horizontal README hero banner with ink-wash mountain mist & cinnabar seal 「矩」)
"""

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

# Chinese Ink-Wash & Mineral Pigments (水墨丹青 / 浅绛山水)
COLORS = {
    "paper_light": "#F7F3EA",  # 宣纸 (Xuan paper highlight)
    "paper": "#F3EDE1",        # 宣纸 (Warm Xuan paper)
    "paper_edge": "#E7DFD0",   # 仿古宣边 (Aged paper tone)
    "border": "#D2C8B6",       # 绢边淡墨 (Scroll hairline border)
    "ghost": "#E3DBCC",        # 清墨占位格 (Faint ink wash grid cell)
    "ink_dark": "#1D1C1A",     # 焦墨 (Charred ink — titles & brackets)
    "ink_mid": "#4A4640",      # 重墨 (Heavy ink — secondary)
    "ink_muted": "#756E64",    # 淡墨 (Light ink — subtitles)
    "core_ops": "#2E5B62",     # 黛青 (Mineral azurite indigo-teal)
    "classic_nets": "#B68756", # 赭石 (Mineral burnt ochre)
    "generative": "#B83B2A",   # 朱砂 (Cinnabar / seal vermilion)
    "seal": "#B83B2A",         # 朱砂印泥 (Cinnabar chop ink)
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


def make_xuan_paper_rgba(w_px: int, h_px: int, with_mountains: bool = True, seed: int = 7) -> np.ndarray:
    """Synthesize warm Xuan paper texture + optional soft Song-style misty ink-wash mountains."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h_px, 0:w_px].astype(np.float32)
    xn = xx / max(w_px - 1, 1)
    yn = yy / max(h_px - 1, 1)  # 0 at top, 1 at bottom

    # Warm Xuan paper base gradient (slightly warmer toward bottom-right)
    c_top = np.array([247, 243, 234], dtype=np.float32) / 255.0
    c_bot = np.array([239, 232, 219], dtype=np.float32) / 255.0
    grad = 0.55 * yn + 0.45 * xn
    rgb = c_top[None, None, :] * (1.0 - grad[:, :, None]) + c_bot[None, None, :] * grad[:, :, None]

    # Subtle organic paper grain + faint horizontal mulberry fibers
    grain = rng.normal(0.0, 0.007, size=(h_px, w_px)).astype(np.float32)
    row_fibers = rng.normal(0.0, 0.004, size=(h_px, 1)).astype(np.float32)
    rgb = np.clip(rgb + grain[:, :, None] + row_fibers[:, :, None], 0.0, 1.0)

    if with_mountains:
        # Three soft overlapping distant ink-wash mountain ridges (水墨远山) fading into mist (留白)
        # Ridges rise gracefully on the right side to balance the left-anchored emblem
        x_row = np.linspace(0.0, 1.0, w_px, dtype=np.float32)
        envelope = np.clip((x_row - 0.12) / 0.88, 0.0, 1.0) ** 1.15

        layers = [
            # (base_y, amp, freqs/phases, ink_rgb, max_alpha, mist_decay)
            (0.80, 0.24, [(2.1, 0.6, 0.55), (4.7, 1.4, 0.28), (9.3, 0.2, 0.10)],
             np.array([58, 62, 60]) / 255.0, 0.075, 4.8),
            (0.88, 0.22, [(1.7, 2.2, 0.60), (3.9, 0.3, 0.26), (8.1, 1.9, 0.11)],
             np.array([42, 44, 43]) / 255.0, 0.110, 5.5),
            (0.95, 0.17, [(2.4, 3.8, 0.58), (5.5, 1.1, 0.28), (11.0, 0.7, 0.09)],
             np.array([30, 29, 27]) / 255.0, 0.140, 6.2),
        ]

        for base_y, amp, harmonics, ink_col, max_a, decay in layers:
            ridge = np.zeros_like(x_row)
            for freq, phase, wt in harmonics:
                ridge += wt * np.sin(2.0 * np.pi * freq * x_row + phase)
            ridge = (ridge - ridge.min()) / max(ridge.max() - ridge.min(), 1e-6)
            crest_y = base_y - amp * ridge * envelope  # smaller y = higher mountain

            depth = yn - crest_y[None, :]  # > 0 inside mountain
            # Soft brush edge at crest + ink-wash mist fade downward into white paper (留白)
            edge = np.clip(depth * 95.0, 0.0, 1.0)
            mist = np.exp(-np.maximum(depth, 0.0) * decay)
            alpha = (edge * mist * max_a * (0.35 + 0.65 * envelope[None, :])).astype(np.float32)
            rgb = rgb * (1.0 - alpha[:, :, None]) + ink_col[None, None, :] * alpha[:, :, None]

    rgba = np.ones((h_px, w_px, 4), dtype=np.float32)
    rgba[:, :, :3] = np.clip(rgb, 0.0, 1.0)
    return rgba


def draw_cinnabar_seal(ax, cx: float, cy: float, size: float, char: str = "矩") -> None:
    """Draw a traditional Chinese cinnabar red chop seal (朱砂印章)."""
    # Slightly weathered vermilion square stamp
    outer = FancyBboxPatch(
        (cx - size / 2, cy - size / 2), size, size,
        boxstyle=f"round,pad=0.0,rounding_size={size * 0.09}",
        facecolor=COLORS["seal"],
        edgecolor="none",
        zorder=5,
    )
    ax.add_patch(outer)
    # Delicate inner paper hairline frame
    inset = size * 0.09
    inner = FancyBboxPatch(
        (cx - size / 2 + inset, cy - size / 2 + inset),
        size - 2 * inset, size - 2 * inset,
        boxstyle=f"round,pad=0.0,rounding_size={size * 0.04}",
        facecolor="none",
        edgecolor=COLORS["paper_light"],
        linewidth=0.85,
        alpha=0.85,
        zorder=6,
    )
    ax.add_patch(inner)
    # Carved character in white-on-red (白文印)
    cjk_prop = _cjk_serif_prop()
    ax.text(
        cx, cy - size * 0.025, char,
        color=COLORS["paper_light"],
        fontsize=size * 44.0,
        fontproperties=cjk_prop,
        va="center", ha="center",
        zorder=7,
    )


def write_icon_svg(out_path: Path) -> None:
    """Write pure-vector 512x512 Chinese ink-wash geometric emblem on Xuan paper."""
    cols = [
        (2, COLORS["core_ops"]),      # 黛青 Core Ops
        (3, COLORS["classic_nets"]),  # 赭石 Classic Nets
        (4, COLORS["generative"]),    # 朱砂 Generative
    ]
    cell_w, cell_h = 56, 52
    gap_x, gap_y = 18, 14
    grid_w = 3 * cell_w + 2 * gap_x
    grid_h = 4 * cell_h + 3 * gap_y
    x0 = (512 - grid_w) / 2
    y0 = (512 - grid_h) / 2

    rects = []
    for c_idx, (active_rows, color) in enumerate(cols):
        cx = x0 + c_idx * (cell_w + gap_x)
        for r_from_bottom in range(4):
            row_from_top = 3 - r_from_bottom
            cy = y0 + row_from_top * (cell_h + gap_y)
            fill = color if r_from_bottom < active_rows else COLORS["ghost"]
            opacity = "0.96" if r_from_bottom < active_rows else "0.80"
            rects.append(
                f'    <rect x="{cx:.0f}" y="{cy:.0f}" width="{cell_w}" height="{cell_h}" '
                f'rx="10" fill="{fill}" fill-opacity="{opacity}"/>'
            )

    b_top, b_bot, b_arm = 104, 408, 32
    b_lx, b_rx = 98, 414

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512" width="512" height="512" role="img" aria-label="juzhen-bench ink-wash logo">
  <defs>
    <linearGradient id="xuanPaper" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#F8F4EC"/>
      <stop offset="100%" stop-color="#ECE4D5"/>
    </linearGradient>
    <linearGradient id="mistMountain" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="#2D2C29" stop-opacity="0.10"/>
      <stop offset="100%" stop-color="#2D2C29" stop-opacity="0.0"/>
    </linearGradient>
    <clipPath id="tileClip">
      <rect x="16" y="16" width="480" height="480" rx="106"/>
    </clipPath>
  </defs>

  <!-- Mounted Xuan Paper Tile -->
  <rect x="16" y="16" width="480" height="480" rx="106" fill="url(#xuanPaper)" stroke="{COLORS['border']}" stroke-width="5"/>

  <!-- Subtle distant ink-wash hills inside tile -->
  <g clip-path="url(#tileClip)">
    <path d="M 16 405 Q 145 342 260 388 T 496 350 L 496 496 L 16 496 Z" fill="url(#mistMountain)"/>
  </g>

  <!-- Inner scroll hairline frame -->
  <rect x="34" y="34" width="444" height="444" rx="90" fill="none" stroke="{COLORS['border']}" stroke-width="2" stroke-opacity="0.55"/>

  <!-- Charred-ink Matrix Brackets [  ] -->
  <path d="M {b_lx + b_arm} {b_top} H {b_lx} V {b_bot} H {b_lx + b_arm}"
        fill="none" stroke="{COLORS['ink_dark']}" stroke-width="15" stroke-linecap="round" stroke-linejoin="round"/>
  <path d="M {b_rx - b_arm} {b_top} H {b_rx} V {b_bot} H {b_rx - b_arm}"
        fill="none" stroke="{COLORS['ink_dark']}" stroke-width="15" stroke-linecap="round" stroke-linejoin="round"/>

  <!-- 3x4 Matrix Benchmark Cells (黛青 / 赭石 / 朱砂) -->
  <g>
{chr(10).join(rects)}
  </g>
</svg>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(svg, encoding="utf-8")
    print(f"Saved {out_path}")


def draw_emblem(ax, ox: float, oy: float, size: float, show_tile: bool = True) -> None:
    """Draw the Xuan-paper [ 3x4 matrix-bar ] emblem in 1:1 inch coordinates."""
    if show_tile:
        tile = FancyBboxPatch(
            (ox, oy), size, size,
            boxstyle=f"round,pad=0.0,rounding_size={size * 0.21}",
            facecolor=COLORS["paper_light"],
            edgecolor=COLORS["border"],
            linewidth=1.4,
            zorder=2,
        )
        ax.add_patch(tile)
        inset = size * 0.042
        inner = FancyBboxPatch(
            (ox + inset, oy + inset), size - 2 * inset, size - 2 * inset,
            boxstyle=f"round,pad=0.0,rounding_size={size * 0.175}",
            facecolor="none",
            edgecolor=COLORS["border"],
            linewidth=0.7,
            alpha=0.65,
            zorder=2.5,
        )
        ax.add_patch(inner)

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
        color=COLORS["ink_dark"], linewidth=lw_pt,
        solid_capstyle="round", solid_joinstyle="round", zorder=3,
    )
    ax.plot(
        [px(b_rx - b_arm), px(b_rx), px(b_rx), px(b_rx - b_arm)],
        [py(b_top), py(b_top), py(b_bot), py(b_bot)],
        color=COLORS["ink_dark"], linewidth=lw_pt,
        solid_capstyle="round", solid_joinstyle="round", zorder=3,
    )

    cols = [
        (2, COLORS["core_ops"]),
        (3, COLORS["classic_nets"]),
        (4, COLORS["generative"]),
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
            patch = FancyBboxPatch(
                (px(cx), py(cy_bot)),
                (cell_w / 512.0) * size,
                (cell_h / 512.0) * size,
                boxstyle=f"round,pad=0.0,rounding_size={(10.0 / 512.0) * size}",
                facecolor=color if active else COLORS["ghost"],
                alpha=0.96 if active else 0.80,
                edgecolor="none",
                zorder=4,
            )
            ax.add_patch(patch)


def render_icon_png(out_path: Path) -> None:
    """Render 512x512 square PNG emblem on textured Xuan paper."""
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

    tex = make_xuan_paper_rgba(512, 512, with_mountains=True, seed=11)
    im = ax.imshow(tex, extent=[pad, pad + size, pad, pad + size], origin="upper", zorder=1.5)
    im.set_clip_path(clip_tile)

    # Outer border + inner frame + emblem
    border = FancyBboxPatch(
        (pad, pad), size, size,
        boxstyle=f"round,pad=0.0,rounding_size={size * 0.21}",
        facecolor="none", edgecolor=COLORS["border"], linewidth=1.8, zorder=2.2,
    )
    ax.add_patch(border)
    inset = size * 0.042
    inner = FancyBboxPatch(
        (pad + inset, pad + inset), size - 2 * inset, size - 2 * inset,
        boxstyle=f"round,pad=0.0,rounding_size={size * 0.175}",
        facecolor="none", edgecolor=COLORS["border"], linewidth=0.8, alpha=0.6, zorder=2.3,
    )
    ax.add_patch(inner)

    draw_emblem(ax, ox=pad, oy=pad, size=size, show_tile=False)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=128, transparent=True)
    plt.close(fig)
    print(f"Saved {out_path}")


def render_banner_png(out_path: Path) -> None:
    """Render horizontal README hero logo banner in Chinese Ink-Wash style."""
    font_title = _pick_font(["IBM Plex Serif", "Inter Display", "Inter"], "DejaVu Serif")
    font_mono = _pick_font(["IBM Plex Mono", "JetBrains Mono", "SF Mono"], "DejaVu Sans Mono")

    fig_w, fig_h = 7.85, 2.20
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

    # Textured Xuan paper + distant ink-wash mountain mist (水墨远山)
    tex = make_xuan_paper_rgba(int(fig_w * 180), int(fig_h * 180), with_mountains=True, seed=19)
    im = ax.imshow(
        tex,
        extent=[margin, margin + card_w, margin, margin + card_h],
        origin="upper", zorder=1.2,
    )
    im.set_clip_path(card_clip)

    # Scroll double hairline border
    outer_border = FancyBboxPatch(
        (margin, margin), card_w, card_h,
        boxstyle="round,pad=0.0,rounding_size=0.18",
        facecolor="none", edgecolor=COLORS["border"], linewidth=1.4, zorder=2,
    )
    ax.add_patch(outer_border)
    in_m = margin + 0.065
    inner_border = FancyBboxPatch(
        (in_m, in_m), fig_w - 2 * in_m, fig_h - 2 * in_m,
        boxstyle="round,pad=0.0,rounding_size=0.13",
        facecolor="none", edgecolor=COLORS["border"], linewidth=0.65, alpha=0.65, zorder=2,
    )
    ax.add_patch(inner_border)

    # Left square emblem
    emblem_size = 1.36
    emblem_x = 0.42
    emblem_y = (fig_h - emblem_size) / 2.0
    draw_emblem(ax, ox=emblem_x, oy=emblem_y, size=emblem_size, show_tile=True)

    # Wordmark: juzhen-bench in deep charred ink (焦墨)
    tx = emblem_x + emblem_size + 0.36
    ax.text(
        tx, fig_h * 0.59, "juzhen-bench",
        color=COLORS["ink_dark"], fontsize=38.0, fontweight="semibold",
        family=font_title, va="center", ha="left", zorder=4,
    )

    # Traditional cinnabar red seal stamp 「矩」 tucked neatly beside wordmark
    draw_cinnabar_seal(ax, cx=tx + 4.02, cy=fig_h * 0.60, size=0.42, char="矩")

    # Subtitle line in light ink (淡墨)
    ax.text(
        tx + 0.03, fig_h * 0.295,
        "CROSS-PLATFORM ML BENCHMARK  ·  CPU · CUDA · ROCM · METAL",
        color=COLORS["ink_muted"], fontsize=9.1, fontweight="medium",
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
