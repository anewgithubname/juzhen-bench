#!/usr/bin/env python3
"""Generate juzhen-bench vector icon (assets/icon.svg), square PNG (assets/icon.png),
and horizontal README hero banner (assets/logo.png).

Palette: Traditional Colors of Japan (日本の伝統色)
https://en.wikipedia.org/wiki/Traditional_colors_of_Japan
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

COLORS = {
    "card": "#1E1B19",         # deep sumi card
    "tile": "#272320",         # 墨色 Sumi-iro
    "tile_border": "#413A36",  # 藍墨茶 Aisumicha (warm hairline)
    "ghost": "#342E2B",        # subtle inactive matrix cell
    "bracket": "#DCD7CC",      # warm silk porcelain (瓶覗/白練)
    "text": "#EBF6F7",         # 藍白 Aijiro
    "muted": "#B9A193",        # 白鼠 Shironezumi
    "dim": "#8C7D74",          # 銀鼠 Ginnezumi
    "core_ops": "#48929B",     # 浅葱色 Asagi-iro
    "classic_nets": "#D3B17D", # 蒸栗色 Mushikuri-iro
    "generative": "#CB6649",   # 遠州茶 Enshūcha
}


def _pick_font(candidates: list[str], fallback: str) -> str:
    available = {f.name for f in fm.fontManager.ttflist}
    for name in candidates:
        if name in available:
            return name
    return fallback


def write_icon_svg(out_path: Path) -> None:
    """Write pure-vector 512x512 geometric emblem (no text -> identical on every OS)."""
    cols = [
        (2, COLORS["core_ops"]),      # Core Ops
        (3, COLORS["classic_nets"]),  # Classic Nets
        (4, COLORS["generative"]),    # Generative
    ]
    cell_w, cell_h = 56, 52
    gap_x, gap_y = 18, 14
    grid_w = 3 * cell_w + 2 * gap_x      # 204
    grid_h = 4 * cell_h + 3 * gap_y      # 250
    x0 = (512 - grid_w) / 2              # 154
    y0 = (512 - grid_h) / 2              # 131

    rects = []
    for c_idx, (active_rows, color) in enumerate(cols):
        cx = x0 + c_idx * (cell_w + gap_x)
        for r_from_bottom in range(4):
            row_from_top = 3 - r_from_bottom
            cy = y0 + row_from_top * (cell_h + gap_y)
            fill = color if r_from_bottom < active_rows else COLORS["ghost"]
            opacity = "1" if r_from_bottom < active_rows else "0.75"
            rects.append(
                f'    <rect x="{cx:.0f}" y="{cy:.0f}" width="{cell_w}" height="{cell_h}" '
                f'rx="11" fill="{fill}" fill-opacity="{opacity}"/>'
            )

    b_top, b_bot = 104, 408
    b_arm = 32
    b_lx = 98
    b_rx = 414

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512" width="512" height="512" role="img" aria-label="juzhen-bench logo">
  <defs>
    <linearGradient id="sumiBg" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#2B2724"/>
      <stop offset="100%" stop-color="#1B1816"/>
    </linearGradient>
  </defs>

  <!-- Rounded Sumi-iro Tile -->
  <rect x="16" y="16" width="480" height="480" rx="108" fill="url(#sumiBg)" stroke="{COLORS['tile_border']}" stroke-width="4.5"/>

  <!-- Matrix Brackets [  ] -->
  <path d="M {b_lx + b_arm} {b_top} H {b_lx} V {b_bot} H {b_lx + b_arm}"
        fill="none" stroke="{COLORS['bracket']}" stroke-width="15" stroke-linecap="round" stroke-linejoin="round"/>
  <path d="M {b_rx - b_arm} {b_top} H {b_rx} V {b_bot} H {b_rx - b_arm}"
        fill="none" stroke="{COLORS['bracket']}" stroke-width="15" stroke-linecap="round" stroke-linejoin="round"/>

  <!-- 3x4 Matrix Benchmark Cells -->
  <g>
{chr(10).join(rects)}
  </g>
</svg>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(svg, encoding="utf-8")
    print(f"Saved {out_path}")


def draw_emblem(ax, ox: float, oy: float, size: float, show_tile: bool = True) -> None:
    """Draw the exact [ 3x4 matrix-bar ] emblem in 1:1 inch coordinates."""
    if show_tile:
        tile = FancyBboxPatch(
            (ox, oy), size, size,
            boxstyle=f"round,pad=0.0,rounding_size={size * 0.21}",
            facecolor=COLORS["tile"],
            edgecolor=COLORS["tile_border"],
            linewidth=1.4,
            zorder=2,
        )
        ax.add_patch(tile)

    def px(u: float) -> float:
        return ox + (u / 512.0) * size

    def py(v: float) -> float:
        return oy + ((512.0 - v) / 512.0) * size

    # Sleek architectural matrix brackets [  ]
    # 15 SVG units out of 512 -> in points (72 pt / inch): (15 / 512) * size * 72
    b_top, b_bot, b_arm = 104, 408, 32
    b_lx, b_rx = 98, 414
    lw_pt = (15.0 / 512.0) * size * 72.0
    ax.plot(
        [px(b_lx + b_arm), px(b_lx), px(b_lx), px(b_lx + b_arm)],
        [py(b_top), py(b_top), py(b_bot), py(b_bot)],
        color=COLORS["bracket"], linewidth=lw_pt,
        solid_capstyle="round", solid_joinstyle="round", zorder=3,
    )
    ax.plot(
        [px(b_rx - b_arm), px(b_rx), px(b_rx), px(b_rx - b_arm)],
        [py(b_top), py(b_top), py(b_bot), py(b_bot)],
        color=COLORS["bracket"], linewidth=lw_pt,
        solid_capstyle="round", solid_joinstyle="round", zorder=3,
    )

    # 3x4 matrix cells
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
                boxstyle=f"round,pad=0.0,rounding_size={(11.0 / 512.0) * size}",
                facecolor=color if active else COLORS["ghost"],
                alpha=1.0 if active else 0.78,
                edgecolor="none",
                zorder=4,
            )
            ax.add_patch(patch)


def render_icon_png(out_path: Path) -> None:
    """Render 512x512 square PNG emblem with 1:1 equal aspect and transparent corners."""
    fig_s = 4.0
    fig = plt.figure(figsize=(fig_s, fig_s), dpi=128, facecolor="none")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor="none")
    ax.set_xlim(0, fig_s)
    ax.set_ylim(0, fig_s)
    ax.set_aspect("equal")
    ax.axis("off")

    pad = 0.14
    draw_emblem(ax, ox=pad, oy=pad, size=fig_s - 2 * pad, show_tile=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=128, transparent=True)
    plt.close(fig)
    print(f"Saved {out_path}")


def render_banner_png(out_path: Path) -> None:
    """Render horizontal README hero logo banner in 1:1 inch coordinates (transparent outside card)."""
    font_title = _pick_font(["IBM Plex Serif", "Inter Display", "Inter"], "DejaVu Serif")
    font_mono = _pick_font(["IBM Plex Mono", "JetBrains Mono", "SF Mono"], "DejaVu Sans Mono")

    fig_w, fig_h = 7.75, 2.15
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=220, facecolor="none")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor="none")
    ax.set_xlim(0, fig_w)
    ax.set_ylim(0, fig_h)
    ax.set_aspect("equal")
    ax.axis("off")

    # Outer sleek rounded sumi card (transparent outside corners -> works on GitHub Light & Dark)
    margin = 0.08
    card = FancyBboxPatch(
        (margin, margin), fig_w - 2 * margin, fig_h - 2 * margin,
        boxstyle="round,pad=0.0,rounding_size=0.22",
        facecolor=COLORS["card"],
        edgecolor=COLORS["tile_border"],
        linewidth=1.3,
        zorder=1,
    )
    ax.add_patch(card)

    # Left square emblem (perfect 1:1 square, vertically centered)
    emblem_size = 1.42
    emblem_x = 0.44
    emblem_y = (fig_h - emblem_size) / 2.0
    draw_emblem(ax, ox=emblem_x, oy=emblem_y, size=emblem_size, show_tile=True)

    # Wordmark: juzhen-bench
    tx = emblem_x + emblem_size + 0.40
    ax.text(
        tx, fig_h * 0.59, "juzhen-bench",
        color=COLORS["text"], fontsize=38.0, fontweight="semibold",
        family=font_title, va="center", ha="left", zorder=4,
    )

    # Subtitle line
    ax.text(
        tx + 0.03, fig_h * 0.30,
        "CROSS-PLATFORM ML BENCHMARK  ·  CPU · CUDA · ROCM · METAL",
        color=COLORS["muted"], fontsize=9.1, fontweight="medium",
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
