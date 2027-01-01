#!/usr/bin/env python3
"""Generate juzhen-bench logo assets in clean Chinese Calligraphy Brushstroke (毛笔墨迹) style.

No splatter/splash blobs — clean handmade Xuan paper, authentic Red/Black/Grey calligraphic
brushstrokes, and brush-written 「矩」.
"""

from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

COLORS = {
    "paper_light": "#F8F4ED",
    "paper": "#F3EEE4",
    "border": "#D1CBBF",
    "ghost": "#E3DED5",
    "black": "#1A1917",       # 焦墨黑 (text, brackets, Ouyang Xun 「矩」)
    "dark_grey": "#45423E",   # 浓墨灰
    "azurite": "#3B7A9E",     # 敦煌石青 (Core Ops)
    "ochre": "#D49B4B",       # 敦煌雌黄 (Classic Nets)
    "red": "#C44536",         # 敦煌朱砂 (Generative & Seal)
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


def make_clean_xuan_paper(w_px: int, h_px: int, seed: int = 13) -> np.ndarray:
    """Clean handmade Xuan paper texture — no splatter dots or splash blobs."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h_px, 0:w_px].astype(np.float32)
    xn = xx / max(w_px - 1, 1)
    yn = yy / max(h_px - 1, 1)

    c_top = np.array([249, 246, 240], dtype=np.float32) / 255.0
    c_bot = np.array([241, 236, 227], dtype=np.float32) / 255.0
    grad = 0.55 * yn + 0.45 * xn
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
    sh, sw = alpha.shape
    body_tail = alpha[:, int(round(sw * 0.16)):]
    core = body_tail[:, :body_tail.shape[1] // 2]
    row_mass = core.mean(axis=1)
    active = np.where(row_mass > 0.04)[0]
    y0, y1 = max(0, active.min() - 4), min(sh, active.max() + 5)
    cropped = body_tail[y0:y1, :]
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
    ov = min(fade_px, a.shape[1] // 2, b.shape[1] // 2)
    if ov <= 1:
        return np.concatenate([a, b], axis=1)
    t = np.linspace(0.0, 1.0, ov, dtype=np.float32)[None, :]
    mid = a[:, -ov:] * (1.0 - t) + b[:, :ov] * t
    return np.concatenate([a[:, :-ov], mid, b[:, ov:]], axis=1)


def tint_stroke(norm_stroke: np.ndarray, target_w_px: int, target_h_px: int, color_hex: str) -> np.ndarray:
    sh, sw = norm_stroke.shape
    scale = target_h_px / float(sh)
    b_start = int(round(sw * 0.25))
    split = int(round(sw * 0.60))
    belly_half = norm_stroke[:, b_start:split]
    belly_sym = _concat_crossfade(belly_half[:, ::-1], belly_half, fade_px=max(8, belly_half.shape[1] // 4))
    tail_r_src = norm_stroke[:, split:]
    tail_l_src = tail_r_src[:, ::-1]

    nat_r = max(2, int(round(tail_r_src.shape[1] * scale * 0.85)))
    nat_l = max(2, int(round(tail_l_src.shape[1] * scale * 0.45)))
    if target_w_px <= nat_l + nat_r + 4:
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
    alpha = _concat_crossfade(_concat_crossfade(a_l, a_b, fade_px=ov), a_r, fade_px=ov)
    if alpha.shape[1] != target_w_px:
        alpha = _resize_alpha(alpha, target_w_px, target_h_px)
    rgb = _hex_to_rgb01(color_hex)
    rgba = np.zeros((alpha.shape[0], alpha.shape[1], 4), dtype=np.float32)
    rgba[:, :, :3] = rgb[None, None, :]
    rgba[:, :, 3] = np.clip(alpha * 0.96, 0.0, 1.0)
    return rgba


def draw_cinnabar_seal(ax, cx: float, cy: float, size: float, char: str = "矩") -> None:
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
    """Clean pure-vector 512x512 Red/Black/Grey matrix-bar emblem on Xuan paper (no splatter)."""
    cols = [
        (2, COLORS["azurite"]),
        (3, COLORS["ochre"]),
        (4, COLORS["red"]),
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

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512" width="512" height="512" role="img" aria-label="juzhen-bench calligraphy logo">
  <defs>
    <linearGradient id="xuanPaper" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#F9F6F0"/>
      <stop offset="100%" stop-color="#EFEAE0"/>
    </linearGradient>
  </defs>

  <rect x="16" y="16" width="480" height="480" rx="106" fill="url(#xuanPaper)" stroke="{COLORS['border']}" stroke-width="5"/>
  <rect x="34" y="34" width="444" height="444" rx="90" fill="none" stroke="{COLORS['border']}" stroke-width="2" stroke-opacity="0.55"/>

  <path d="M {b_lx + b_arm} {b_top} H {b_lx} V {b_bot} H {b_lx + b_arm}"
        fill="none" stroke="{COLORS['black']}" stroke-width="15" stroke-linecap="round" stroke-linejoin="round"/>
  <path d="M {b_rx - b_arm} {b_top} H {b_rx} V {b_bot} H {b_rx - b_arm}"
        fill="none" stroke="{COLORS['black']}" stroke-width="15" stroke-linecap="round" stroke-linejoin="round"/>

  <g>
{chr(10).join(rects)}
  </g>
</svg>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(svg, encoding="utf-8")
    print(f"Saved {out_path}")


def draw_emblem_brush(ax, ox: float, oy: float, size: float, strokes: list[np.ndarray], show_tile: bool = True) -> None:
    """Draw [ 3 horizontal calligraphic ink strokes ] emblem inside matrix brackets on Xuan paper."""
    if show_tile:
        ax.add_patch(FancyBboxPatch(
            (ox, oy), size, size,
            boxstyle=f"round,pad=0.0,rounding_size={size * 0.21}",
            facecolor=COLORS["paper_light"], edgecolor=COLORS["border"],
            linewidth=1.35, zorder=2,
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
    b_lx, b_rx = 88, 424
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

    # Three ascending horizontal calligraphic brushstrokes inside [ ... ]: 石青 / 雌黄 / 朱砂
    rows = [
        (170, 0.56, COLORS["azurite"], strokes[0]),
        (256, 0.78, COLORS["ochre"], strokes[1]),
        (342, 0.98, COLORS["red"], strokes[2]),
    ]
    x_start = px(124)
    max_w = px(394) - x_start
    row_h = size * 0.135

    for cy_svg, frac, col, tmpl in rows:
        w = max_w * frac
        cy = py(cy_svg)
        img = tint_stroke(tmpl, max(40, int(w * 280)), max(20, int(row_h * 280)), col)
        ax.imshow(
            img,
            extent=[x_start, x_start + w, cy - row_h / 2, cy + row_h / 2],
            origin="upper", interpolation="bilinear", zorder=4,
        )


def render_icon_png(out_path: Path, strokes: list[np.ndarray]) -> None:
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

    tex = make_clean_xuan_paper(512, 512, seed=17)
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

    draw_emblem_brush(ax, ox=pad, oy=pad, size=size, strokes=strokes, show_tile=False)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=128, transparent=True)
    plt.close(fig)
    print(f"Saved {out_path}")


def render_banner_png(out_path: Path, strokes: list[np.ndarray], ju_alpha: np.ndarray) -> None:
    font_title = _pick_font(["IBM Plex Serif", "Inter Display", "Inter"], "DejaVu Serif")
    font_mono = _pick_font(["IBM Plex Mono", "JetBrains Mono", "SF Mono"], "DejaVu Sans Mono")

    fig_w, fig_h = 8.45, 2.22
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

    tex = make_clean_xuan_paper(int(fig_w * 160), int(fig_h * 160), seed=31)
    im = ax.imshow(tex, extent=[margin, margin + card_w, margin, margin + card_h], origin="upper", zorder=1.2)
    im.set_clip_path(card_clip)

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

    # Left square calligraphic brush-matrix emblem
    emblem_size = 1.38
    emblem_x = 0.42
    emblem_y = (fig_h - emblem_size) / 2.0
    draw_emblem_brush(ax, ox=emblem_x, oy=emblem_y, size=emblem_size, strokes=strokes, show_tile=True)

    # Wordmark: juzhen-bench
    tx = emblem_x + emblem_size + 0.36
    ax.text(
        tx, fig_h * 0.60, "juzhen-bench",
        color=COLORS["black"], fontsize=38.0, fontweight="semibold",
        family=font_title, va="center", ha="left", zorder=4,
    )

    # Subtitle
    ax.text(
        tx + 0.03, fig_h * 0.30,
        "CROSS-PLATFORM ML BENCHMARK  ·  CPU · CUDA · ROCM · METAL",
        color=COLORS["dark_grey"], fontsize=9.0, fontweight="medium",
        family=font_mono, va="center", ha="left", zorder=4,
    )

    # Brush calligraphy 「矩」 + small red chop seal on the right
    ju_h = 0.96
    ju_w = ju_h * (ju_alpha.shape[1] / float(ju_alpha.shape[0]))
    ju_cx = fig_w - 1.05
    ju_cy = fig_h * 0.54
    ju_rgba = np.zeros((ju_alpha.shape[0], ju_alpha.shape[1], 4), dtype=np.float32)
    ju_rgba[:, :, :3] = _hex_to_rgb01(COLORS["black"])[None, None, :]
    ju_rgba[:, :, 3] = ju_alpha * 0.90
    ax.imshow(
        ju_rgba,
        extent=[ju_cx - ju_w / 2, ju_cx + ju_w / 2, ju_cy - ju_h / 2, ju_cy + ju_h / 2],
        origin="upper", interpolation="bilinear", zorder=4,
    )
    draw_cinnabar_seal(ax, cx=ju_cx + ju_w / 2 + 0.14, cy=ju_cy - ju_h / 2 + 0.16, size=0.22, char="矩")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, transparent=True)
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    repo = Path(__file__).resolve().parent.parent
    brush_dir = repo / "assets" / "brushes"
    strokes = [
        _normalize_stroke_template(
            np.asarray(Image.open(brush_dir / f"stroke_{i}.png").convert("RGBA"), dtype=np.float32)[:, :, 3] / 255.0
        )
        for i in range(3)
    ]
    ju_alpha = np.asarray(Image.open(brush_dir / "calligraphy_ju.png").convert("RGBA"), dtype=np.float32)[:, :, 3] / 255.0

    write_icon_svg(repo / "assets" / "icon.svg")
    render_icon_png(repo / "assets" / "icon.png", strokes)
    render_banner_png(repo / "assets" / "logo.png", strokes, ju_alpha)
