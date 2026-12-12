#!/usr/bin/env python3
"""
Generate publication-grade research figures (SVG + high-DPI PNG) for the
NoPE-Tree / H-SSA paper using pure Python SVG generation + macOS QuickLook/PIL
rasterization (zero matplotlib / pip dependencies).

Data sources:
  - /Users/hareshk/dev/myllm/hssa/PAPER_LOG.md
  - /Users/hareshk/dev/myllm/hssa/results/train_metrics.json

Outputs in /Users/hareshk/dev/myllm/hssa/paper/figures/:
  1. fig1_scaling.{svg,png}
  2. fig2_vram_ablation.{svg,png}
  3. fig3_training_curve.{svg,png}
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import tempfile
from pathlib import Path
from typing import List, Tuple
from xml.sax.saxutils import escape

from PIL import Image

BASE_DIR = Path(__file__).resolve().parents[1]
METRICS_PATH = BASE_DIR / "results" / "train_metrics.json"
OUT_DIR = BASE_DIR / "paper" / "figures"

# Colorblind-safe NeurIPS/ICML palette
BLUE = "#1f77b4"
RED = "#d62728"
GREEN = "#2ca02c"
ORANGE = "#ff7f0e"
DARK = "#1a1a1a"
MID = "#4a4a4a"
LIGHT_GRID = "#e5e7eb"
BORDER = "#cccccc"
FONT = "Helvetica Neue, Helvetica, Arial, sans-serif"


def svg_header(vb_w: int, vb_h: int, render_w: int = 760) -> List[str]:
    render_h = render_w * vb_h / vb_w
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{render_w}" height="{render_h:.2f}" '
        f'viewBox="0 0 {vb_w} {vb_h}">',
        f'  <rect x="0" y="0" width="{vb_w}" height="{vb_h}" fill="#ffffff"/>',
        "  <defs>",
        '    <marker id="arrow-up-red" viewBox="0 0 10 10" refX="5" refY="5" '
        'markerWidth="6" markerHeight="6" orient="auto-start-reverse">',
        f'      <path d="M 1 8 L 5 1 L 9 8 z" fill="{DARK}"/>',
        "    </marker>",
        '    <marker id="arrow-head" viewBox="0 0 10 10" refX="8" refY="5" '
        'markerWidth="6" markerHeight="6" orient="auto-start-reverse">',
        f'      <path d="M 1 1 L 9 5 L 1 9 z" fill="{DARK}"/>',
        "    </marker>",
        "  </defs>",
    ]


def svg_footer() -> List[str]:
    return ["</svg>"]


def svg_text(
    x: float,
    y: float,
    text: str,
    size: float = 12,
    weight: str = "normal",
    fill: str = DARK,
    anchor: str = "middle",
    rotate: float | None = None,
    style: str = "normal",
) -> str:
    rot = f' transform="rotate({rotate:.1f} {x:.2f} {y:.2f})"' if rotate is not None else ""
    return (
        f'  <text x="{x:.2f}" y="{y:.2f}" text-anchor="{anchor}" '
        f'font-family="{FONT}" font-size="{size}" font-weight="{weight}" '
        f'font-style="{style}" fill="{fill}"{rot}>{escape(text)}</text>'
    )


def svg_line(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    stroke: str = DARK,
    width: float = 1.2,
    dash: str | None = None,
    opacity: float = 1.0,
) -> str:
    d = f' stroke-dasharray="{dash}"' if dash else ""
    op = f' stroke-opacity="{opacity:.2f}"' if opacity < 1.0 else ""
    return (
        f'  <line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
        f'stroke="{stroke}" stroke-width="{width}"{d}{op}/>'
    )


def svg_polyline(
    pts: List[Tuple[float, float]],
    stroke: str,
    width: float = 2.2,
    dash: str | None = None,
    opacity: float = 1.0,
) -> str:
    pt_str = " ".join(f"{x:.2f},{y:.2f}" for x, y in pts)
    d = f' stroke-dasharray="{dash}"' if dash else ""
    op = f' stroke-opacity="{opacity:.2f}"' if opacity < 1.0 else ""
    return (
        f'  <polyline fill="none" stroke="{stroke}" stroke-width="{width}" '
        f'stroke-linejoin="round" stroke-linecap="round"{d}{op} points="{pt_str}"/>'
    )


def svg_rect(
    x: float,
    y: float,
    w: float,
    h: float,
    fill: str,
    stroke: str = "none",
    stroke_width: float = 0.0,
    rx: float = 0.0,
    opacity: float = 1.0,
) -> str:
    op = f' fill-opacity="{opacity:.2f}"' if opacity < 1.0 else ""
    sw = f' stroke-width="{stroke_width}"' if stroke != "none" else ""
    r = f' rx="{rx}"' if rx > 0 else ""
    return (
        f'  <rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" '
        f'fill="{fill}" stroke="{stroke}"{sw}{r}{op}/>'
    )


def svg_circle(
    cx: float,
    cy: float,
    r: float,
    fill: str,
    stroke: str = "#ffffff",
    stroke_width: float = 1.4,
) -> str:
    return (
        f'  <circle cx="{cx:.2f}" cy="{cy:.2f}" r="{r:.2f}" '
        f'fill="{fill}" stroke="{stroke}" stroke-width="{stroke_width}"/>'
    )


def svg_square(
    cx: float,
    cy: float,
    half: float,
    fill: str,
    stroke: str = "#ffffff",
    stroke_width: float = 1.4,
) -> str:
    return (
        f'  <rect x="{cx - half:.2f}" y="{cy - half:.2f}" '
        f'width="{2 * half:.2f}" height="{2 * half:.2f}" '
        f'fill="{fill}" stroke="{stroke}" stroke-width="{stroke_width}"/>'
    )


def render_svg_to_png(
    svg_path: Path, png_path: Path, vb_w: int, vb_h: int, target_px: int = 2400
) -> None:
    """Rasterize SVG to high-DPI PNG via macOS qlmanage and crop to exact aspect ratio."""
    with tempfile.TemporaryDirectory() as tmpdir:
        cmd = ["qlmanage", "-t", "-s", str(target_px), "-o", tmpdir, str(svg_path)]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        raw_png = Path(tmpdir) / f"{svg_path.name}.png"
        if not raw_png.exists():
            raise RuntimeError(f"qlmanage did not produce {raw_png}: {res.stderr}")
        im = Image.open(raw_png).convert("RGBA")
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.split()[3])
        # qlmanage renders render_w=760 into full width target_px and pads bottom with white
        crop_h = min(bg.size[1], int(round(bg.size[0] * vb_h / vb_w)))
        bg = bg.crop((0, 0, bg.size[0], crop_h))
        bg.save(png_path, format="PNG", dpi=(300, 300), optimize=True)


# ---------------------------------------------------------------------------
# Figure 1: Log-Log Single-Layer Prefill Latency Scaling (8K -> 1M)
# ---------------------------------------------------------------------------
def build_fig1_scaling() -> str:
    W, H = 760, 480
    ml, mr, mt, mb = 84, 38, 56, 68
    pw, ph = W - ml - mr, H - mt - mb

    seq_lens = [8192, 32768, 65536, 131072, 262144, 524288, 1048576]
    seq_labels = ["8K", "32K", "64K", "128K", "256K", "512K", "1M"]

    dense_meas_x = [8192, 32768, 65536, 131072, 262144]
    dense_meas_y = [0.90, 12.03, 56.58, 245.58, 972.27]
    dense_ext_x = [262144, 524288, 1048576]
    dense_ext_y = [972.27, 3890.0, 15560.0]

    tree_x = seq_lens
    tree_y = [2.62, 10.52, 21.70, 46.74, 101.56, 202.48, 413.69]

    x_min, x_max = math.log2(6000), math.log2(1450000)
    y_min, y_max = math.log10(0.5), math.log10(32000)

    def sx(v: float) -> float:
        return ml + (math.log2(v) - x_min) / (x_max - x_min) * pw

    def sy(v: float) -> float:
        return mt + (1.0 - (math.log10(v) - y_min) / (y_max - y_min)) * ph

    out = svg_header(W, H)

    # Title & subtitle
    out.append(
        svg_text(
            ml + pw / 2,
            26,
            "Single-Layer Prefill Latency Scaling (NVIDIA H100 80GB, BF16)",
            size=15,
            weight="bold",
        )
    )
    out.append(
        svg_text(
            ml + pw / 2,
            44,
            "Qwen3.5-4B Geometry (H_q = 16, H_kv = 4, D = 256) — Historical 32-block sparse benchmark",
            size=11,
            fill=MID,
        )
    )

    # Horizontal gridlines (powers of 10 + subtle half-decade ticks)
    y_ticks = [1, 10, 100, 1000, 10000]
    y_tick_labels = ["1", "10", "100", "1,000", "10,000"]
    for yv, ylab in zip(y_ticks, y_tick_labels):
        yy = sy(yv)
        out.append(svg_line(ml, yy, ml + pw, yy, stroke=LIGHT_GRID, width=0.9))
        out.append(svg_line(ml - 5, yy, ml, yy, stroke=DARK, width=1.1))
        out.append(svg_text(ml - 10, yy + 4, ylab, size=11, fill=MID, anchor="end"))

    # Vertical gridlines at each benchmark sequence length
    for xv, xlab in zip(seq_lens, seq_labels):
        xx = sx(xv)
        out.append(svg_line(xx, mt, xx, mt + ph, stroke=LIGHT_GRID, width=0.9))
        out.append(svg_line(xx, mt + ph, xx, mt + ph + 5, stroke=DARK, width=1.1))
        out.append(svg_text(xx, mt + ph + 21, xlab, size=11, fill=MID, anchor="middle"))

    # Crossover annotation (~28K tokens)
    cross_x_val = 28096.0
    cross_y_val = 9.0
    cx_px, cy_px = sx(cross_x_val), sy(cross_y_val)
    out.append(svg_line(cx_px, cy_px, cx_px, mt + ph, stroke="#888888", width=1.1, dash="4,3"))
    out.append(svg_circle(cx_px, cy_px, 5.5, fill="#ffffff", stroke=DARK, stroke_width=1.6))
    # Callout box for crossover
    out.append(svg_line(cx_px + 5, cy_px + 5, cx_px + 34, cy_px + 30, stroke=MID, width=1.0))
    out.append(svg_rect(cx_px + 34, cy_px + 20, 118, 24, fill="#ffffff", stroke=BORDER, stroke_width=0.9, rx=4, opacity=0.95))
    out.append(svg_text(cx_px + 93, cy_px + 36, "Crossover (~28K)", size=10.5, weight="bold", fill=DARK))

    # Plot Dense SDPA extrapolated dashed line
    dense_ext_pts = [(sx(x), sy(y)) for x, y in zip(dense_ext_x, dense_ext_y)]
    out.append(svg_polyline(dense_ext_pts, stroke=RED, width=2.3, dash="6,4"))

    # Plot Dense SDPA measured solid line
    dense_meas_pts = [(sx(x), sy(y)) for x, y in zip(dense_meas_x, dense_meas_y)]
    out.append(svg_polyline(dense_meas_pts, stroke=RED, width=2.5))

    # Plot NoPE-Tree Triton solid line
    tree_pts = [(sx(x), sy(y)) for x, y in zip(tree_x, tree_y)]
    out.append(svg_polyline(tree_pts, stroke=BLUE, width=2.6))

    # Markers for Dense SDPA (measured: filled squares; extrapolated: hollow squares)
    for x, y in zip(dense_meas_x, dense_meas_y):
        out.append(svg_square(sx(x), sy(y), 4.2, fill=RED, stroke="#ffffff", stroke_width=1.3))
    for x, y in zip(dense_ext_x[1:], dense_ext_y[1:]):
        out.append(svg_square(sx(x), sy(y), 4.2, fill="#ffffff", stroke=RED, stroke_width=2.0))

    # Markers for NoPE-Tree Triton (filled circles)
    for x, y in zip(tree_x, tree_y):
        out.append(svg_circle(sx(x), sy(y), 4.5, fill=BLUE, stroke="#ffffff", stroke_width=1.4))

    # Data value labels for key points (1M & 256K)
    out.append(svg_text(sx(1048576) - 10, sy(15560) - 10, "~15,560 ms (est.)", size=10, weight="bold", fill=RED, anchor="end"))
    out.append(svg_text(sx(1048576) + 4, sy(413.69) + 21, "413.7 ms", size=10.5, weight="bold", fill=BLUE, anchor="end"))
    out.append(svg_text(sx(262144) - 8, sy(972.27) - 9, "972.3 ms", size=9.5, fill=RED, anchor="end"))
    out.append(svg_text(sx(262144) + 8, sy(101.56) + 15, "101.6 ms", size=9.5, fill=BLUE, anchor="start"))

    # 37.6x speedup double-headed vertical arrow at 1M
    x1m = sx(1048576)
    y_top = sy(15560) + 10
    y_bot = sy(413.69) - 10
    out.append(
        f'  <line x1="{x1m:.2f}" y1="{y_top:.2f}" x2="{x1m:.2f}" y2="{y_bot:.2f}" '
        f'stroke="{DARK}" stroke-width="1.5" marker-start="url(#arrow-head)" marker-end="url(#arrow-head)"/>'
    )
    # Place badge cleanly in open space below the 512K red line and above the 1M blue line
    ymid = sy(1550.0)
    out.append(svg_rect(x1m - 124, ymid - 16, 114, 32, fill="#f0f7ff", stroke=BLUE, stroke_width=1.3, rx=5))
    out.append(svg_text(x1m - 67, ymid - 1, "37.6× projected", size=11.5, weight="bold", fill=BLUE))
    out.append(svg_text(x1m - 67, ymid + 12, "at 1M tokens", size=9.5, fill=MID))

    # Axes spines (left & bottom only)
    out.append(svg_line(ml, mt, ml, mt + ph, stroke=DARK, width=1.4))
    out.append(svg_line(ml, mt + ph, ml + pw, mt + ph, stroke=DARK, width=1.4))

    # Axis titles
    out.append(svg_text(ml + pw / 2, H - 16, "Sequence Length (tokens, log scale)", size=12.5, weight="bold"))
    out.append(svg_text(22, mt + ph / 2, "Single-Layer Prefill Latency (ms, log scale)", size=12.5, weight="bold", rotate=-90))

    # Legend (top-left inside plot)
    lx, ly, lw, lh = ml + 16, mt + 12, 260, 74
    out.append(svg_rect(lx, ly, lw, lh, fill="#ffffff", stroke=BORDER, stroke_width=1.0, rx=5, opacity=0.94))

    # Legend item 1: Dense SDPA measured
    out.append(svg_line(lx + 12, ly + 18, lx + 38, ly + 18, stroke=RED, width=2.4))
    out.append(svg_square(lx + 25, ly + 18, 3.8, fill=RED, stroke="#ffffff", stroke_width=1.0))
    out.append(svg_text(lx + 46, ly + 22, "Dense SDPA (Measured, ≤256K)", size=10.5, fill=DARK, anchor="start"))

    # Legend item 2: Dense SDPA extrapolated
    out.append(svg_line(lx + 12, ly + 39, lx + 38, ly + 39, stroke=RED, width=2.2, dash="5,3"))
    out.append(svg_square(lx + 25, ly + 39, 3.8, fill="#ffffff", stroke=RED, stroke_width=1.8))
    out.append(svg_text(lx + 46, ly + 43, "Dense SDPA (O(N²) Extrapolation)", size=10.5, fill=DARK, anchor="start"))

    # Legend item 3: NoPE-Tree Triton
    out.append(svg_line(lx + 12, ly + 60, lx + 38, ly + 60, stroke=BLUE, width=2.5))
    out.append(svg_circle(lx + 25, ly + 60, 4.0, fill=BLUE, stroke="#ffffff", stroke_width=1.1))
    out.append(svg_text(lx + 46, ly + 64, "Triton sparse (32 blocks)", size=10.5, weight="bold", fill=DARK, anchor="start"))

    out.extend(svg_footer())
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Figure 2: Two-Panel 4M Ablation + Peak GPU VRAM Comparison
# ---------------------------------------------------------------------------
def build_fig2_vram_ablation() -> str:
    W, H = 980, 440
    mt, mb = 64, 82
    ph = H - mt - mb

    # Left panel geometry
    l_ml, l_pw = 68, 396
    # Right panel geometry
    r_ml, r_pw = 556, 396

    out = svg_header(W, H)

    # ===== LEFT PANEL (a): 4M Multi-Needle Recall Ablation =====
    out.append(
        svg_text(
            l_ml + l_pw / 2,
            26,
            "(a) 4,000,000-Token 2×2 Router Ablation",
            size=13.5,
            weight="bold",
        )
    )
    out.append(
        svg_text(
            l_ml + l_pw / 2,
            44,
            "Zero-Shot Qwen3.5-4B (3 Needles @ 15% / 50% / 85%, FP8 KV)",
            size=10.5,
            fill=MID,
        )
    )

    def l_sy(v: float) -> float:
        return mt + (1.0 - v / 115.0) * ph

    for yv in [0, 25, 50, 75, 100]:
        yy = l_sy(yv)
        out.append(svg_line(l_ml, yy, l_ml + l_pw, yy, stroke=LIGHT_GRID, width=0.9))
        out.append(svg_line(l_ml - 5, yy, l_ml, yy, stroke=DARK, width=1.1))
        out.append(svg_text(l_ml - 10, yy + 4, f"{yv}%", size=10.5, fill=MID, anchor="end"))

    bars_a = [
        ("4-Lvl", "+ RoPE", "(262K/node)", 0.0, "0% (0/3)", RED),
        ("4-Lvl", "+ NoPE", "(262K/node)", 0.0, "0% (0/3)", RED),
        ("2-Lvl", "+ RoPE", "(1K/node)", 0.0, "0% (0/3)", RED),
        ("2-Lvl", "+ NoPE (Ours)", "(1K/node)", 100.0, "100% (3/3)", GREEN),
    ]
    n_a = len(bars_a)
    slot_a = l_pw / n_a
    bar_w_a = 54.0
    base_y = l_sy(0)

    for i, (lbl1, lbl2, sub, val, vtxt, col) in enumerate(bars_a):
        cx = l_ml + (i + 0.5) * slot_a
        bx = cx - bar_w_a / 2
        if val > 0:
            by = l_sy(val)
            bh = base_y - by
            out.append(svg_rect(bx, by, bar_w_a, bh, fill=col, stroke=DARK, stroke_width=0.9, rx=3))
            out.append(svg_text(cx, by - 9, vtxt, size=10.8, weight="bold", fill=col))
        else:
            # Thin visible stub at baseline for 0% failure bars
            out.append(svg_rect(bx, base_y - 3, bar_w_a, 3, fill=col, stroke="none", rx=1))
            out.append(svg_text(cx, base_y - 12, vtxt, size=10.2, weight="bold", fill=col))
        out.append(svg_text(cx, base_y + 19, lbl1, size=10.2, weight="bold" if val > 0 else "normal", fill=DARK))
        out.append(svg_text(cx, base_y + 33, lbl2, size=9.8, weight="bold" if val > 0 else "normal", fill=DARK))
        out.append(svg_text(cx, base_y + 47, sub, size=8.8, fill=MID))

    out.append(svg_line(l_ml, mt, l_ml, base_y, stroke=DARK, width=1.4))
    out.append(svg_line(l_ml, base_y, l_ml + l_pw, base_y, stroke=DARK, width=1.4))
    out.append(svg_text(22, mt + ph / 2, "Multi-Needle Recall (%)", size=12, weight="bold", rotate=-90))

    # ===== RIGHT PANEL (b): Peak GPU VRAM at 3M-4M Context =====
    out.append(
        svg_text(
            r_ml + r_pw / 2,
            26,
            "(b) Peak GPU VRAM at 3M–4M Context",
            size=13.5,
            weight="bold",
        )
    )
    out.append(
        svg_text(
            r_ml + r_pw / 2,
            44,
            "GPU-Resident FP8 KV vs. CPU-Offloaded NoPE-Tree (Live Serving)",
            size=10.5,
            fill=MID,
        )
    )

    def r_sy(v: float) -> float:
        return mt + (1.0 - v / 100.0) * ph

    for yv in [0, 20, 40, 60, 80, 100]:
        yy = r_sy(yv)
        out.append(svg_line(r_ml, yy, r_ml + r_pw, yy, stroke=LIGHT_GRID, width=0.9))
        out.append(svg_line(r_ml - 5, yy, r_ml, yy, stroke=DARK, width=1.1))
        out.append(svg_text(r_ml - 10, yy + 4, f"{yv}", size=10.5, fill=MID, anchor="end"))

    bars_b = [
        ("GPU-Resident", "FP8 KV (H200)", "@ 4M tokens", 83.0, "83.0 GB", RED),
        ("CPU-Offloaded", "NoPE-Tree (L40S)", "@ 3M tokens", 14.6, "14.6 GB", BLUE),
        ("CPU-Offloaded", "NoPE-Tree (L40S)", "@ 4M tokens", 15.2, "15.2 GB", BLUE),
    ]
    n_b = len(bars_b)
    slot_b = r_pw / n_b
    bar_w_b = 72.0
    r_base_y = r_sy(0)

    for i, (lbl1, lbl2, sub, val, vtxt, col) in enumerate(bars_b):
        cx = r_ml + (i + 0.5) * slot_b
        bx = cx - bar_w_b / 2
        by = r_sy(val)
        bh = r_base_y - by
        out.append(svg_rect(bx, by, bar_w_b, bh, fill=col, stroke=DARK, stroke_width=0.9, rx=3))
        out.append(svg_text(cx, by - 9, vtxt, size=11.5, weight="bold", fill=col))
        out.append(svg_text(cx, r_base_y + 19, lbl1, size=10.2, weight="bold" if col == BLUE else "normal", fill=DARK))
        out.append(svg_text(cx, r_base_y + 33, lbl2, size=10.2, weight="bold" if col == BLUE else "normal", fill=DARK))
        out.append(svg_text(cx, r_base_y + 47, sub, size=9.2, fill=MID))

    # Horizontal dashed hardware limit lines
    y80 = r_sy(80.0)
    out.append(svg_line(r_ml, y80, r_ml + r_pw, y80, stroke="#555555", width=1.4, dash="6,4"))
    out.append(svg_rect(r_ml + r_pw - 134, y80 - 20, 130, 17, fill="#ffffff", stroke="none", opacity=0.88))
    out.append(svg_text(r_ml + r_pw - 6, y80 - 7, "80 GB H100 Limit", size=10, weight="bold", fill="#444444", anchor="end"))

    y48 = r_sy(48.0)
    out.append(svg_line(r_ml, y48, r_ml + r_pw, y48, stroke=GREEN, width=1.5, dash="6,4"))
    out.append(svg_rect(r_ml + r_pw - 134, y48 - 20, 130, 17, fill="#ffffff", stroke="none", opacity=0.88))
    out.append(svg_text(r_ml + r_pw - 6, y48 - 7, "48 GB L40S Limit", size=10, weight="bold", fill=GREEN, anchor="end"))

    # Reduction callout badge above CPU-offloaded bars
    mid_blue_x = r_ml + 2.0 * slot_b
    out.append(svg_rect(mid_blue_x - 84, r_sy(36.0), 168, 30, fill="#f0f7ff", stroke=BLUE, stroke_width=1.2, rx=5))
    out.append(svg_text(mid_blue_x, r_sy(36.0) + 13, "5.5×–5.7× VRAM Reduction", size=10.5, weight="bold", fill=BLUE))
    out.append(svg_text(mid_blue_x, r_sy(36.0) + 25, "32.8 GB free on single L40S", size=9.2, fill=MID))

    out.append(svg_line(r_ml, mt, r_ml, r_base_y, stroke=DARK, width=1.4))
    out.append(svg_line(r_ml, r_base_y, r_ml + r_pw, r_base_y, stroke=DARK, width=1.4))
    out.append(svg_text(r_ml - 48, mt + ph / 2, "Peak GPU VRAM (GB)", size=12, weight="bold", rotate=-90))

    out.extend(svg_footer())
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Figure 3: Staged Long-Context Uptraining Loss Curve (from train_metrics.json)
# ---------------------------------------------------------------------------
def build_fig3_training_curve() -> str:
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    # Extract actual per-step records from train_metrics.json
    # In train_metrics.json: steps 1..40 are cpt_64k, steps 41..70 are cpt_128k.
    # Preceding stages from PAPER_LOG.md Section 4.4:
    #   Stage 1 (KL 16K):  20 steps, KL 0.484 -> 0.212 (endpoints logged)
    #   Stage 2 (CPT 32K): 60 steps, CE 1.0166 -> 0.0638 (endpoints logged)
    #   Stage 3 (CPT 64K): 40 steps, global steps 81..120 (full per-step JSON)
    #   Stage 4 (CPT 128K): 30 steps, global steps 121..150 (full per-step JSON)
    s3_steps, s3_losses = [], []
    s4_steps, s4_losses = [], []
    for row in metrics:
        stage = row["stage"]
        step = int(row["step"])
        loss = float(row["loss"])
        if stage == "cpt_64k":
            s3_steps.append(80 + step)
            s3_losses.append(loss)
        elif stage == "cpt_128k":
            s4_steps.append(80 + step)
            s4_losses.append(loss)

    all_logged_steps = s3_steps + s4_steps
    all_logged_losses = s3_losses + s4_losses

    # 5-step centered/trailing moving average on logged per-step losses
    ma_steps, ma_losses = [], []
    win = 5
    for idx in range(len(all_logged_losses)):
        lo = max(0, idx - win + 1)
        chunk = all_logged_losses[lo : idx + 1]
        ma_steps.append(all_logged_steps[idx])
        ma_losses.append(sum(chunk) / len(chunk))

    W, H = 840, 460
    ml, mr, mt, mb = 78, 30, 62, 66
    pw, ph = W - ml - mr, H - mt - mb

    x_min, x_max = 0.0, 152.0
    y_min, y_max = math.log10(0.015), math.log10(1.8)

    def sx(v: float) -> float:
        return ml + (v - x_min) / (x_max - x_min) * pw

    def sy(v: float) -> float:
        return mt + (1.0 - (math.log10(v) - y_min) / (y_max - y_min)) * ph

    out = svg_header(W, H)

    # Title & subtitle
    out.append(
        svg_text(
            ml + pw / 2,
            26,
            "Staged Long-Context Uptraining Loss Trajectory (Single H200, 6.98% Params)",
            size=14.5,
            weight="bold",
        )
    )
    out.append(
        svg_text(
            ml + pw / 2,
            44,
            "KL 16K → CPT 32K → CPT 64K → CPT 128K (Per-Step Logged Loss for 64K/128K from train_metrics.json)",
            size=10.5,
            fill=MID,
        )
    )

    # Vertical shaded bands for the 4 training stages
    stages = [
        (0, 20, "Stage 1\nKL 16K", "#e8f5e9", GREEN),
        (20, 80, "Stage 2\nCPT 32K", "#fff3e0", "#b26a00"),
        (80, 120, "Stage 3\nCPT 64K", "#e3f2fd", BLUE),
        (120, 150, "Stage 4\nCPT 128K", "#f3e5f5", "#6a1b9a"),
    ]
    for x0, x1, label, bg_col, txt_col in stages:
        px0, px1 = sx(x0), sx(x1)
        out.append(svg_rect(px0, mt, px1 - px0, ph, fill=bg_col, opacity=0.45))
        if x0 > 0:
            out.append(svg_line(px0, mt, px0, mt + ph, stroke="#aaaaaa", width=1.0, dash="4,3"))
        lines = label.split("\n")
        cx = (px0 + px1) / 2.0
        out.append(svg_text(cx, mt + 16, lines[0], size=9.5, weight="bold", fill=txt_col))
        out.append(svg_text(cx, mt + 29, lines[1], size=10.5, weight="bold", fill=txt_col))

    # Horizontal gridlines (log scale)
    y_ticks = [0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
    for yv in y_ticks:
        yy = sy(yv)
        out.append(svg_line(ml, yy, ml + pw, yy, stroke=LIGHT_GRID, width=0.9))
        out.append(svg_line(ml - 5, yy, ml, yy, stroke=DARK, width=1.1))
        lbl = f"{yv:.2f}" if yv < 0.1 else f"{yv:.1f}"
        out.append(svg_text(ml - 10, yy + 4, lbl, size=10.5, fill=MID, anchor="end"))

    # X-axis ticks
    for xv in [0, 20, 40, 60, 80, 100, 120, 140, 150]:
        xx = sx(xv)
        out.append(svg_line(xx, mt + ph, xx, mt + ph + 5, stroke=DARK, width=1.1))
        out.append(svg_text(xx, mt + ph + 20, str(xv), size=10.5, fill=MID))

    # Stage 1: KL 16K verified endpoints (0.484 -> 0.212)
    s1_pts = [(sx(1), sy(0.484)), (sx(20), sy(0.212))]
    out.append(svg_polyline(s1_pts, stroke=GREEN, width=2.2, dash="5,3"))
    for (px, py) in s1_pts:
        out.append(svg_square(px, py, 4.0, fill=GREEN, stroke="#ffffff", stroke_width=1.2))
    out.append(svg_text(sx(1) + 4, sy(0.484) - 9, "0.484", size=9.5, weight="bold", fill=GREEN, anchor="start"))
    out.append(svg_text(sx(20) - 2, sy(0.212) + 15, "0.212", size=9.5, weight="bold", fill=GREEN, anchor="end"))

    # Stage 2: CPT 32K verified endpoints (1.0166 -> 0.0638)
    s2_pts = [(sx(21), sy(1.0166)), (sx(80), sy(0.0638))]
    out.append(svg_polyline(s2_pts, stroke=RED, width=2.2, dash="5,3"))
    for (px, py) in s2_pts:
        out.append(svg_square(px, py, 4.0, fill=RED, stroke="#ffffff", stroke_width=1.2))
    out.append(svg_text(sx(21) + 6, sy(1.0166) - 6, "1.017", size=9.5, weight="bold", fill=RED, anchor="start"))
    out.append(svg_text(sx(80) - 6, sy(0.0638) + 15, "0.064", size=9.5, weight="bold", fill=RED, anchor="end"))

    # Stages 3 & 4: Actual per-step raw loss from train_metrics.json
    raw_pts = [(sx(x), sy(y)) for x, y in zip(all_logged_steps, all_logged_losses)]
    out.append(svg_polyline(raw_pts, stroke=BLUE, width=1.1, opacity=0.45))
    for px, py in raw_pts:
        out.append(svg_circle(px, py, 2.3, fill=BLUE, stroke="#ffffff", stroke_width=0.5))

    # Stages 3 & 4: 5-step moving average (solid bold curve)
    ma_pts = [(sx(x), sy(y)) for x, y in zip(ma_steps, ma_losses)]
    out.append(svg_polyline(ma_pts, stroke=BLUE, width=2.6))

    # Annotate Stage 3 & Stage 4 final losses cleanly below all data points
    out.append(svg_text(sx(s3_steps[-1]) - 4, sy(0.018), f"end: {s3_losses[-1]:.3f}", size=9.2, weight="bold", fill=BLUE, anchor="end"))
    out.append(svg_text(sx(s4_steps[-1]), sy(0.018), f"end: {s4_losses[-1]:.3f}", size=9.2, weight="bold", fill=BLUE, anchor="end"))

    # Axes spines
    out.append(svg_line(ml, mt, ml, mt + ph, stroke=DARK, width=1.4))
    out.append(svg_line(ml, mt + ph, ml + pw, mt + ph, stroke=DARK, width=1.4))

    # Axis titles
    out.append(svg_text(ml + pw / 2, H - 16, "Global Training Step", size=12.5, weight="bold"))
    out.append(svg_text(22, mt + ph / 2, "Training Objective / Loss (log scale)", size=12.5, weight="bold", rotate=-90))

    # Legend (top-right inside plot, below stage headers)
    lw, lh = 266, 90
    lx, ly = ml + pw - lw - 10, mt + 38
    out.append(svg_rect(lx, ly, lw, lh, fill="#ffffff", stroke=BORDER, stroke_width=1.0, rx=5, opacity=0.95))

    # Item 1: KL 16K endpoints
    out.append(svg_line(lx + 12, ly + 17, lx + 38, ly + 17, stroke=GREEN, width=2.2, dash="5,3"))
    out.append(svg_square(lx + 25, ly + 17, 3.6, fill=GREEN, stroke="#ffffff", stroke_width=1.0))
    out.append(svg_text(lx + 46, ly + 21, "KL 16K Divergence (start → end)", size=10, fill=DARK, anchor="start"))

    # Item 2: CPT 32K endpoints
    out.append(svg_line(lx + 12, ly + 37, lx + 38, ly + 37, stroke=RED, width=2.2, dash="5,3"))
    out.append(svg_square(lx + 25, ly + 37, 3.6, fill=RED, stroke="#ffffff", stroke_width=1.0))
    out.append(svg_text(lx + 46, ly + 41, "CPT 32K CE Loss (start → end)", size=10, fill=DARK, anchor="start"))

    # Item 3: Raw per-step loss (64K/128K)
    out.append(svg_line(lx + 12, ly + 57, lx + 38, ly + 57, stroke=BLUE, width=1.2, opacity=0.55))
    out.append(svg_circle(lx + 25, ly + 57, 2.5, fill=BLUE, stroke="#ffffff", stroke_width=0.5))
    out.append(svg_text(lx + 46, ly + 61, "CPT 64K / 128K Raw Step Loss (JSON)", size=10, fill=DARK, anchor="start"))

    # Item 4: 5-step moving average
    out.append(svg_line(lx + 12, ly + 77, lx + 38, ly + 77, stroke=BLUE, width=2.6))
    out.append(svg_text(lx + 46, ly + 81, "5-Step Moving Average (64K / 128K)", size=10, weight="bold", fill=DARK, anchor="start"))

    out.extend(svg_footer())
    return "\n".join(out)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    figures = [
        ("fig1_scaling", build_fig1_scaling(), 760, 480),
        ("fig2_vram_ablation", build_fig2_vram_ablation(), 980, 440),
        ("fig3_training_curve", build_fig3_training_curve(), 840, 460),
    ]

    for stem, svg_content, vb_w, vb_h in figures:
        svg_path = OUT_DIR / f"{stem}.svg"
        png_path = OUT_DIR / f"{stem}.png"
        svg_path.write_text(svg_content, encoding="utf-8")
        render_svg_to_png(svg_path, png_path, vb_w, vb_h, target_px=2400)
        im = Image.open(png_path)
        print(
            f"[OK] {stem}: SVG={svg_path.stat().st_size:,} B | "
            f"PNG={png_path.stat().st_size:,} B ({im.size[0]}x{im.size[1]} px)"
        )


if __name__ == "__main__":
    main()
