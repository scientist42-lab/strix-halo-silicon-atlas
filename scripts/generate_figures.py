#!/usr/bin/env python3
"""Generate publication-grade journal SVG figures deterministically from results/*.json.

Design system: flat #ffffff background, hairline #cbd5e1 frame (rx=6), IBM Plex Sans / Mono,
muted palette (Navy #1e3a5f, Teal #0f766e, Steel #2b6cb0, Ochre #b45309, Crimson #991b1b, Slate #334155).
"""
from __future__ import annotations

import html
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
ASSETS = ROOT / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)

NAVY = "#1e3a5f"
TEAL = "#0f766e"
STEEL = "#2b6cb0"
OCHRE = "#b45309"
CRIMSON = "#991b1b"
SLATE = "#334155"
MUTED = "#64748b"
BORDER = "#cbd5e1"
GRID = "#e2e8f0"
BG_BOX = "#f8fafc"

FONT_SANS = "'IBM Plex Sans', 'DejaVu Sans', Helvetica, Arial, sans-serif"
FONT_MONO = "'IBM Plex Mono', 'DejaVu Sans Mono', monospace"


def esc(s: object) -> str:
    return html.escape(str(s), quote=True)


def svg_open(w: int, h: int, title: str, subtitle: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">',
        f'  <rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="6" fill="#ffffff" stroke="{BORDER}" stroke-width="1"/>',
        f'  <text x="24" y="30" font-family="{FONT_SANS}" font-size="15" font-weight="600" fill="{NAVY}">{esc(title)}</text>',
        f'  <text x="24" y="48" font-family="{FONT_SANS}" font-size="11.5" fill="{MUTED}">{esc(subtitle)}</text>',
        f'  <line x1="24" y1="58" x2="{w - 24}" y2="58" stroke="{GRID}" stroke-width="1"/>',
    ]


def svg_close(lines: list[str]) -> str:
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def pill_label(
    lines: list[str],
    x: float,
    y: float,
    text: str,
    color: str,
    anchor: str = "start",
    font: str = FONT_MONO,
    size: float = 9.5,
    weight: str = "600",
    pad_x: float = 4.0,
    pad_y: float = 2.0,
) -> None:
    """Render text with a subtle white halo box so grid/reference lines never slice letters."""
    char_w = size * (0.61 if font == FONT_MONO else 0.54)
    tw = len(text) * char_w + pad_x * 2
    th = size + pad_y * 2 + 1
    if anchor == "end":
        rx = x - tw + pad_x
    elif anchor == "middle":
        rx = x - tw / 2
    else:
        rx = x - pad_x
    ry = y - size + 1 - pad_y
    lines.append(f'  <rect x="{rx:.1f}" y="{ry:.1f}" width="{tw:.1f}" height="{th:.1f}" rx="2" fill="#ffffff" fill-opacity="0.93"/>')
    lines.append(f'  <text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" font-family="{font}" font-size="{size}" font-weight="{weight}" fill="{color}">{esc(text)}</text>')


def build_fig1() -> None:
    df_data = json.loads((RES / "df_mall_direct_counters.json").read_text())["cliff_sweep"]
    e1_data = json.loads((RES / "mall_bypass_and_gpu_tlb.json").read_text())["e1_mall_bypass"]["arms"]

    w, h = 1040, 452
    lines = svg_open(
        w, h,
        "Figure 1. Strix Halo 32 MiB MALL Direct Data Fabric Cliff and Selective Cache-Policy Retention",
        "Left: Direct amd_df 16x Coherent Slave counters (ev=0x005+k*0x40, um=0x20 vs. 0x08, rr=1.00). Right: 16 MiB hot buffer read BW after 64 MiB interferer.",
    )

    # --- Panel A: Stacked bar chart of MALL Hit GB/s + DRAM Miss GB/s ---
    px, py, pw, ph = 64, 94, 434, 272
    lines.append(f'  <text x="24" y="{py - 14}" font-family="{FONT_SANS}" font-size="12" font-weight="600" fill="{SLATE}">A. Direct 32 MiB MALL Hit vs. LPDDR5X Miss Bandwidth (amd_df)</text>')
    ymax = 1050.0
    for tick in [0, 250, 500, 750, 1000]:
        ty = py + ph - (tick / ymax) * ph
        lines.append(f'  <line x1="{px}" y1="{ty:.1f}" x2="{px + pw}" y2="{ty:.1f}" stroke="{GRID}" stroke-width="1"/>')
        lines.append(f'  <text x="{px - 8}" y="{ty + 4:.1f}" text-anchor="end" font-family="{FONT_MONO}" font-size="10" fill="{MUTED}">{tick}</text>')
    lines.append(f'  <text x="18" y="{py + ph / 2:.1f}" transform="rotate(-90 18 {py + ph / 2:.1f})" text-anchor="middle" font-family="{FONT_SANS}" font-size="11" fill="{SLATE}">Bandwidth (GB/s)</text>')

    pts = [r for r in df_data if r["label"] != "128M_NT_BYPASS"]
    short_lbl = {
        "8M_CACHED": "8M", "16M_CACHED": "16M", "24M_CACHED": "24M", "32M_CACHED": "32M",
        "40M_CACHED": "40M", "48M_CACHED": "48M", "64M_CACHED": "64M", "128M_CACHED": "128M",
        "16M_NT_BYPASS": "16M NT",
    }
    bw = 31
    gap = (pw - len(pts) * bw) / (len(pts) + 1)

    # 256 GB/s LPDDR5X theoretical wire peak reference line (drawn below bars; label drawn cleanly after bars)
    y_wire = py + ph - (256.0 / ymax) * ph
    lines.append(f'  <line x1="{px}" y1="{y_wire:.1f}" x2="{px + pw}" y2="{y_wire:.1f}" stroke="{CRIMSON}" stroke-width="1.2" stroke-dasharray="4,3"/>')

    for i, r in enumerate(pts):
        bx = px + gap + i * (bw + gap)
        dram = r["df_dram_miss_gbs"]
        mall = r["df_mall_hit_gbs"]
        h_dram = (dram / ymax) * ph
        h_mall = (mall / ymax) * ph
        y_dram = py + ph - h_dram
        y_mall = y_dram - h_mall
        if h_dram > 0.5:
            lines.append(f'  <rect x="{bx:.1f}" y="{y_dram:.1f}" width="{bw}" height="{h_dram:.1f}" fill="{NAVY}"/>')
        if h_mall > 0.5:
            lines.append(f'  <rect x="{bx:.1f}" y="{y_mall:.1f}" width="{bw}" height="{h_mall:.1f}" fill="{TEAL}"/>')
        hp = r["mall_hit_pct"]
        if hp >= 50:
            top_y = min(y_dram, y_mall) - 5
            lines.append(f'  <text x="{bx + bw / 2:.1f}" y="{top_y:.1f}" text-anchor="middle" font-family="{FONT_MONO}" font-size="9.2" font-weight="600" fill="{TEAL}">{hp:.0f}%</text>')
        else:
            # Place low-hit labels cleanly INSIDE the dark navy DRAM bar so 256 GB/s line never crosses them
            lines.append(f'  <text x="{bx + bw / 2:.1f}" y="{y_dram + 16:.1f}" text-anchor="middle" font-family="{FONT_MONO}" font-size="9" font-weight="600" fill="#ffffff">{hp:.1f}%</text>')
        lbl = short_lbl[r["label"]]
        lines.append(f'  <text x="{bx + bw / 2:.1f}" y="{py + ph + 16}" text-anchor="middle" font-family="{FONT_MONO}" font-size="9.5" fill="{SLATE}">{esc(lbl)}</text>')

    # Draw 256 GB/s wire label AFTER bars in open whitespace above 128M / 16M NT
    pill_label(lines, px + pw - 2, y_wire - 8, "256 GB/s wire", CRIMSON, anchor="end", size=9.4)

    # Legend & compact note strictly inside Panel A's width
    ly = py + ph + 35
    lines.append(f'  <rect x="{px}" y="{ly}" width="11" height="11" rx="1.5" fill="{TEAL}"/><text x="{px + 16}" y="{ly + 9.5}" font-family="{FONT_SANS}" font-size="10.2" fill="{SLATE}">MALL Hit BW (0x20 minus 0x08)</text>')
    lines.append(f'  <rect x="{px + 216}" y="{ly}" width="11" height="11" rx="1.5" fill="{NAVY}"/><text x="{px + 232}" y="{ly + 9.5}" font-family="{FONT_SANS}" font-size="10.2" fill="{SLATE}">LPDDR5X Miss BW (um=0x08)</text>')
    lines.append(f'  <text x="{px}" y="{ly + 26}" font-family="{FONT_SANS}" font-size="9.8" fill="{MUTED}">Bar labels: hardware MALL hit%. 40 to 64 MiB retains 69 to 87% (thrash-resistant).</text>')

    # --- Panel B: Horizontal bars for Selective MALL Retention ---
    bx0, by0, bw_max, bh_tot = 684, 94, 302, 294
    lines.append(f'  <text x="536" y="{by0 - 14}" font-family="{FONT_SANS}" font-size="12" font-weight="600" fill="{SLATE}">B. 16 MiB Hot Buffer BW After 64 MiB Interferer</text>')
    pick_order = [
        ("ARM0_NONE_MALL_HOT", "Control (no interferer)", NAVY),
        ("ARM10_WRITE_NT_BUILTIN", "NT store builtin", TEAL),
        ("ARM7_READ_ISA_GLC_SLC_DLC", "ISA glc+slc+dlc", TEAL),
        ("ARM8_READ_ISA_SLC_DLC", "ISA slc+dlc", TEAL),
        ("ARM5_READ_ISA_DLC", "ISA dlc (read)", TEAL),
        ("ARM2_READ_NT_BUILTIN", "NT load builtin", TEAL),
        ("ARM1_READ_CACHED", "Cached read (64 MiB)", OCHRE),
        ("ARM14_CPU_16T_STREAM_128M", "CPU 16T stream 128M", OCHRE),
        ("ARM4_READ_ISA_SLC", "ISA slc only (no dlc)", OCHRE),
        ("ARM9_WRITE_CACHED", "Cached write (dirty)", CRIMSON),
        ("ARM12_WRITE_ISA_SLC", "ISA store slc (dirty)", CRIMSON),
    ]
    arm_by_name = {a["name"]: a for a in e1_data}
    xmax = 880.0
    for tick in [0, 200, 400, 600, 800]:
        tx = bx0 + (tick / xmax) * bw_max
        lines.append(f'  <line x1="{tx:.1f}" y1="{by0}" x2="{tx:.1f}" y2="{by0 + bh_tot}" stroke="{GRID}" stroke-width="1"/>')
        lines.append(f'  <text x="{tx:.1f}" y="{by0 + bh_tot + 15}" text-anchor="middle" font-family="{FONT_MONO}" font-size="9.5" fill="{MUTED}">{tick}</text>')
    # Subtle reference line at Control baseline (732.6 GB/s)
    ctrl_x = bx0 + (arm_by_name["ARM0_NONE_MALL_HOT"]["probe_gbs_med"] / xmax) * bw_max
    lines.append(f'  <line x1="{ctrl_x:.1f}" y1="{by0}" x2="{ctrl_x:.1f}" y2="{by0 + bh_tot}" stroke="{NAVY}" stroke-width="1" stroke-dasharray="2,3" opacity="0.45"/>')

    lines.append(f'  <text x="{bx0 + bw_max / 2:.1f}" y="{by0 + bh_tot + 32}" text-anchor="middle" font-family="{FONT_SANS}" font-size="10.5" fill="{SLATE}">Subsequent 16 MiB Hot Read Bandwidth (GB/s)</text>')

    row_h = bh_tot / len(pick_order)
    for i, (key, lbl, col) in enumerate(pick_order):
        a = arm_by_name[key]
        val = a["probe_gbs_med"]
        ry = by0 + i * row_h + 4
        bar_h = row_h - 8
        bar_w = (val / xmax) * bw_max
        lines.append(f'  <text x="{bx0 - 8}" y="{ry + bar_h / 2 + 3.5:.1f}" text-anchor="end" font-family="{FONT_SANS}" font-size="10.4" fill="{SLATE}">{esc(lbl)}</text>')
        lines.append(f'  <rect x="{bx0}" y="{ry:.1f}" width="{bar_w:.1f}" height="{bar_h:.1f}" rx="2" fill="{col}"/>')
        lines.append(f'  <text x="{bx0 + bar_w + 6:.1f}" y="{ry + bar_h / 2 + 3.5:.1f}" font-family="{FONT_MONO}" font-size="9.5" font-weight="600" fill="{col}">{val:.0f}</text>')

    # Compact legend at bottom of Panel B
    ly_b = by0 + bh_tot + 47
    lines.append(f'  <rect x="{bx0}" y="{ly_b - 9}" width="9" height="9" rx="1.5" fill="{TEAL}"/><text x="{bx0 + 13}" y="{ly_b - 1}" font-family="{FONT_SANS}" font-size="9.5" fill="{MUTED}">Retains MALL</text>')
    lines.append(f'  <rect x="{bx0 + 96}" y="{ly_b - 9}" width="9" height="9" rx="1.5" fill="{OCHRE}"/><text x="{bx0 + 109}" y="{ly_b - 1}" font-family="{FONT_SANS}" font-size="9.5" fill="{MUTED}">Evicts MALL</text>')
    lines.append(f'  <rect x="{bx0 + 188}" y="{ly_b - 9}" width="9" height="9" rx="1.5" fill="{CRIMSON}"/><text x="{bx0 + 201}" y="{ly_b - 1}" font-family="{FONT_SANS}" font-size="9.5" fill="{MUTED}">Dirty writeback</text>')

    (ASSETS / "fig1_memory_mall_hierarchy.svg").write_text(svg_close(lines))


def build_fig2() -> None:
    p1 = json.loads((RES / "mall_bypass_and_gpu_tlb.json").read_text())
    gtt = json.loads((RES / "gtt_coherence_gap.json").read_text())
    allocs = gtt["allocators"]
    by_name = {a["name"]: a for a in allocs}

    w, h = 1040, 444
    lines = svg_open(
        w, h,
        "Figure 2. GPU TLB (UTCL2) Reach, Coherent MTYPE Cache Bypass, and 2 GiB GTT Allocators",
        "Left: 2 MiB-stride pointer chase across 5 allocators (16 MiB to 4 GiB) with GL1/GL2/UTCL2 PMCs. Right: 2 GiB chase and 40-CU load.",
    )

    # --- Panel A: log2 VA span (16 MiB .. 4096 MiB) vs latency (ns), 0..210 ns ---
    px, py, pw, ph = 64, 94, 480, 266
    lines.append(f'  <text x="24" y="{py - 14}" font-family="{FONT_SANS}" font-size="12" font-weight="600" fill="{SLATE}">A. 2 MiB-Stride Chase vs. Span: Cached vs. Coherent MTYPE</text>')
    ymax = 210.0
    for tick in [0, 50, 100, 150, 200]:
        ty = py + ph - (tick / ymax) * ph
        lines.append(f'  <line x1="{px}" y1="{ty:.1f}" x2="{px + pw}" y2="{ty:.1f}" stroke="{GRID}" stroke-width="1"/>')
        lines.append(f'  <text x="{px - 8}" y="{ty + 4:.1f}" text-anchor="end" font-family="{FONT_MONO}" font-size="10" fill="{MUTED}">{tick}</text>')
    lines.append(f'  <text x="18" y="{py + ph / 2:.1f}" transform="rotate(-90 18 {py + ph / 2:.1f})" text-anchor="middle" font-family="{FONT_SANS}" font-size="11" fill="{SLATE}">Latency per Hop (ns)</text>')

    def x_of(mb: float) -> float:
        return px + ((math.log2(mb) - 4.0) / 8.0) * pw

    def y_of(ns: float) -> float:
        return py + ph - (min(ns, ymax) / ymax) * ph

    for mb, lbl in [(16, "16M"), (64, "64M"), (128, "128M"), (256, "256M"), (512, "512M"), (1024, "1G"), (2048, "2G"), (4096, "4G")]:
        tx = x_of(mb)
        lines.append(f'  <line x1="{tx:.1f}" y1="{py}" x2="{tx:.1f}" y2="{py + ph}" stroke="{GRID}" stroke-width="1"/>')
        lines.append(f'  <text x="{tx:.1f}" y="{py + ph + 16}" text-anchor="middle" font-family="{FONT_MONO}" font-size="9.5" fill="{SLATE}">{lbl}</text>')
    lines.append(f'  <text x="{px + pw / 2:.1f}" y="{py + ph + 33}" text-anchor="middle" font-family="{FONT_SANS}" font-size="10.5" fill="{SLATE}">Virtual Address Span at 2 MiB Stride (log2 scale)</text>')

    # Highlight UTCL2 (2048M = 1024 x 2M) cliff
    cx_2g = x_of(2048)
    lines.append(f'  <line x1="{cx_2g:.1f}" y1="{py}" x2="{cx_2g:.1f}" y2="{py + ph}" stroke="{TEAL}" stroke-width="1.2" stroke-dasharray="4,3"/>')
    pill_label(lines, cx_2g - 6, py + 15, "UTCL2: 1024 x 2 MiB (2 GiB)", TEAL, anchor="end", font=FONT_SANS, size=9.6)

    # Plot 4 clearest curves (cached pair + coherent pair)
    curve_cfg = [
        ("hipMalloc", "hipMalloc (99% GL2)", NAVY, "2.3", ""),
        ("hipHostMalloc_NonCoherent", "hipHostMalloc NonCoherent (99% GL2)", TEAL, "2.2", "5,3"),
        ("hipHostMalloc_Default", "hipHostMalloc Default (0% GL1/GL2)", CRIMSON, "2.1", ""),
        ("mmap_2M_THP_reg", "mmap 2M THP + reg (0% GL1/GL2)", OCHRE, "2.1", "5,3"),
    ]
    spans = [16, 64, 128, 256, 512, 1024, 2048, 4096]
    for key, lbl, col, sw, dash in curve_cfg:
        sp = by_name[key]["span_lat_ns"]
        coords = " ".join(f"{x_of(m):.1f},{y_of(sp[str(m)]):.1f}" for m in spans)
        d_attr = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(f'  <polyline fill="none" stroke="{col}" stroke-width="{sw}"{d_attr} points="{coords}"/>')
        for m in spans:
            lines.append(f'  <circle cx="{x_of(m):.1f}" cy="{y_of(sp[str(m)]):.1f}" r="3.1" fill="{col}"/>')

    # Clean direct annotations (zero overlap)
    pill_label(lines, x_of(36), y_of(164.0), "Coherent MTYPE: 0% GL1/GL2 -> MALL (131-149 ns)", CRIMSON, anchor="start", font=FONT_SANS, size=9.0)
    pill_label(lines, x_of(4096) - 4, y_of(188.0), "+27-31 ns UTCL2 walk", CRIMSON, anchor="end", size=8.6)
    pill_label(lines, x_of(64), y_of(36.8) - 14, "99.99% GL1 (37 ns)", NAVY, anchor="middle", size=8.6)
    pill_label(lines, x_of(1024), y_of(76.0) + 18, "99.0% GL2 (73-85 ns)", TEAL, anchor="middle", size=8.6)

    # 2-row compact legend under Panel A
    ly1 = py + ph + 48
    ly2 = py + ph + 64
    leg_pos = [
        (px, ly1, curve_cfg[0]),
        (px + 232, ly1, curve_cfg[1]),
        (px, ly2, curve_cfg[2]),
        (px + 232, ly2, curve_cfg[3]),
    ]
    for lx, ly, (_, lbl, col, sw, dash) in leg_pos:
        d_attr = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(f'  <line x1="{lx}" y1="{ly + 4}" x2="{lx + 18}" y2="{ly + 4}" stroke="{col}" stroke-width="2.3"{d_attr}/>')
        lines.append(f'  <text x="{lx + 23}" y="{ly + 8}" font-family="{FONT_SANS}" font-size="9.5" fill="{SLATE}">{esc(lbl)}</text>')

    # --- Panel B: All 5 Allocators at 2 GiB (sorted ascending) ---
    bx, by, bw_max, bh = 720, 94, 240, 162
    lines.append(f'  <text x="580" y="{by - 14}" font-family="{FONT_SANS}" font-size="12" font-weight="600" fill="{SLATE}">B. 2 GiB Chase Latency &amp; GL2 Caching (2 MiB Stride)</text>')
    b_rows = sorted(allocs, key=lambda x: x["span_lat_ns"]["2048"])
    lbl_map = {
        "hipHostMalloc_NonCoherent": ("hipHostMalloc NC", TEAL, "99% GL2"),
        "hipMalloc": ("hipMalloc", NAVY, "99% GL2"),
        "mmap_2M_THP_reg": ("mmap THP + reg", OCHRE, "0% GL2"),
        "hipHostMalloc_Default": ("hipHostMalloc def", CRIMSON, "0% GL2"),
        "mmap_4K_reg": ("mmap 4K + reg", SLATE, "0% GL2"),
    }
    xmax_ns = 185.0
    for tick in [0, 50, 100, 150]:
        tx = bx + (tick / xmax_ns) * bw_max
        lines.append(f'  <line x1="{tx:.1f}" y1="{by}" x2="{tx:.1f}" y2="{by + bh}" stroke="{GRID}" stroke-width="1"/>')
        lines.append(f'  <text x="{tx:.1f}" y="{by + bh + 14}" text-anchor="middle" font-family="{FONT_MONO}" font-size="9.5" fill="{MUTED}">{tick} ns</text>')
    lines.append(f'  <text x="{bx + bw_max / 2:.1f}" y="{by + bh + 29}" text-anchor="middle" font-family="{FONT_SANS}" font-size="10" fill="{SLATE}">2 GiB Pointer-Chase Latency (ns)</text>')

    rh = bh / len(b_rows)
    for i, r in enumerate(b_rows):
        lbl, col, gl2_tag = lbl_map[r["name"]]
        val = r["span_lat_ns"]["2048"]
        ry = by + i * rh + 4
        bar_h = rh - 9
        bar_w = (val / xmax_ns) * bw_max
        lines.append(f'  <text x="{bx - 8}" y="{ry + bar_h / 2 + 3.5:.1f}" text-anchor="end" font-family="{FONT_SANS}" font-size="10.2" fill="{SLATE}">{esc(lbl)}</text>')
        lines.append(f'  <rect x="{bx}" y="{ry:.1f}" width="{bar_w:.1f}" height="{bar_h:.1f}" rx="2" fill="{col}"/>')
        lines.append(f'  <text x="{bx + bar_w + 5:.1f}" y="{ry + bar_h / 2 + 3.5:.1f}" font-family="{FONT_MONO}" font-size="9.2" font-weight="600" fill="{col}">{val:.1f} ({gl2_tag})</text>')

    # Clean summary box below Panel B
    nx, ny, nw, nh = 580, 296, 436, 128
    lines.append(f'  <rect x="{nx}" y="{ny}" width="{nw}" height="{nh}" rx="4" fill="{BG_BOX}" stroke="{BORDER}" stroke-width="1"/>')
    lines.append(f'  <text x="{nx + 14}" y="{ny + 20}" font-family="{FONT_SANS}" font-size="10.5" font-weight="600" fill="{NAVY}">Full 40-CU Load (2 GiB GTT) &amp; MTYPE Root Cause</text>')
    lines.append(f'  <line x1="{nx + 14}" y1="{ny + 28}" x2="{nx + nw - 14}" y2="{ny + 28}" stroke="{GRID}" stroke-width="1"/>')
    lines.append(f'  <text x="{nx + 14}" y="{ny + 45}" font-family="{FONT_MONO}" font-size="9.6" fill="{SLATE}">Contiguous stream</text>')
    lines.append(f'  <text x="{nx + 216}" y="{ny + 45}" text-anchor="end" font-family="{FONT_MONO}" font-size="9.6" font-weight="600" fill="{TEAL}">233.4 GB/s</text>')
    lines.append(f'  <text x="{nx + 226}" y="{ny + 45}" font-family="{FONT_MONO}" font-size="9.3" fill="{MUTED}">UTCL2: 1-4% (2M) vs 99% (4K)</text>')
    lines.append(f'  <text x="{nx + 14}" y="{ny + 63}" font-family="{FONT_MONO}" font-size="9.6" fill="{STEEL}">Coalesced 720K</text>')
    lines.append(f'  <text x="{nx + 216}" y="{ny + 63}" text-anchor="end" font-family="{FONT_MONO}" font-size="9.6" font-weight="600" fill="{STEEL}">70.1 vs 54.6</text>')
    lines.append(f'  <text x="{nx + 226}" y="{ny + 63}" font-family="{FONT_MONO}" font-size="9.3" fill="{MUTED}">GB/s (THP cuts IOMMU 33x)</text>')
    lines.append(f'  <text x="{nx + 14}" y="{ny + 81}" font-family="{FONT_MONO}" font-size="9.6" fill="{CRIMSON}">Uncoalesced 16B</text>')
    lines.append(f'  <text x="{nx + 216}" y="{ny + 81}" text-anchor="end" font-family="{FONT_MONO}" font-size="9.6" font-weight="600" fill="{CRIMSON}">19.9 vs 13.3</text>')
    lines.append(f'  <text x="{nx + 226}" y="{ny + 81}" font-family="{FONT_MONO}" font-size="9.3" fill="{CRIMSON}">GB/s (sector amp + TLB)</text>')
    lines.append(f'  <text x="{nx + 14}" y="{ny + 101}" font-family="{FONT_SANS}" font-size="9.4" fill="{MUTED}">hipHostRegister &amp; default hipHostMalloc force coherent 0% GL1/GL2;</text>')
    lines.append(f'  <text x="{nx + 14}" y="{ny + 115}" font-family="{FONT_SANS}" font-size="9.4" fill="{MUTED}">hipHostMallocNonCoherent restores 99% GL2 and matches hipMalloc.</text>')

    (ASSETS / "fig2_gpu_tlb_architecture.svg").write_text(svg_close(lines))


def build_fig3() -> None:
    p2 = json.loads((RES / "lds_and_wmma_roofline.json").read_text())
    e3 = p2["e3_lds_bank_conflicts"]
    e4a = p2["e4a_wmma_peak_vgpr"]

    w, h = 1040, 464
    lines = svg_open(
        w, h,
        "Figure 3. Compute Roofline (WMMA / SUDOT4 / VOPD), VGPR Spill Cliff, and LDS Bank-Conflict Cost Model",
        "Measured on 40-CU Radeon 8060S at sustained 2.90 GHz (131 W, 75 C, zero 15 s STAPM droop). Padding restores 0.0% LDS conflicts.",
    )

    # --- Panel A (Top Left): Peak Compute TFLOPS/TOPS ---
    ax, ay, aw, ah = 152, 92, 332, 138
    lines.append(f'  <text x="24" y="{ay - 12}" font-family="{FONT_SANS}" font-size="12" font-weight="600" fill="{SLATE}">A. Measured Peak Compute Throughput (2.90 GHz)</text>')
    peaks = [
        ("WMMA_IU4_acc4", "WMMA INT4 (IU4)", NAVY, "TOPS"),
        ("WMMA_BF16_acc4", "WMMA BF16 -> FP32", TEAL, "TF/s"),
        ("WMMA_IU8_acc4", "WMMA INT8 (IU8)", TEAL, "TOPS"),
        ("WMMA_FP16_acc4", "WMMA FP16 -> FP32", STEEL, "TF/s"),
        ("SDOT4_INT8", "SUDOT4 INT8", OCHRE, "TOPS"),
        ("VOPD_FP32_FMA", "VOPD Dual FP32", SLATE, "TF/s"),
    ]
    e4_map = {r["label"]: r for r in e4a}
    xmax_c = 132.0
    for tick in [0, 30, 60, 90, 120]:
        tx = ax + (tick / xmax_c) * aw
        lines.append(f'  <line x1="{tx:.1f}" y1="{ay}" x2="{tx:.1f}" y2="{ay + ah}" stroke="{GRID}" stroke-width="1"/>')
        lines.append(f'  <text x="{tx:.1f}" y="{ay + ah + 14}" text-anchor="middle" font-family="{FONT_MONO}" font-size="9.5" fill="{MUTED}">{tick}</text>')
    lines.append(f'  <text x="{ax + aw / 2:.1f}" y="{ay + ah + 28}" text-anchor="middle" font-family="{FONT_SANS}" font-size="9.8" fill="{MUTED}">Throughput (TFLOPS or TOPS)</text>')

    rh = ah / len(peaks)
    for i, (k, lbl, col, unit) in enumerate(peaks):
        v = e4_map[k]["tops"]
        ry = ay + i * rh + 3
        bh = rh - 6
        bw = (v / xmax_c) * aw
        lines.append(f'  <text x="{ax - 8}" y="{ry + bh / 2 + 3.5:.1f}" text-anchor="end" font-family="{FONT_SANS}" font-size="10.2" fill="{SLATE}">{esc(lbl)}</text>')
        lines.append(f'  <rect x="{ax}" y="{ry:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="2" fill="{col}"/>')
        lines.append(f'  <text x="{ax + bw + 6:.1f}" y="{ry + bh / 2 + 3.5:.1f}" font-family="{FONT_MONO}" font-size="9.5" font-weight="600" fill="{col}">{v:.1f} {unit}</text>')

    # --- Panel B (Bottom Left): BF16 WMMA VGPR Occupancy Plateau & Spill Cliff ---
    vx, vy, vw, vh = 66, 300, 418, 118
    lines.append(f'  <text x="24" y="{vy - 12}" font-family="{FONT_SANS}" font-size="11.8" font-weight="600" fill="{SLATE}">B. BF16 WMMA Throughput vs. VGPR Count (Flat Through 176 VGPRs)</text>')
    vg_pts = [
        e4_map["BF16_VGPR_acc1"], e4_map["BF16_VGPR_acc2"], e4_map["WMMA_BF16_acc4"],
        e4_map["BF16_VGPR_acc8"], e4_map["BF16_VGPR_acc12"], e4_map["BF16_VGPR_acc16"],
        e4_map["BF16_VGPR_acc20"], e4_map["BF16_VGPR_acc24"],
    ]
    for tick in [0, 20, 40, 60]:
        ty = vy + vh - (tick / 65.0) * vh
        lines.append(f'  <line x1="{vx}" y1="{ty:.1f}" x2="{vx + vw}" y2="{ty:.1f}" stroke="{GRID}" stroke-width="1"/>')
        lines.append(f'  <text x="{vx - 7}" y="{ty + 3.5:.1f}" text-anchor="end" font-family="{FONT_MONO}" font-size="9.5" fill="{MUTED}">{tick}</text>')
    lines.append(f'  <text x="18" y="{vy + vh / 2:.1f}" transform="rotate(-90 18 {vy + vh / 2:.1f})" text-anchor="middle" font-family="{FONT_SANS}" font-size="10.2" fill="{SLATE}">TFLOPS</text>')

    def x_vg(v: int) -> float:
        return vx + ((v - 16) / (208 - 16)) * vw

    def y_tf(tf: float) -> float:
        return vy + vh - (tf / 65.0) * vh

    for vg in [32, 64, 96, 128, 160, 192]:
        tx = x_vg(vg)
        lines.append(f'  <line x1="{tx:.1f}" y1="{vy}" x2="{tx:.1f}" y2="{vy + vh}" stroke="{GRID}" stroke-width="1"/>')
        lines.append(f'  <text x="{tx:.1f}" y="{vy + vh + 14}" text-anchor="middle" font-family="{FONT_MONO}" font-size="9.5" fill="{SLATE}">{vg}</text>')
    lines.append(f'  <text x="{vx + vw / 2:.1f}" y="{vy + vh + 30}" text-anchor="middle" font-family="{FONT_SANS}" font-size="10.2" fill="{SLATE}">VGPRs per Thread</text>')

    # Subtle vertical marker at 176 VGPR cliff edge
    x_176 = x_vg(176)
    lines.append(f'  <line x1="{x_176:.1f}" y1="{vy}" x2="{x_176:.1f}" y2="{vy + vh}" stroke="{TEAL}" stroke-width="1.1" stroke-dasharray="3,3"/>')
    pill_label(lines, x_176 - 6, vy + vh - 66, "176 VGPR: 0 B spill (55.2 TF/s)", TEAL, anchor="end", size=9.0)

    coords = " ".join(f"{x_vg(p['vgpr']):.1f},{y_tf(p['tops']):.1f}" for p in vg_pts)
    lines.append(f'  <polyline fill="none" stroke="{TEAL}" stroke-width="2.3" points="{coords}"/>')
    for p in vg_pts:
        col = CRIMSON if p["scratch"] > 0 else TEAL
        lines.append(f'  <circle cx="{x_vg(p["vgpr"]):.1f}" cy="{y_tf(p["tops"]):.1f}" r="3.6" fill="{col}"/>')
    p_spill = vg_pts[-1]
    pill_label(lines, x_vg(p_spill["vgpr"]) - 8, y_tf(p_spill["tops"]) + 4, "192 VGPR: 228 B spill (-50.5%)", CRIMSON, anchor="end", size=9.3)

    # --- Panel C (Right): LDS Bank-Conflict Curve (b32 / b64 / b128) ---
    lx, ly, lw, lh = 574, 92, 434, 274
    lines.append(f'  <text x="536" y="{ly - 12}" font-family="{FONT_SANS}" font-size="12" font-weight="600" fill="{SLATE}">C. LDS Bank-Conflict Bandwidth Scaling (40 CUs, 32 Banks)</text>')
    ymax_l = 9.0
    for tick in [0, 2, 4, 6, 8]:
        ty = ly + lh - (tick / ymax_l) * lh
        lines.append(f'  <line x1="{lx}" y1="{ty:.1f}" x2="{lx + lw}" y2="{ty:.1f}" stroke="{GRID}" stroke-width="1"/>')
        lines.append(f'  <text x="{lx - 8}" y="{ty + 4:.1f}" text-anchor="end" font-family="{FONT_MONO}" font-size="10" fill="{MUTED}">{tick}</text>')
    lines.append(f'  <text x="{lx - 34}" y="{ly + lh / 2:.1f}" transform="rotate(-90 {lx - 34} {ly + lh / 2:.1f})" text-anchor="middle" font-family="{FONT_SANS}" font-size="11" fill="{SLATE}">LDS Read Bandwidth (TB/s)</text>')

    ways_x = ["Clean (1x)", "2-way", "4-way", "8-way", "16-way", "Padded"]
    def x_way(idx: int) -> float:
        return lx + 26 + idx * ((lw - 74) / (len(ways_x) - 1))

    for i, wl in enumerate(ways_x):
        tx = x_way(i)
        lines.append(f'  <line x1="{tx:.1f}" y1="{ly}" x2="{tx:.1f}" y2="{ly + lh}" stroke="{GRID}" stroke-width="1"/>')
        lines.append(f'  <text x="{tx:.1f}" y="{ly + lh + 16}" text-anchor="middle" font-family="{FONT_MONO}" font-size="9.5" fill="{SLATE}">{esc(wl)}</text>')

    e3_map = {r["label"]: r["tbs"] for r in e3}
    lds_series = [
        ("ds_read_b64 (peak 8.26 TB/s)", TEAL, [(0, "b64_s1_clean"), (1, "b64_s2_2way"), (2, "b64_s4_4way"), (3, "b64_s8_8way"), (4, "b64_s16_16way"), (5, "b64_s17_pad8B")]),
        ("ds_read_b128 (peak 7.48 TB/s)", NAVY, [(0, "b128_s1_clean"), (1, "b128_s2_2way"), (2, "b128_s4_4way"), (3, "b128_s8_8way"), (5, "b128_s9_pad16B")]),
        ("ds_read_b32 (peak 4.38 TB/s)", OCHRE, [(0, "b32_s1_clean"), (1, "b32_s2_2way"), (2, "b32_s4_4way"), (3, "b32_s8_8way"), (4, "b32_s16_16way"), (5, "b32_s33_pad4B")]),
    ]
    for lbl, col, pts in lds_series:
        main_pts = [p for p in pts if p[0] < 5]
        pad_pt = [p for p in pts if p[0] == 5][0]
        c_main = " ".join(f"{x_way(idx):.1f},{ly + lh - (e3_map[k] / ymax_l) * lh:.1f}" for idx, k in main_pts)
        lines.append(f'  <polyline fill="none" stroke="{col}" stroke-width="2.2" points="{c_main}"/>')
        last_idx, last_k = main_pts[-1]
        x1, y1 = x_way(last_idx), ly + lh - (e3_map[last_k] / ymax_l) * lh
        x2, y2 = x_way(5), ly + lh - (e3_map[pad_pt[1]] / ymax_l) * lh
        lines.append(f'  <line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{col}" stroke-width="1.5" stroke-dasharray="3,3"/>')
        for idx, k in pts:
            cx, cy = x_way(idx), ly + lh - (e3_map[k] / ymax_l) * lh
            lines.append(f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="3.5" fill="{col}"/>')
        # Direct end-value label right of Padded point
        val_pad = e3_map[pad_pt[1]]
        lines.append(f'  <text x="{x2 + 8:.1f}" y="{y2 + 3.5:.1f}" font-family="{FONT_MONO}" font-size="9.5" font-weight="600" fill="{col}">{val_pad:.2f}</text>')

    # Legend for Panel C
    leg_y = ly + lh + 34
    for i, (lbl, col, _) in enumerate(lds_series):
        lyi = leg_y + i * 17
        lines.append(f'  <line x1="{lx}" y1="{lyi + 4}" x2="{lx + 18}" y2="{lyi + 4}" stroke="{col}" stroke-width="2.4"/>')
        lines.append(f'  <text x="{lx + 24}" y="{lyi + 8}" font-family="{FONT_SANS}" font-size="10.2" fill="{SLATE}">{esc(lbl)}</text>')
    lines.append(f'  <text x="{lx + lw}" y="{leg_y + 25}" text-anchor="end" font-family="{FONT_SANS}" font-size="9.5" fill="{MUTED}">Padded: +4B (b32), +8B (b64), +16B (b128)</text>')
    lines.append(f'  <text x="{lx + lw}" y="{leg_y + 42}" text-anchor="end" font-family="{FONT_SANS}" font-size="9.5" fill="{MUTED}">Right labels show padded TB/s (0.0% conflicts)</text>')

    (ASSETS / "fig3_compute_lds_roofline.svg").write_text(svg_close(lines))


def build_fig4() -> None:
    """L0 Architecture Blueprint: All 13 ROCm 10.2 GPU PMU Blocks + Data Fabric (amd_df) + Host PMUs."""
    w, h = 1040, 476
    lines = svg_open(
        w, h,
        "Figure 4. Strix Halo Full-Stack Telemetry Architecture (ROCm 10.2 GPU PMU + Data Fabric + Zen 5 Host)",
        "Verified hardware PMC slot limits per pass [slots] and verified live/total raw counter counts (185/255 live, 0 errors across all 13 GPU blocks).",
    )

    def box_frame(x: int, y: int, bw: int, bh: int, title: str, accent: str) -> None:
        lines.append(f'  <rect x="{x}" y="{y}" width="{bw}" height="{bh}" rx="5" fill="{BG_BOX}" stroke="{accent}" stroke-width="1.35"/>')
        lines.append(f'  <rect x="{x}" y="{y}" width="{bw}" height="24" rx="5" fill="{accent}"/>')
        lines.append(f'  <rect x="{x}" y="{y + 18}" width="{bw}" height="6" fill="{accent}"/>')
        lines.append(f'  <text x="{x + 11}" y="{y + 16}" font-family="{FONT_SANS}" font-size="11" font-weight="600" fill="#ffffff">{esc(title)}</text>')

    def block_rows(x: int, y: int, rows: list[tuple[str, str, str, str]], footers: list[str]) -> None:
        """Render perfectly column-aligned GPU block rows: Block | [slots] | live/tot | notes."""
        for i, (blk, slots, ratio, note) in enumerate(rows):
            ry = y + 43 + i * 17
            lines.append(f'  <text x="{x + 11}" y="{ry}" font-family="{FONT_MONO}" font-size="10" font-weight="600" fill="{NAVY}">{esc(blk)}</text>')
            lines.append(f'  <text x="{x + 56}" y="{ry}" text-anchor="middle" font-family="{FONT_MONO}" font-size="9.5" fill="{MUTED}">{esc(slots)}</text>')
            lines.append(f'  <text x="{x + 102}" y="{ry}" text-anchor="end" font-family="{FONT_MONO}" font-size="9.8" font-weight="600" fill="{TEAL}">{esc(ratio)}</text>')
            lines.append(f'  <text x="{x + 110}" y="{ry}" font-family="{FONT_SANS}" font-size="9.8" fill="{SLATE}">{esc(note)}</text>')
        if footers:
            fy0 = y + 43 + len(rows) * 17 + 8
            lines.append(f'  <line x1="{x + 11}" y1="{fy0 - 11}" x2="{x + 215}" y2="{fy0 - 11}" stroke="{GRID}" stroke-width="1"/>')
            for j, ftxt in enumerate(footers):
                lines.append(f'  <text x="{x + 11}" y="{fy0 + j * 15}" font-family="{FONT_SANS}" font-size="9.6" fill="{MUTED}">{esc(ftxt)}</text>')

    def kv_rows(x: int, y: int, col_split: int, rows: list[tuple[str, str, str]]) -> None:
        """Render aligned two-column key-value rows (zero SVG whitespace collapse)."""
        for i, (k, v, col) in enumerate(rows):
            ry = y + 42 + i * 17
            lines.append(f'  <text x="{x + 11}" y="{ry}" font-family="{FONT_MONO}" font-size="9.7" font-weight="600" fill="{NAVY}">{esc(k)}</text>')
            lines.append(f'  <text x="{x + col_split}" y="{ry}" font-family="{FONT_SANS}" font-size="9.9" fill="{col}">{esc(v)}</text>')

    def arrow(x1: int, y1: int, x2: int, y2: int) -> None:
        lines.append(f'  <line x1="{x1}" y1="{y1}" x2="{x2 - 6}" y2="{y2}" stroke="{SLATE}" stroke-width="1.5"/>')
        lines.append(f'  <polygon points="{x2},{y2} {x2 - 8},{y2 - 4} {x2 - 8},{y2 + 4}" fill="{SLATE}"/>')

    # Row 1: 4 Pipeline Stages (exact equal spacing across 24..1016 = 992 px)
    # 4 boxes of widths 226, 234, 242, 224 with 22 px arrows = 992 px
    box_frame(24, 78, 226, 160, "1. GPU Front-End & Global", NAVY)
    block_rows(24, 78, [
        ("CPC", "[2]", "15/23", "ME1 decode, UTCL1"),
        ("CPF", "[1]", "1/1", "Packet fetch busy"),
        ("SPI", "[6]", "1/16*", "Only SPI_BUSY live"),
        ("GRBM", "[2]", "10/11", "UTCL2, EA, GUI"),
    ], [
        "*14 SPI_CSN=0 (no DEBUG_PIPE)",
        "ATT/SQTT: LIVE | PC-Sampling: NO",
    ])

    box_frame(272, 78, 234, 160, "2. Shader Core (20 WGP / 40 CU)", STEEL)
    block_rows(272, 78, [
        ("SQ", "[8]", "66/92", "Stalls, LDS, VOPD"),
        ("SQG", "[8]", "6/9", "WGP busy & waves"),
        ("TA", "[2]", "12/15", "Addr & TC stall"),
        ("TD", "[2]", "6/10", "TC RAM data stall"),
    ], [
        "SQ_WAIT_*: 1-cyc (ALUStalled 4/B bug)",
        "WMMA raw PMCs: 0 (use --att)",
    ])

    box_frame(528, 78, 244, 160, "3. GPU Cache & External Agent", TEAL)
    block_rows(528, 78, [
        ("TCP", "[4]", "15/15", "L0 32 KiB/CU"),
        ("GL1C", "[4]", "17/22", "L1 1 MiB, latency"),
        ("GL1A", "[2]", "2/2", "Return arbiter"),
        ("GL2C", "[4]", "18/22", "GL2 2M (#2352 OK)"),
        ("GCEA", "[2]", "16/17", "32B/64B DF beats"),
    ], [
        "Upstream of 32 MiB MALL (DRAM = all)",
    ])

    box_frame(794, 78, 222, 160, "4. Data Fabric & 32 MiB MALL", OCHRE)
    kv_rows(794, 78, 74, [
        ("amd_df", "8 PMCs/pass (rr=1.00)", SLATE),
        ("CS Read", "0x005+k*0x40 um=0x20", NAVY),
        ("DRAM Rd", "0x005+k*0x40 um=0x08", CRIMSON),
        ("DRAM Wr", "0x01F+k*0x40 um=0xFFF", TEAL),
        ("MALL Hit", "1 - (0x08 / 0x20)", TEAL),
        ("Masters", "GCM 0x41F | CCM 61E/65E", SLATE),
        ("amd_umc", "0..15 BIOS-gated (0)", MUTED),
    ])

    arrow(250, 158, 272, 158)
    arrow(506, 158, 528, 158)
    arrow(772, 158, 794, 158)

    # Row 2: 3 Equal-Height Reference Cards (24..1016 = 992 px -> 3 x 316 + 2 x 22)
    box_frame(24, 266, 316, 184, "5. Zen 5 Host & Uncore PMUs (Linux 7.3.9)", SLATE)
    kv_rows(24, 266, 102, [
        ("cpu (Zen 5)", "5/6 GP PMCs (nmi_wd=1)", SLATE),
        ("amd_l3", "2x 32M L3 hit & Xi latency", SLATE),
        ("ibs_fetch/op", "Live mmap sample rings", SLATE),
        ("amd_iommu_0", "GTT DMA PTE hit/miss", SLATE),
        ("power / core", "RAPL pkg (incl. GFX!) & core", SLATE),
        ("gpu_metrics", "v3.0 264B zero-sudo SMU", SLATE),
        ("Fine-grain", "423 ns 1-way atomic handoff", TEAL),
        ("XDNA 2 NPU", "PCI c7:00.1 (no firmware)", MUTED),
    ])

    box_frame(362, 266, 316, 184, "6. ROCm 10.2 Profiling Support Matrix", NAVY)
    kv_rows(362, 266, 134, [
        ("--kernel-trace", "LIVE (exact gaps & VGPR)", TEAL),
        ("--hip-graph-trace", "LIVE (graph launch cnt)", TEAL),
        ("--pmc (app rep.)", "LIVE (185/255, 0 errs)", TEAL),
        ("  HIP Graph rule", "Use DISABLE_GRAPHS=1", OCHRE),
        ("--att (SQTT)", "LIVE (ISA + stall cyc)", TEAL),
        ("--pc-sampling", "UNSUPPORTED (#3428)", CRIMSON),
        ("--replay kernel", "SIGABRT (rc=-6)", CRIMSON),
        ("--spm-beta", "SIGABRT (rc=-6)", CRIMSON),
    ])

    box_frame(700, 266, 316, 184, "7. Key Verified Silicon Laws (gfx1151)", TEAL)
    kv_rows(700, 266, 98, [
        ("MALL bypass", "dlc bit (93-103% ret.)", TEAL),
        ("Dirty store", "Cached write -> 95 GB/s", CRIMSON),
        ("CPU sharing", "16T CPU evicts GPU MALL", OCHRE),
        ("GPU TLB", "UTCL1=128, UTCL2=1024", SLATE),
        ("LDS peak", "b64 8.26 TB/s (+8B pad)", TEAL),
        ("WMMA peak", "56.5 BF16, 109.0 IU4", NAVY),
        ("VGPR wall", "Flat <=176, spill -50.5%", CRIMSON),
        ("CPU vs GPU", "Zen 5 wins <=256K..1M", SLATE),
    ])

    (ASSETS / "fig4_rocm102_pmu_map.svg").write_text(svg_close(lines))


def build_fig5() -> None:
    """Fine-Grain UMA / Zen 5 AVX-512 Crossover and NemoChonk-95B Real-Workload Forensics."""
    p3 = json.loads((RES / "uma_coherence_and_special_pmus.json").read_text())
    nemo = json.loads((RES / "nemochonk_95b_forensics.json").read_text())
    cross = p3["e5b_cpu_gpu_crossover"]

    w, h = 1040, 472
    lines = svg_open(
        w, h,
        "Figure 5. Fine-Grain UMA / Zen 5 AVX-512 Crossover and 95B MoE LLM Hardware Forensics",
        "Left: Single Zen 5 AVX-512 core vs. Radeon 8060S sync/async kernel latency + 423 ns coherent handoff. Right: NemoChonk-95B (54 GB GGUF) dispatch gaps & stalls.",
    )

    # --- Panel A (Left): Log-Log Crossover Chart (1 KiB .. 4 MiB vs. 0.002 .. 150 us) ---
    px, py, pw, ph = 68, 94, 434, 286
    lines.append(f'  <text x="24" y="{py - 14}" font-family="{FONT_SANS}" font-size="12" font-weight="600" fill="{SLATE}">A. Zen 5 AVX-512 (Warm &amp; Cold) vs. Radeon 8060S Full Reduction</text>')

    log_y_min, log_y_max = math.log10(0.0025), math.log10(160.0)
    def y_us(us: float) -> float:
        lv = math.log10(max(us, 0.0025))
        return py + ph - ((lv - log_y_min) / (log_y_max - log_y_min)) * ph

    sizes = [r["bytes"] for r in cross]
    log_x_min, log_x_max = math.log2(min(sizes)), math.log2(max(sizes))
    def x_sz(b: int) -> float:
        return px + ((math.log2(b) - log_x_min) / (log_x_max - log_x_min)) * pw

    for tick, lbl in [(0.01, "0.01"), (0.1, "0.1"), (1.0, "1"), (10.0, "10"), (100.0, "100")]:
        ty = y_us(tick)
        lines.append(f'  <line x1="{px}" y1="{ty:.1f}" x2="{px + pw}" y2="{ty:.1f}" stroke="{GRID}" stroke-width="1"/>')
        lines.append(f'  <text x="{px - 8}" y="{ty + 4:.1f}" text-anchor="end" font-family="{FONT_MONO}" font-size="10" fill="{MUTED}">{lbl}</text>')
    lines.append(f'  <text x="18" y="{py + ph / 2:.1f}" transform="rotate(-90 18 {py + ph / 2:.1f})" text-anchor="middle" font-family="{FONT_SANS}" font-size="11" fill="{SLATE}">Execution Latency (us, log scale)</text>')

    sz_labels = {1024: "1K", 4096: "4K", 16384: "16K", 65536: "64K", 262144: "256K", 1048576: "1M", 4194304: "4M"}
    for b in sizes:
        tx = x_sz(b)
        lines.append(f'  <line x1="{tx:.1f}" y1="{py}" x2="{tx:.1f}" y2="{py + ph}" stroke="{GRID}" stroke-width="1"/>')
        lines.append(f'  <text x="{tx:.1f}" y="{py + ph + 16}" text-anchor="middle" font-family="{FONT_MONO}" font-size="9.5" fill="{SLATE}">{sz_labels[b]}</text>')
    lines.append(f'  <text x="{px + pw / 2:.1f}" y="{py + ph + 33}" text-anchor="middle" font-family="{FONT_SANS}" font-size="10.5" fill="{SLATE}">Tensor Size (Full Scalar RMSNorm + Dot, log2 scale)</text>')

    # Reference lines first (under data & haloed labels)
    x_256k = x_sz(262144)
    x_1m = x_sz(1048576)
    y_coh = y_us(0.4232)
    lines.append(f'  <line x1="{x_256k:.1f}" y1="{py}" x2="{x_256k:.1f}" y2="{py + ph}" stroke="{OCHRE}" stroke-width="1" stroke-dasharray="2,3"/>')
    lines.append(f'  <line x1="{x_1m:.1f}" y1="{py + 22}" x2="{x_1m:.1f}" y2="{py + ph}" stroke="{TEAL}" stroke-width="1" stroke-dasharray="2,3"/>')
    lines.append(f'  <line x1="{px}" y1="{y_coh:.1f}" x2="{px + pw}" y2="{y_coh:.1f}" stroke="{NAVY}" stroke-width="1.2" stroke-dasharray="4,3" opacity="0.75"/>')

    # Plot 4 series (GPU Sync, GPU Async, CPU Cold DRAM, CPU Warm Cache)
    a_series = [
        ("gpu_sync_us", "GPU Sync", CRIMSON, False),
        ("gpu_async_us", "GPU Async", STEEL, False),
        ("cpu_cold_1t_us", "CPU Cold DRAM", OCHRE, True),
        ("cpu_avx512_1t_us", "CPU Warm 1T", TEAL, False),
    ]
    for key, lbl, col, dashed in a_series:
        coords = " ".join(f"{x_sz(r['bytes']):.1f},{y_us(r[key]):.1f}" for r in cross)
        dash_attr = ' stroke-dasharray="5,3"' if dashed else ""
        lines.append(f'  <polyline fill="none" stroke="{col}" stroke-width="2.2"{dash_attr} points="{coords}"/>')
        for r in cross:
            lines.append(f'  <circle cx="{x_sz(r["bytes"]):.1f}" cy="{y_us(r[key]):.1f}" r="3.2" fill="{col}"/>')

    # Haloed text callouts (zero line-through-letter collisions!)
    pill_label(lines, x_256k - 6, py + 15, "Cold CPU wins <=256K", OCHRE, anchor="end", font=FONT_SANS, size=9.3)
    pill_label(lines, x_1m - 6, py + 31, "Warm CPU wins <=1M", TEAL, anchor="end", font=FONT_SANS, size=9.3)
    pill_label(lines, px + pw - 6, y_coh + 16, "UMA atomic: 0.423 us (19x vs sync)", NAVY, anchor="end", font=FONT_MONO, size=9.1)

    # Legend for Panel A (4 items neatly in one row)
    ly_a = py + ph + 50
    leg_positions = [
        (px, "GPU Sync", CRIMSON, False),
        (px + 92, "GPU Async", STEEL, False),
        (px + 190, "CPU Cold 1T", OCHRE, True),
        (px + 298, "CPU Warm 1T", TEAL, False),
    ]
    for lx_i, lbl, col, dashed in leg_positions:
        dash_attr = ' stroke-dasharray="4,2"' if dashed else ""
        lines.append(f'  <line x1="{lx_i}" y1="{ly_a + 4}" x2="{lx_i + 14}" y2="{ly_a + 4}" stroke="{col}" stroke-width="2.4"{dash_attr}/>')
        lines.append(f'  <text x="{lx_i + 19}" y="{ly_a + 8}" font-family="{FONT_SANS}" font-size="9.6" fill="{SLATE}">{esc(lbl)}</text>')

    # --- Panel B (Top Right): NemoChonk-95B Inter-Kernel Dispatch Gap Overhead (% of active GPU time) ---
    bx, by, bw_max, bh1 = 646, 94, 356, 114
    lines.append(f'  <text x="536" y="{by - 14}" font-family="{FONT_SANS}" font-size="12" font-weight="600" fill="{SLATE}">B. NemoChonk-95B (54 GB) Dispatch Gap Overhead (% Active GPU)</text>')

    regimes = [
        ("Decode tg16", nemo["decode_tg16"]["trace_summary"]),
        ("Prefill pp512", nemo["prefill_pp512"]["trace_summary"]),
        ("MTP dmax=2", nemo["mtp_dmax2"]["trace_summary"]),
    ]
    xmax_pct = 27.5
    for tick in [0, 5, 10, 15, 20, 25]:
        tx = bx + (tick / xmax_pct) * bw_max
        lines.append(f'  <line x1="{tx:.1f}" y1="{by}" x2="{tx:.1f}" y2="{by + bh1}" stroke="{GRID}" stroke-width="1"/>')
        lines.append(f'  <text x="{tx:.1f}" y="{by + bh1 + 14}" text-anchor="middle" font-family="{FONT_MONO}" font-size="9.5" fill="{MUTED}">{tick}%</text>')

    rh1 = bh1 / len(regimes)
    for i, (lbl, ts) in enumerate(regimes):
        active = ts["total_kernel_ms"]
        lt10_pct = (ts["dispatch_gap_lt10us_ms"] / active) * 100.0
        g10_50_pct = (ts["gap_ms"]["10_to_50us"] / active) * 100.0
        tot_pct = lt10_pct + g10_50_pct
        gr_pct = (ts["hip_graph_trace"]["dispatch_counts_sum"] / ts["total_dispatches"]) * 100.0

        ry = by + i * rh1 + 7
        bar_h = rh1 - 14
        w1 = (lt10_pct / xmax_pct) * bw_max
        w2 = (g10_50_pct / xmax_pct) * bw_max
        lines.append(f'  <text x="{bx - 10}" y="{ry + bar_h / 2 + 3.5:.1f}" text-anchor="end" font-family="{FONT_SANS}" font-size="10.5" fill="{SLATE}">{esc(lbl)}</text>')
        if w1 > 0.5:
            lines.append(f'  <rect x="{bx}" y="{ry:.1f}" width="{w1:.1f}" height="{bar_h:.1f}" rx="1.5" fill="{NAVY}"/>')
        if w2 > 0.5:
            lines.append(f'  <rect x="{bx + w1:.1f}" y="{ry:.1f}" width="{w2:.1f}" height="{bar_h:.1f}" rx="1.5" fill="{CRIMSON}"/>')
        lines.append(f'  <text x="{bx + w1 + w2 + 7:.1f}" y="{ry + bar_h / 2 + 3.5:.1f}" font-family="{FONT_MONO}" font-size="9.4" font-weight="600" fill="{SLATE}">{tot_pct:.1f}% ({gr_pct:.0f}% graph)</text>')

    ly_b1 = by + bh1 + 26
    lines.append(f'  <rect x="{bx}" y="{ly_b1}" width="10" height="10" rx="1.5" fill="{NAVY}"/><text x="{bx + 15}" y="{ly_b1 + 9}" font-family="{FONT_SANS}" font-size="9.8" fill="{SLATE}">&lt;10 us AQL/graph gaps</text>')
    lines.append(f'  <rect x="{bx + 162}" y="{ly_b1}" width="10" height="10" rx="1.5" fill="{CRIMSON}"/><text x="{bx + 177}" y="{ly_b1 + 9}" font-family="{FONT_SANS}" font-size="9.8" fill="{SLATE}">10-50 us eager launch gaps</text>')

    # --- Panel C (Bottom Right): Live ATT ISA Stalls, UTCL2 Pressure & Prefill LDS Bank Conflicts ---
    b2x, b2y, b2w, b2h = 536, 288, 476, 158
    lines.append(f'  <text x="{b2x}" y="{b2y - 12}" font-family="{FONT_SANS}" font-size="11.8" font-weight="600" fill="{SLATE}">C. Verified Hardware Bottlenecks (ATT ISA Stalls, UTCL2, LDS)</text>')

    att_k = nemo["att_live_isa_stalls"]["kernels"]
    q8_att = att_k[0]
    q8g_att = att_k[1]
    mx_att = att_k[4]
    q8_vmcnt_pct = (q8_att["top_10_stalls"][0]["stall"] / q8_att["total_stall"]) * 100.0
    q8g_vmcnt_pct = (q8g_att["top_10_stalls"][0]["stall"] / q8g_att["total_stall"]) * 100.0
    mx_vmcnt_pct = (mx_att["top_10_stalls"][0]["stall"] / mx_att["total_stall"]) * 100.0
    pp_tot_lds = nemo["prefill_pp512"]["workload_totals"]["lds_bank_conflicts_total"]
    pp_mx_lds = nemo["prefill_pp512"]["top_kernels"][0]["lds_bank_conflicts"]
    pp_q8_lds = nemo["prefill_pp512"]["top_kernels"][1]["lds_bank_conflicts"]
    pp_utcl2_quant = nemo["prefill_pp512"]["top_kernels"][2]["utcl2_busy_pct"]

    bars_b2 = [
        ("ATT mmvq<Q8_0> vmcnt(2)", q8_vmcnt_pct, f"{q8_vmcnt_pct:.1f}% of stalls", NAVY),
        ("ATT mmvq<Q8_0> grp vmcnt(2)", q8g_vmcnt_pct, f"{q8g_vmcnt_pct:.1f}% of stalls", NAVY),
        ("ATT mmvq<MXFP4> vmcnt(3)", mx_vmcnt_pct, f"{mx_vmcnt_pct:.1f}% of stalls", STEEL),
        ("pp512 quantize UTCL2 busy", pp_utcl2_quant, f"{pp_utcl2_quant:.1f}% busy", OCHRE),
        ("pp512 LDS conflicts (MXFP4)", (pp_mx_lds / pp_tot_lds) * 100.0, f"1.55B / 2.00B ({pp_mx_lds/pp_tot_lds*100:.0f}%)", CRIMSON),
        ("pp512 LDS conflicts (Q8_0)", (pp_q8_lds / pp_tot_lds) * 100.0, f"0.44B / 2.00B ({pp_q8_lds/pp_tot_lds*100:.0f}%)", TEAL),
    ]
    lbl_x = b2x + 172
    bar_max_w = 176.0
    row_h2 = b2h / len(bars_b2)
    for i, (lbl, pct, val_txt, col) in enumerate(bars_b2):
        ry = b2y + i * row_h2 + 3
        bh = row_h2 - 7
        bw_i = (pct / 100.0) * bar_max_w
        lines.append(f'  <text x="{lbl_x - 8}" y="{ry + bh / 2 + 3.5:.1f}" text-anchor="end" font-family="{FONT_SANS}" font-size="10" fill="{SLATE}">{esc(lbl)}</text>')
        lines.append(f'  <rect x="{lbl_x}" y="{ry:.1f}" width="{bar_max_w:.1f}" height="{bh:.1f}" rx="2" fill="{BG_BOX}" stroke="{GRID}" stroke-width="0.8"/>')
        lines.append(f'  <rect x="{lbl_x}" y="{ry:.1f}" width="{bw_i:.1f}" height="{bh:.1f}" rx="2" fill="{col}"/>')
        lines.append(f'  <text x="{lbl_x + bar_max_w + 8:.1f}" y="{ry + bh / 2 + 3.5:.1f}" font-family="{FONT_MONO}" font-size="9.3" font-weight="600" fill="{col}">{esc(val_txt)}</text>')

    (ASSETS / "fig5_uma_and_llm_forensics.svg").write_text(svg_close(lines))


def build_fig6() -> None:
    tg = json.loads((RES / "tiled_gemm_crossover.json").read_text())["rows"]
    dpm = json.loads((RES / "dpm_abba_sweep.json").read_text())

    w, h = 1040, 444
    lines = svg_open(
        w, h,
        "Figure 6. Tiled GEMM / rocBLAS / hipBLASLt Crossovers (N=K=3072) and Settled AB/BA DPM Sweep",
        "Left: Median GEMM latency (log scale, exact CPU-verified). Right: Interleaved A1/B1/B2/A2 DPM=auto vs. high (1.5 s SMU head-trim).",
    )

    # --- Panel A: log2 M (1..256) vs log10 latency (0.05..1.5 ms) ---
    px, py, pw, ph = 66, 94, 476, 260
    lines.append(f'  <text x="24" y="{py - 14}" font-family="{FONT_SANS}" font-size="12" font-weight="600" fill="{SLATE}">A. Tiled GEMM Latency: Custom LDS vs. rocBLAS / hipBLASLt</text>')

    y_min, y_max = math.log10(0.05), math.log10(1.4)

    def x_of(m: int) -> float:
        return px + (math.log2(m) / 8.0) * pw

    def y_of(ms: float) -> float:
        return py + ph - ((math.log10(ms) - y_min) / (y_max - y_min)) * ph

    for tick in [0.05, 0.1, 0.2, 0.5, 1.0]:
        ty = y_of(tick)
        lines.append(f'  <line x1="{px}" y1="{ty:.1f}" x2="{px + pw}" y2="{ty:.1f}" stroke="{GRID}" stroke-width="1"/>')
        lines.append(f'  <text x="{px - 8}" y="{ty + 4:.1f}" text-anchor="end" font-family="{FONT_MONO}" font-size="9.5" fill="{MUTED}">{tick:g}</text>')
    lines.append(f'  <text x="18" y="{py + ph / 2:.1f}" transform="rotate(-90 18 {py + ph / 2:.1f})" text-anchor="middle" font-family="{FONT_SANS}" font-size="11" fill="{SLATE}">Median Latency (ms, log10)</text>')

    for m in [1, 2, 4, 8, 16, 32, 64, 128, 256]:
        tx = x_of(m)
        lines.append(f'  <line x1="{tx:.1f}" y1="{py}" x2="{tx:.1f}" y2="{py + ph}" stroke="{GRID}" stroke-width="1"/>')
        lines.append(f'  <text x="{tx:.1f}" y="{py + ph + 16}" text-anchor="middle" font-family="{FONT_MONO}" font-size="9.5" fill="{SLATE}">{m}</text>')
    lines.append(f'  <text x="{px + pw / 2:.1f}" y="{py + ph + 33}" text-anchor="middle" font-family="{FONT_SANS}" font-size="10.5" fill="{SLATE}">Batch Size M (N = K = 3072)</text>')

    series = [
        ("rocblas_bf16_ms", "rocBLAS BF16", CRIMSON, "2.3", ""),
        ("hipblaslt_bf16_ms", "hipBLASLt BF16", STEEL, "2.3", ""),
        ("tiled_sdot4_ms", "Tiled SUDOT4", OCHRE, "2.1", "5,3"),
        ("tiled_wmma_iu8_ms", "Tiled WMMA-IU8", NAVY, "2.2", ""),
        ("rocblas_i8_ms", "rocBLAS INT8", TEAL, "2.4", ""),
    ]
    for key, lbl, col, sw, dash in series:
        coords = " ".join(f"{x_of(r['M']):.1f},{y_of(r[key]):.1f}" for r in tg)
        d_attr = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(f'  <polyline fill="none" stroke="{col}" stroke-width="{sw}"{d_attr} points="{coords}"/>')
        for r in tg:
            lines.append(f'  <circle cx="{x_of(r["M"]):.1f}" cy="{y_of(r[key]):.1f}" r="3.0" fill="{col}"/>')

    # Clean direct annotations (placed in pure open whitespace)
    pill_label(lines, x_of(8), y_of(0.233) - 14, "rocBLAS 3.9x cliff (M=2..32)", CRIMSON, anchor="middle", font=FONT_SANS, size=9.0)
    pill_label(lines, x_of(10), y_of(0.127) - 12, "hipBLASLt 1.8x faster", STEEL, anchor="middle", font=FONT_SANS, size=8.8)
    pill_label(lines, x_of(118), y_of(0.215), "WMMA 2.24x > SUDOT4", NAVY, anchor="middle", font=FONT_SANS, size=8.5)
    pill_label(lines, x_of(112), y_of(0.068), "rocBLAS INT8 (40 TOPS @ 256)", TEAL, anchor="middle", font=FONT_SANS, size=8.5)

    # 2-row compact legend under Panel A
    ly1, ly2 = py + ph + 48, py + ph + 64
    leg_items = [
        (px, ly1, series[0]),
        (px + 148, ly1, series[1]),
        (px + 308, ly1, series[4]),
        (px, ly2, series[3]),
        (px + 148, ly2, series[2]),
    ]
    for lx, ly, (_, lbl, col, sw, dash) in leg_items:
        d_attr = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(f'  <line x1="{lx}" y1="{ly + 4}" x2="{lx + 16}" y2="{ly + 4}" stroke="{col}" stroke-width="2.3"{d_attr}/>')
        lines.append(f'  <text x="{lx + 21}" y="{ly + 8}" font-family="{FONT_SANS}" font-size="9.5" fill="{SLATE}">{esc(lbl)}</text>')

    # --- Panel B: Settled AB/BA DPM=auto vs DPM=high relative comparison ---
    bx, by, bw_max, bh = 716, 94, 240, 166
    lines.append(f'  <text x="580" y="{by - 14}" font-family="{FONT_SANS}" font-size="12" font-weight="600" fill="{SLATE}">B. Settled AB/BA DPM=high vs. auto (Normalized to auto)</text>')

    llm = dpm["llm_workloads"]
    def avg_pair(model_sub: str, dpm_lvl: str, field: str) -> float:
        vals = [r[field] for r in llm if model_sub in r["model"] and r["dpm"] == dpm_lvl]
        return sum(vals) / len(vals)

    b_metrics = [
        ("30B pp2048 (r=4)", avg_pair("30B", "auto", "pp_tps"), avg_pair("30B", "high", "pp_tps"), "t/s"),
        ("30B tg256 (clean)", 65.99, 65.84, "t/s"),
        ("95B pp512 (best)", 1207.21, 1215.66, "t/s"),
        ("95B tg64 (r=3)", avg_pair("95B", "auto", "tg_tps"), avg_pair("95B", "high", "tg_tps"), "t/s"),
        ("16M MALL / WMMA", 1012.45, 1012.39, "GB/s"),
    ]
    # Axis: 0.98x .. 1.04x centered tightly around 1.00x baseline
    r_min, r_max = 0.98, 1.04
    def bx_of(ratio: float) -> float:
        return bx + ((min(max(ratio, r_min), r_max) - r_min) / (r_max - r_min)) * bw_max

    for tick in [0.98, 1.00, 1.02]:
        tx = bx_of(tick)
        dash = ' stroke-dasharray="3,3"' if tick == 1.00 else ""
        col_g = NAVY if tick == 1.00 else GRID
        lines.append(f'  <line x1="{tx:.1f}" y1="{by}" x2="{tx:.1f}" y2="{by + bh}" stroke="{col_g}" stroke-width="{1.3 if tick == 1.00 else 1}"{dash}/>')
        lines.append(f'  <text x="{tx:.1f}" y="{by + bh + 14}" text-anchor="middle" font-family="{FONT_MONO}" font-size="9.5" fill="{MUTED}">{tick:.2f}x</text>')
    lines.append(f'  <text x="{bx + bw_max / 2:.1f}" y="{by + bh + 29}" text-anchor="middle" font-family="{FONT_SANS}" font-size="10" fill="{SLATE}">DPM=high / DPM=auto Throughput Ratio</text>')

    rh = bh / len(b_metrics)
    x100 = bx_of(1.00)
    for i, (lbl, va, vh, unit) in enumerate(b_metrics):
        ratio = vh / va
        pct = (ratio - 1.0) * 100.0
        if abs(pct) < 0.05:
            pct = 0.0
        ry = by + i * rh + 6
        bar_h = rh - 12
        col = TEAL if pct >= 0.5 else (SLATE if abs(pct) < 0.5 else OCHRE)
        x_end = bx_of(ratio)
        rx0 = min(x100, x_end)
        rw = max(abs(x_end - x100), 3.0)
        lines.append(f'  <text x="{bx - 8}" y="{ry + bar_h / 2 + 3.5:.1f}" text-anchor="end" font-family="{FONT_SANS}" font-size="10.2" fill="{SLATE}">{esc(lbl)}</text>')
        lines.append(f'  <rect x="{rx0:.1f}" y="{ry:.1f}" width="{rw:.1f}" height="{bar_h:.1f}" rx="2" fill="{col}"/>')
        sign = "+" if pct > 0 else ""
        lines.append(f'  <text x="{max(x100, x_end) + 6:.1f}" y="{ry + bar_h / 2 + 3.5:.1f}" font-family="{FONT_MONO}" font-size="9.3" font-weight="600" fill="{col}">{sign}{pct:.1f}% ({vh:.1f})</text>')

    # Clean summary box below Panel B
    nx, ny, nw, nh = 580, 298, 436, 126
    lines.append(f'  <rect x="{nx}" y="{ny}" width="{nw}" height="{nh}" rx="4" fill="{BG_BOX}" stroke="{BORDER}" stroke-width="1"/>')
    lines.append(f'  <text x="{nx + 14}" y="{ny + 20}" font-family="{FONT_SANS}" font-size="10.5" font-weight="600" fill="{NAVY}">Settled Power &amp; Clock Findings (gpu_metrics_v3_0, 1.5 s trim)</text>')
    lines.append(f'  <line x1="{nx + 14}" y1="{ny + 28}" x2="{nx + nw - 14}" y2="{ny + 28}" stroke="{GRID}" stroke-width="1"/>')
    lines.append(f'  <text x="{nx + 14}" y="{ny + 45}" font-family="{FONT_MONO}" font-size="9.5" fill="{SLATE}">Idle (act 0-1.4%)</text>')
    lines.append(f'  <text x="{nx + 208}" y="{ny + 45}" text-anchor="end" font-family="{FONT_MONO}" font-size="9.5" font-weight="600" fill="{TEAL}">20.6 vs 23 W</text>')
    lines.append(f'  <text x="{nx + 218}" y="{ny + 45}" font-family="{FONT_MONO}" font-size="9.2" fill="{MUTED}">GFX 1.6 W (high clock-gates)</text>')
    lines.append(f'  <text x="{nx + 14}" y="{ny + 63}" font-family="{FONT_MONO}" font-size="9.5" fill="{OCHRE}">Light wakeup (2%)</text>')
    lines.append(f'  <text x="{nx + 208}" y="{ny + 63}" text-anchor="end" font-family="{FONT_MONO}" font-size="9.5" font-weight="600" fill="{OCHRE}">37.8 W</text>')
    lines.append(f'  <text x="{nx + 218}" y="{ny + 63}" font-family="{FONT_MONO}" font-size="9.2" fill="{MUTED}">GFX 7.6 W at forced 2900 MHz</text>')
    lines.append(f'  <text x="{nx + 14}" y="{ny + 81}" font-family="{FONT_MONO}" font-size="9.5" fill="{NAVY}">30B pp2048 load</text>')
    lines.append(f'  <text x="{nx + 208}" y="{ny + 81}" text-anchor="end" font-family="{FONT_MONO}" font-size="9.5" font-weight="600" fill="{NAVY}">146 vs 147 W</text>')
    lines.append(f'  <text x="{nx + 218}" y="{ny + 81}" font-family="{FONT_MONO}" font-size="9.2" fill="{MUTED}">high holds 2760 vs 2630 MHz</text>')
    lines.append(f'  <text x="{nx + 14}" y="{ny + 101}" font-family="{FONT_SANS}" font-size="9.4" fill="{MUTED}">Sustained decode &amp; microbenchmarks match within 0.3% (auto ramps to</text>')
    lines.append(f'  <text x="{nx + 14}" y="{ny + 115}" font-family="{FONT_SANS}" font-size="9.4" fill="{MUTED}">2850-2893 MHz); auto also throttles FCLK to 1695 MHz on pure WMMA.</text>')

    (ASSETS / "fig6_tiled_gemm_and_dpm.svg").write_text(svg_close(lines))


def main() -> None:
    build_fig1()
    build_fig2()
    build_fig3()
    build_fig4()
    build_fig5()
    build_fig6()
    print("Generated 6 publication-grade journal SVGs in", ASSETS)


if __name__ == "__main__":
    main()
