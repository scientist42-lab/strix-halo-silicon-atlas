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


def esc(s: str) -> str:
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


def build_fig1() -> None:
    df_data = json.loads((RES / "df_mall_direct_counters.json").read_text())["cliff_sweep"]
    e1_data = json.loads((RES / "mall_bypass_and_gpu_tlb.json").read_text())["e1_mall_bypass"]["arms"]

    w, h = 1020, 440
    lines = svg_open(
        w, h,
        "Figure 1. Strix Halo 32 MiB MALL Direct Data Fabric Cliff and Selective Cache-Policy Retention",
        "Left: Direct amd_df 16x Coherent Slave counters (ev=0x005+k*0x40, um=0x20 vs 0x08, rr=1.00). Right: 16 MiB hot buffer read BW after 64 MiB interferer.",
    )

    # --- Panel A: Stacked bar chart of MALL Hit GB/s + DRAM Miss GB/s ---
    px, py, pw, ph = 64, 92, 430, 268
    lines.append(f'  <text x="{px}" y="{py - 12}" font-family="{FONT_SANS}" font-size="12" font-weight="600" fill="{SLATE}">A. Direct 32 MiB MALL Hit vs. LPDDR5X Miss Bandwidth (amd_df)</text>')
    ymax = 1050.0
    for tick in [0, 250, 500, 750, 1000]:
        ty = py + ph - (tick / ymax) * ph
        lines.append(f'  <line x1="{px}" y1="{ty:.1f}" x2="{px + pw}" y2="{ty:.1f}" stroke="{GRID}" stroke-width="1"/>')
        lines.append(f'  <text x="{px - 8}" y="{ty + 4:.1f}" text-anchor="end" font-family="{FONT_MONO}" font-size="10" fill="{MUTED}">{tick}</text>')
    lines.append(f'  <text x="18" y="{py + ph / 2:.1f}" transform="rotate(-90 18 {py + ph / 2:.1f})" text-anchor="middle" font-family="{FONT_SANS}" font-size="11" fill="{SLATE}">Bandwidth (GB/s)</text>')

    # Select 9 clean bars (drop 128M_NT duplicate visually to keep labels crisp, keep 8M..128M + 16M_NT)
    pts = [r for r in df_data if r["label"] != "128M_NT_BYPASS"]
    short_lbl = {
        "8M_CACHED": "8M", "16M_CACHED": "16M", "24M_CACHED": "24M", "32M_CACHED": "32M",
        "40M_CACHED": "40M", "48M_CACHED": "48M", "64M_CACHED": "64M", "128M_CACHED": "128M",
        "16M_NT_BYPASS": "16M NT",
    }
    bw = 30
    gap = (pw - len(pts) * bw) / (len(pts) + 1)
    # 256 GB/s LPDDR5X wire-peak dashed reference (label placed cleanly in white space above 128M/16M NT bars)
    y_wire = py + ph - (256.0 / ymax) * ph
    lines.append(f'  <line x1="{px}" y1="{y_wire:.1f}" x2="{px + pw}" y2="{y_wire:.1f}" stroke="{CRIMSON}" stroke-width="1.2" stroke-dasharray="4,3"/>')
    lines.append(f'  <text x="{px + pw - 2}" y="{y_wire - 24:.1f}" text-anchor="end" font-family="{FONT_MONO}" font-size="9.5" fill="{CRIMSON}">256 GB/s wire</text>')

    for i, r in enumerate(pts):
        bx = px + gap + i * (bw + gap)
        dram = r["df_dram_miss_gbs"]
        mall = r["df_mall_hit_gbs"]
        h_dram = (dram / ymax) * ph
        h_mall = (mall / ymax) * ph
        y_dram = py + ph - h_dram
        y_mall = y_dram - h_mall
        # DRAM bottom segment (Navy)
        if h_dram > 0.5:
            lines.append(f'  <rect x="{bx:.1f}" y="{y_dram:.1f}" width="{bw}" height="{h_dram:.1f}" fill="{NAVY}"/>')
        # MALL hit top segment (Teal)
        if h_mall > 0.5:
            lines.append(f'  <rect x="{bx:.1f}" y="{y_mall:.1f}" width="{bw}" height="{h_mall:.1f}" fill="{TEAL}"/>')
        # Hit% annotation above bar
        top_y = min(y_dram, y_mall) - 5
        hp = r["mall_hit_pct"]
        col = TEAL if hp > 50 else CRIMSON
        lines.append(f'  <text x="{bx + bw / 2:.1f}" y="{top_y:.1f}" text-anchor="middle" font-family="{FONT_MONO}" font-size="9" font-weight="600" fill="{col}">{hp:.0f}%</text>')
        lbl = short_lbl[r["label"]]
        lines.append(f'  <text x="{bx + bw / 2:.1f}" y="{py + ph + 15}" text-anchor="middle" font-family="{FONT_MONO}" font-size="9.5" fill="{SLATE}">{esc(lbl)}</text>')

    # Legend for Panel A
    ly = py + ph + 36
    lines.append(f'  <rect x="{px}" y="{ly}" width="11" height="11" fill="{TEAL}"/><text x="{px + 16}" y="{ly + 9}" font-family="{FONT_SANS}" font-size="10.2" fill="{SLATE}">MALL Hit BW (0x20 minus 0x08)</text>')
    lines.append(f'  <rect x="{px + 215}" y="{ly}" width="11" height="11" fill="{NAVY}"/><text x="{px + 231}" y="{ly + 9}" font-family="{FONT_SANS}" font-size="10.2" fill="{SLATE}">LPDDR5X Miss BW (um=0x08)</text>')
    lines.append(f'  <text x="{px}" y="{ly + 25}" font-family="{FONT_SANS}" font-size="10" fill="{MUTED}">Labels above bars show hardware MALL hit rate. 40 to 64 MiB retains 69 to 87% hits (thrash-resistant replacement).</text>')

    # --- Panel B: Horizontal bars for Selective MALL Retention ---
    bx0, by0, bw_max, bh_tot = 676, 92, 310, 290
    lines.append(f'  <text x="536" y="{by0 - 12}" font-family="{FONT_SANS}" font-size="12" font-weight="600" fill="{SLATE}">B. 16 MiB Hot Buffer BW After 64 MiB Interferer</text>')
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
    xmax = 860.0
    for tick in [0, 200, 400, 600, 800]:
        tx = bx0 + (tick / xmax) * bw_max
        lines.append(f'  <line x1="{tx:.1f}" y1="{by0}" x2="{tx:.1f}" y2="{by0 + bh_tot}" stroke="{GRID}" stroke-width="1"/>')
        lines.append(f'  <text x="{tx:.1f}" y="{by0 + bh_tot + 14}" text-anchor="middle" font-family="{FONT_MONO}" font-size="9.5" fill="{MUTED}">{tick}</text>')
    lines.append(f'  <text x="{bx0 + bw_max / 2:.1f}" y="{by0 + bh_tot + 30}" text-anchor="middle" font-family="{FONT_SANS}" font-size="10.5" fill="{SLATE}">Subsequent 16 MiB Hot Read Bandwidth (GB/s)</text>')

    row_h = bh_tot / len(pick_order)
    for i, (key, lbl, col) in enumerate(pick_order):
        a = arm_by_name[key]
        val = a["probe_gbs_med"]
        ry = by0 + i * row_h + 4
        bar_h = row_h - 8
        bar_w = (val / xmax) * bw_max
        lines.append(f'  <text x="{bx0 - 8}" y="{ry + bar_h / 2 + 3.5:.1f}" text-anchor="end" font-family="{FONT_SANS}" font-size="10.5" fill="{SLATE}">{esc(lbl)}</text>')
        lines.append(f'  <rect x="{bx0}" y="{ry:.1f}" width="{bar_w:.1f}" height="{bar_h:.1f}" rx="2" fill="{col}"/>')
        lines.append(f'  <text x="{bx0 + bar_w + 5:.1f}" y="{ry + bar_h / 2 + 3.5:.1f}" font-family="{FONT_MONO}" font-size="9.5" font-weight="600" fill="{col}">{val:.0f}</text>')

    (ASSETS / "fig1_memory_mall_hierarchy.svg").write_text(svg_close(lines))


def build_fig2() -> None:
    p1 = json.loads((RES / "mall_bypass_and_gpu_tlb.json").read_text())
    e2a = p1["e2a_tlb_sweep"]
    e2b = p1["e2b_allocators"]

    w, h = 1020, 415
    lines = svg_open(
        w, h,
        "Figure 2. Radeon 8060S (gfx1151) GPU TLB (UTCL1 / UTCL2) Reach and 2 GiB GTT Allocator Comparison",
        "Left: Serial pointer chase (data <= 256 KiB at 2 MiB stride, 100% GL2-resident) isolates pure UTCL1/UTCL2 translation cliffs. Right: 2 GiB GTT allocators.",
    )

    # --- Panel A: log2 VA span (1 MiB .. 4096 MiB) vs latency (ns) ---
    px, py, pw, ph = 66, 92, 480, 255
    lines.append(f'  <text x="{px}" y="{py - 12}" font-family="{FONT_SANS}" font-size="12" font-weight="600" fill="{SLATE}">A. GPU Pointer-Chase Latency vs. Virtual Address Span (hipMalloc 4 GiB)</text>')
    ymax = 620.0
    for tick in [0, 100, 200, 300, 400, 500, 600]:
        ty = py + ph - (tick / ymax) * ph
        lines.append(f'  <line x1="{px}" y1="{ty:.1f}" x2="{px + pw}" y2="{ty:.1f}" stroke="{GRID}" stroke-width="1"/>')
        lines.append(f'  <text x="{px - 8}" y="{ty + 4:.1f}" text-anchor="end" font-family="{FONT_MONO}" font-size="10" fill="{MUTED}">{tick}</text>')
    lines.append(f'  <text x="18" y="{py + ph / 2:.1f}" transform="rotate(-90 18 {py + ph / 2:.1f})" text-anchor="middle" font-family="{FONT_SANS}" font-size="11" fill="{SLATE}">Latency per Hop (ns)</text>')

    # X axis: log2(span_mb) from 0 (1M) to 12 (4096M)
    def x_of(mb: float) -> float:
        return px + (math.log2(mb) / 12.0) * pw

    def y_of(ns: float) -> float:
        return py + ph - (min(ns, ymax) / ymax) * ph

    for mb, lbl in [(1, "1M"), (4, "4M"), (16, "16M"), (64, "64M"), (256, "256M"), (1024, "1G"), (4096, "4G")]:
        tx = x_of(mb)
        lines.append(f'  <line x1="{tx:.1f}" y1="{py}" x2="{tx:.1f}" y2="{py + ph}" stroke="{GRID}" stroke-width="1"/>')
        lines.append(f'  <text x="{tx:.1f}" y="{py + ph + 16}" text-anchor="middle" font-family="{FONT_MONO}" font-size="9.5" fill="{SLATE}">{lbl}</text>')
    lines.append(f'  <text x="{px + pw / 2:.1f}" y="{py + ph + 33}" text-anchor="middle" font-family="{FONT_SANS}" font-size="10.5" fill="{SLATE}">Virtual Address Span (log2 scale)</text>')

    # Highlight UTCL1 (256M) and UTCL2 (2048M) cliffs
    for mb, text in [(256, "UTCL1 limit (128 x 2M = 256M)"), (2048, "UTCL2 limit (1024 x 2M = 2G)")]:
        cx = x_of(mb)
        lines.append(f'  <line x1="{cx:.1f}" y1="{py}" x2="{cx:.1f}" y2="{py + ph}" stroke="{TEAL}" stroke-width="1.2" stroke-dasharray="4,3"/>')
    lines.append(f'  <text x="{x_of(256) - 6:.1f}" y="{py + 14}" text-anchor="end" font-family="{FONT_SANS}" font-size="9.5" font-weight="600" fill="{TEAL}">UTCL1: 128 x 2M</text>')
    lines.append(f'  <text x="{x_of(2048) - 6:.1f}" y="{py + 142}" text-anchor="end" font-family="{FONT_SANS}" font-size="9.5" font-weight="600" fill="{TEAL}">UTCL2: 1024 x 2M</text>')

    # Plot 3 stride series
    series_cfg = [
        (4096, "Stride 4 KiB", CRIMSON),
        (65536, "Stride 64 KiB", OCHRE),
        (2097152, "Stride 2 MiB (data <= 256 KiB in GL2)", NAVY),
    ]
    for st, lbl, col in series_cfg:
        pts = sorted([r for r in e2a if r["stride_bytes"] == st], key=lambda x: x["span_mb"])
        coords = " ".join(f"{x_of(r['span_mb']):.1f},{y_of(r['lat_ns']):.1f}" for r in pts)
        lines.append(f'  <polyline fill="none" stroke="{col}" stroke-width="2.2" points="{coords}"/>')
        for r in pts:
            lines.append(f'  <circle cx="{x_of(r["span_mb"]):.1f}" cy="{y_of(r["lat_ns"]):.1f}" r="3.2" fill="{col}"/>')

    # Legend for Panel A
    ly = py + ph + 44
    lx = px
    for _, lbl, col in series_cfg:
        lines.append(f'  <line x1="{lx}" y1="{ly + 5}" x2="{lx + 16}" y2="{ly + 5}" stroke="{col}" stroke-width="2.5"/>')
        lines.append(f'  <text x="{lx + 21}" y="{ly + 9}" font-family="{FONT_SANS}" font-size="10.2" fill="{SLATE}">{esc(lbl)}</text>')
        lx += 115 if "4 KiB" in lbl else (125 if "64 KiB" in lbl else 200)

    # --- Panel B: 4-Allocator 2 GiB GTT Comparison ---
    bx, by, bw_max, bh = 696, 92, 290, 150
    lines.append(f'  <text x="586" y="{by - 12}" font-family="{FONT_SANS}" font-size="12" font-weight="600" fill="{SLATE}">B. 2 GiB GTT Allocators (2 MiB Stride Chase)</text>')
    lbl_map = {
        "hipMalloc_2G": ("hipMalloc (2 GiB)", TEAL),
        "hipHostMalloc_2G": ("hipHostMalloc", STEEL),
        "mmap_2M_THP_reg_2G": ("mmap THP + reg", OCHRE),
        "mmap_4K_reg_2G": ("mmap 4K + reg", CRIMSON),
    }
    xmax_ns = 190.0
    for tick in [0, 50, 100, 150]:
        tx = bx + (tick / xmax_ns) * bw_max
        lines.append(f'  <line x1="{tx:.1f}" y1="{by}" x2="{tx:.1f}" y2="{by + bh}" stroke="{GRID}" stroke-width="1"/>')
        lines.append(f'  <text x="{tx:.1f}" y="{by + bh + 14}" text-anchor="middle" font-family="{FONT_MONO}" font-size="9.5" fill="{MUTED}">{tick} ns</text>')

    rh = bh / len(e2b)
    for i, r in enumerate(e2b):
        lbl, col = lbl_map[r["name"]]
        val = r["lat_2g_2m_ns"]
        ry = by + i * rh + 6
        bar_h = rh - 12
        bar_w = (val / xmax_ns) * bw_max
        lines.append(f'  <text x="{bx - 8}" y="{ry + bar_h / 2 + 4:.1f}" text-anchor="end" font-family="{FONT_SANS}" font-size="10.5" fill="{SLATE}">{esc(lbl)}</text>')
        lines.append(f'  <rect x="{bx}" y="{ry:.1f}" width="{bar_w:.1f}" height="{bar_h:.1f}" rx="2" fill="{col}"/>')
        lines.append(f'  <text x="{bx + bar_w + 5:.1f}" y="{ry + bar_h / 2 + 4:.1f}" font-family="{FONT_MONO}" font-size="10" font-weight="600" fill="{col}">{val:.1f} ns</text>')

    # Clean data summary box below Panel B (no SaaS card, hairline academic note box)
    nx, ny, nw, nh = 582, 272, 414, 114
    lines.append(f'  <rect x="{nx}" y="{ny}" width="{nw}" height="{nh}" rx="4" fill="{BG_BOX}" stroke="{BORDER}" stroke-width="1"/>')
    lines.append(f'  <text x="{nx + 12}" y="{ny + 20}" font-family="{FONT_SANS}" font-size="10.5" font-weight="600" fill="{NAVY}">Full 40-CU Load Impact (hipMalloc 2 GiB GTT)</text>')
    lines.append(f'  <text x="{nx + 12}" y="{ny + 42}" font-family="{FONT_MONO}" font-size="10.5" fill="{SLATE}">Contiguous stream : 232.4 GB/s  (UTCL2 busy = 99.8%, hidden)</text>')
    lines.append(f'  <text x="{nx + 12}" y="{ny + 62}" font-family="{FONT_MONO}" font-size="10.5" fill="{CRIMSON}">720 KiB scatter   :   6.9 GB/s  (UTCL2 busy = 99.9%, 33.7x drop)</text>')
    lines.append(f'  <text x="{nx + 12}" y="{ny + 84}" font-family="{FONT_SANS}" font-size="10" fill="{MUTED}">hipMalloc maps true 2 MiB GPU PTEs (UTCL2 hit at 2 GiB = 75.5 ns);</text>')
    lines.append(f'  <text x="{nx + 12}" y="{ny + 99}" font-family="{FONT_SANS}" font-size="10" fill="{MUTED}">hipHostRegister falls back to finer PTEs (142 to 159 ns at 2 GiB).</text>')

    (ASSETS / "fig2_gpu_tlb_architecture.svg").write_text(svg_close(lines))


def build_fig3() -> None:
    p2 = json.loads((RES / "lds_and_wmma_roofline.json").read_text())
    e3 = p2["e3_lds_bank_conflicts"]
    e4a = p2["e4a_wmma_peak_vgpr"]

    w, h = 1020, 430
    lines = svg_open(
        w, h,
        "Figure 3. Compute Roofline (WMMA / SUDOT4 / VOPD), VGPR Spill Cliff, and LDS Bank-Conflict Cost Model",
        "Measured on 40-CU Radeon 8060S at sustained 2.90 GHz (131 W, 75 C, zero 15 s STAPM droop). Padding restores 0.0% LDS conflicts.",
    )

    # --- Panel A1 (Top Left): Peak Compute TFLOPS/TOPS ---
    ax, ay, aw, ah = 148, 92, 330, 140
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
    xmax_c = 128.0
    for tick in [0, 30, 60, 90, 120]:
        tx = ax + (tick / xmax_c) * aw
        lines.append(f'  <line x1="{tx:.1f}" y1="{ay}" x2="{tx:.1f}" y2="{ay + ah}" stroke="{GRID}" stroke-width="1"/>')
        lines.append(f'  <text x="{tx:.1f}" y="{ay + ah + 13}" text-anchor="middle" font-family="{FONT_MONO}" font-size="9.5" fill="{MUTED}">{tick}</text>')
    rh = ah / len(peaks)
    for i, (k, lbl, col, unit) in enumerate(peaks):
        v = e4_map[k]["tops"]
        ry = ay + i * rh + 3
        bh = rh - 6
        bw = (v / xmax_c) * aw
        lines.append(f'  <text x="{ax - 8}" y="{ry + bh / 2 + 3.5:.1f}" text-anchor="end" font-family="{FONT_SANS}" font-size="10.2" fill="{SLATE}">{esc(lbl)}</text>')
        lines.append(f'  <rect x="{ax}" y="{ry:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="2" fill="{col}"/>')
        lines.append(f'  <text x="{ax + bw + 5:.1f}" y="{ry + bh / 2 + 3.5:.1f}" font-family="{FONT_MONO}" font-size="9.5" font-weight="600" fill="{col}">{v:.1f} {unit}</text>')

    # --- Panel A2 (Bottom Left): BF16 WMMA VGPR Occupancy Plateau & Spill Cliff ---
    vx, vy, vw, vh = 66, 276, 412, 110
    lines.append(f'  <text x="24" y="{vy - 10}" font-family="{FONT_SANS}" font-size="11.5" font-weight="600" fill="{SLATE}">B. BF16 WMMA Throughput vs. VGPR Count (Flat Through 176 VGPRs)</text>')
    vg_pts = [
        e4_map["BF16_VGPR_acc1"], e4_map["BF16_VGPR_acc2"], e4_map["WMMA_BF16_acc4"],
        e4_map["BF16_VGPR_acc8"], e4_map["BF16_VGPR_acc12"], e4_map["BF16_VGPR_acc16"],
        e4_map["BF16_VGPR_acc20"], e4_map["BF16_VGPR_acc24"],
    ]
    for tick in [0, 20, 40, 60]:
        ty = vy + vh - (tick / 65.0) * vh
        lines.append(f'  <line x1="{vx}" y1="{ty:.1f}" x2="{vx + vw}" y2="{ty:.1f}" stroke="{GRID}" stroke-width="1"/>')
        lines.append(f'  <text x="{vx - 7}" y="{ty + 3.5:.1f}" text-anchor="end" font-family="{FONT_MONO}" font-size="9.5" fill="{MUTED}">{tick}</text>')
    lines.append(f'  <text x="18" y="{vy + vh / 2:.1f}" transform="rotate(-90 18 {vy + vh / 2:.1f})" text-anchor="middle" font-family="{FONT_SANS}" font-size="10" fill="{SLATE}">TFLOPS</text>')

    def x_vg(v: int) -> float:
        return vx + ((v - 16) / (208 - 16)) * vw

    def y_tf(tf: float) -> float:
        return vy + vh - (tf / 65.0) * vh

    for vg in [32, 64, 96, 128, 160, 192]:
        tx = x_vg(vg)
        lines.append(f'  <line x1="{tx:.1f}" y1="{vy}" x2="{tx:.1f}" y2="{vy + vh}" stroke="{GRID}" stroke-width="1"/>')
        lines.append(f'  <text x="{tx:.1f}" y="{vy + vh + 14}" text-anchor="middle" font-family="{FONT_MONO}" font-size="9.5" fill="{SLATE}">{vg}</text>')
    lines.append(f'  <text x="{vx + vw / 2:.1f}" y="{vy + vh + 29}" text-anchor="middle" font-family="{FONT_SANS}" font-size="10" fill="{SLATE}">VGPRs per Thread</text>')

    coords = " ".join(f"{x_vg(p['vgpr']):.1f},{y_tf(p['tops']):.1f}" for p in vg_pts)
    lines.append(f'  <polyline fill="none" stroke="{TEAL}" stroke-width="2.2" points="{coords}"/>')
    for p in vg_pts:
        col = CRIMSON if p["scratch"] > 0 else TEAL
        lines.append(f'  <circle cx="{x_vg(p["vgpr"]):.1f}" cy="{y_tf(p["tops"]):.1f}" r="3.5" fill="{col}"/>')
    p_spill = vg_pts[-1]
    lines.append(f'  <text x="{x_vg(p_spill["vgpr"]) - 8:.1f}" y="{y_tf(p_spill["tops"]) + 4:.1f}" text-anchor="end" font-family="{FONT_MONO}" font-size="9.5" font-weight="600" fill="{CRIMSON}">192 VGPR: 228 B spill (-50.5%)</text>')

    # --- Panel C (Right): LDS Bank-Conflict Curve (b32 / b64 / b128) ---
    lx, ly, lw, lh = 568, 92, 424, 255
    lines.append(f'  <text x="{lx - 26}" y="{ly - 12}" font-family="{FONT_SANS}" font-size="12" font-weight="600" fill="{SLATE}">C. LDS Bank-Conflict Bandwidth Scaling (40 CUs, 32 Banks)</text>')
    ymax_l = 9.0
    for tick in [0, 2, 4, 6, 8]:
        ty = ly + lh - (tick / ymax_l) * lh
        lines.append(f'  <line x1="{lx}" y1="{ty:.1f}" x2="{lx + lw}" y2="{ty:.1f}" stroke="{GRID}" stroke-width="1"/>')
        lines.append(f'  <text x="{lx - 8}" y="{ty + 4:.1f}" text-anchor="end" font-family="{FONT_MONO}" font-size="10" fill="{MUTED}">{tick}</text>')
    lines.append(f'  <text x="{lx - 34}" y="{ly + lh / 2:.1f}" transform="rotate(-90 {lx - 34} {ly + lh / 2:.1f})" text-anchor="middle" font-family="{FONT_SANS}" font-size="11" fill="{SLATE}">LDS Read Bandwidth (TB/s)</text>')

    ways_x = ["Clean (1x)", "2-way", "4-way", "8-way", "16-way", "Padded"]
    def x_way(idx: int) -> float:
        return lx + 24 + idx * ((lw - 48) / (len(ways_x) - 1))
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
        # Solid line through conflict sweep (idx 0..4), dashed jump to Padded (idx 5)
        main_pts = [p for p in pts if p[0] < 5]
        pad_pt = [p for p in pts if p[0] == 5][0]
        c_main = " ".join(f"{x_way(idx):.1f},{ly + lh - (e3_map[k] / ymax_l) * lh:.1f}" for idx, k in main_pts)
        lines.append(f'  <polyline fill="none" stroke="{col}" stroke-width="2.2" points="{c_main}"/>')
        # Dashed recovery to Padded
        last_idx, last_k = main_pts[-1]
        x1, y1 = x_way(last_idx), ly + lh - (e3_map[last_k] / ymax_l) * lh
        x2, y2 = x_way(5), ly + lh - (e3_map[pad_pt[1]] / ymax_l) * lh
        lines.append(f'  <line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{col}" stroke-width="1.5" stroke-dasharray="3,3"/>')
        for idx, k in pts:
            cx, cy = x_way(idx), ly + lh - (e3_map[k] / ymax_l) * lh
            lines.append(f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="3.4" fill="{col}"/>')

    # Legend for Panel C
    leg_y = ly + lh + 34
    for i, (lbl, col, _) in enumerate(lds_series):
        lyi = leg_y + i * 16
        lines.append(f'  <line x1="{lx}" y1="{lyi + 4}" x2="{lx + 18}" y2="{lyi + 4}" stroke="{col}" stroke-width="2.4"/>')
        lines.append(f'  <text x="{lx + 24}" y="{lyi + 8}" font-family="{FONT_SANS}" font-size="10.2" fill="{SLATE}">{esc(lbl)}</text>')
    lines.append(f'  <text x="{lx + 210}" y="{leg_y + 24}" font-family="{FONT_SANS}" font-size="9.3" fill="{MUTED}">Padded: +4B (b32), +8B (b64), +16B (b128)</text>')

    (ASSETS / "fig3_compute_lds_roofline.svg").write_text(svg_close(lines))


def build_fig4() -> None:
    """L0 Architecture Blueprint: All 13 ROCm 10.2 GPU PMU Blocks + Data Fabric (amd_df) + Host PMUs."""
    w, h = 1020, 465
    lines = svg_open(
        w, h,
        "Figure 4. Strix Halo Full-Stack Telemetry Architecture (ROCm 10.2 GPU PMU + Data Fabric + Zen 5 Host)",
        "Verified hardware PMC slot limits per pass [slots] and verified live/total raw counter counts (185/255 live, 0 errors across all 13 GPU blocks).",
    )

    def box(x: int, y: int, bw: int, bh: int, title: str, rows: list[str], accent: str) -> None:
        lines.append(f'  <rect x="{x}" y="{y}" width="{bw}" height="{bh}" rx="5" fill="{BG_BOX}" stroke="{accent}" stroke-width="1.4"/>')
        lines.append(f'  <rect x="{x}" y="{y}" width="{bw}" height="24" rx="5" fill="{accent}"/>')
        lines.append(f'  <rect x="{x}" y="{y + 18}" width="{bw}" height="6" fill="{accent}"/>')
        lines.append(f'  <text x="{x + 10}" y="{y + 16}" font-family="{FONT_SANS}" font-size="11" font-weight="600" fill="#ffffff">{esc(title)}</text>')
        for i, r in enumerate(rows):
            lines.append(f'  <text x="{x + 10}" y="{y + 42 + i * 16}" font-family="{FONT_MONO}" font-size="10" fill="{SLATE}">{esc(r)}</text>')

    def arrow(x1: int, y1: int, x2: int, y2: int, label: str = "") -> None:
        lines.append(f'  <line x1="{x1}" y1="{y1}" x2="{x2 - 6}" y2="{y2}" stroke="{SLATE}" stroke-width="1.5"/>')
        lines.append(f'  <polygon points="{x2},{y2} {x2 - 8},{y2 - 4} {x2 - 8},{y2 + 4}" fill="{SLATE}"/>')
        if label:
            lines.append(f'  <text x="{(x1 + x2) / 2:.1f}" y="{y1 - 5}" text-anchor="middle" font-family="{FONT_SANS}" font-size="9.5" fill="{MUTED}">{esc(label)}</text>')

    # Row 1: GPU Pipeline (3 boxes left-to-right + Data Fabric + LPDDR5X)
    box(24, 78, 220, 154, "1. GPU Front-End & Global", [
        "CPC   [2]  15/23  ME1, UTCL1",
        "CPF   [1]   1/1   Fetch busy",
        "SPI   [6]   1/16* SPI_BUSY",
        "GRBM  [2]  10/11  UTCL2, EA",
        "",
        "*15 SPI_CSN=0 (no DEBUG_PIPE)",
        "ATT/SQTT: LIVE, PC-Smp: NO",
    ], NAVY)

    box(268, 78, 232, 154, "2. Shader Core (20 WGP / 40 CU)", [
        "SQ    [8]  66/92  Stalls, VOPD",
        "SQG   [8]   6/9   WGP busy",
        "TA    [2]  12/15  Addr, stall",
        "TD    [2]   6/10  TC RAM stall",
        "",
        "SQ_WAIT_* / LDS: 1-cycle unit",
        "WMMA raw PMCs: 0 (use --att)",
    ], STEEL)

    box(524, 78, 238, 154, "3. GPU Cache & External Agent", [
        "TCP   [4]  15/15  L0 32K/CU",
        "GL1C  [4]  17/22  L1 1M, Lat",
        "GL1A  [2]   2/2   Ret arbiter",
        "GL2C  [4]  18/22  GL2 2M (#2352 OK)",
        "GCEA  [2]  16/17  32B/64B beats",
        "",
        "Upstream of MALL (DRAM = all)",
    ], TEAL)

    box(786, 78, 210, 154, "4. Data Fabric & 32M MALL", [
        "amd_df (16x CS, 2M/CS)",
        "ev=0x005+k*0x40:",
        "  um=0x20 : Total CS (64B)",
        "  um=0x08 : LPDDR5X Miss",
        "Hit% = 1 - (0x08 / 0x20)",
        "",
        "amd_umc 0..15: BIOS-gated 0",
    ], OCHRE)

    arrow(244, 155, 268, 155)
    arrow(500, 155, 524, 155)
    arrow(762, 155, 786, 155)

    # Row 2: Host / Zen 5 / IOMMU / Tooling Matrix
    box(24, 264, 310, 174, "5. Zen 5 Host & Uncore PMUs (Linux 7.3.9)", [
        "cpu (Zen 5)  : 5/6 GP PMCs (nmi_wd=1)",
        "amd_l3       : 2x32M L3 hit & Xi latency",
        "ibs_fetch/op : live mmap sample rings",
        "amd_iommu_0  : GTT DMA PTE hit/miss",
        "power / core : RAPL pkg (incl. GFX!) & core",
        "gpu_metrics  : v3.0 264B zero-sudo SMU",
        "Fine-grain   : 423 ns 1-way atomic handoff",
        "XDNA2 NPU    : PCI c7:00.1 (no firmware)",
    ], SLATE)

    box(358, 264, 310, 174, "6. ROCm 10.2 Profiling Support Matrix", [
        "--kernel-trace   : LIVE (0 overhead gaps)",
        "--hip-graph-trace: LIVE (graph launch cnt)",
        "--pmc (app rep.) : LIVE (185/255, 0 errs)",
        "  *use GGML_CUDA_DISABLE_GRAPHS=1",
        "--att (SQTT)     : LIVE (ISA + stall cyc)",
        "--pc-sampling    : UNSUPPORTED (#3428)",
        "--replay-mode krn: SIGABRT (rc=-6)",
        "--spm-beta       : SIGABRT (rc=-6)",
    ], NAVY)

    box(692, 264, 304, 174, "7. Key Verified Silicon Laws (gfx1151)", [
        "MALL bypass : `dlc` bit (95-103% ret.)",
        "Dirty store : cached write -> 95 GB/s",
        "CPU share   : 16T CPU evicts GPU MALL",
        "GPU TLB     : UTCL1=128, UTCL2=1024 (2M)",
        "LDS peak    : b64 8.26 TB/s (+8B pad)",
        "WMMA peak   : 56.5 TF/s BF16, 109 IU4",
        "VGPR wall   : flat <=176, spill -50.5%",
        "CPU vs GPU  : Zen 5 wins <=256K..1M",
    ], TEAL)

    (ASSETS / "fig4_rocm102_pmu_map.svg").write_text(svg_close(lines))


def build_fig5() -> None:
    """Fine-Grain UMA / Zen 5 AVX-512 Crossover and NemoChonk-95B Real-Workload Forensics."""
    p3 = json.loads((RES / "uma_coherence_and_special_pmus.json").read_text())
    nemo = json.loads((RES / "nemochonk_95b_forensics.json").read_text())
    cross = p3["e5b_cpu_gpu_crossover"]

    w, h = 1020, 468
    lines = svg_open(
        w, h,
        "Figure 5. Fine-Grain UMA / Zen 5 AVX-512 Crossover and 95B MoE LLM Hardware Forensics",
        "Left: Single Zen 5 AVX-512 core vs. Radeon 8060S sync/async kernel latency + 423 ns coherent handoff. Right: NemoChonk-95B (54 GB GGUF) dispatch gaps & stalls.",
    )

    # --- Panel A (Left): Log-Log Crossover Chart (1 KiB .. 4 MiB vs. 0.002 .. 45 us) ---
    px, py, pw, ph = 68, 94, 434, 286
    lines.append(f'  <text x="24" y="{py - 13}" font-family="{FONT_SANS}" font-size="12" font-weight="600" fill="{SLATE}">A. Zen 5 AVX-512 (1T) vs. Radeon 8060S Launch Latency</text>')

    log_y_min, log_y_max = math.log10(0.002), math.log10(55.0)
    def y_us(us: float) -> float:
        lv = math.log10(max(us, 0.002))
        return py + ph - ((lv - log_y_min) / (log_y_max - log_y_min)) * ph

    sizes = [r["bytes"] for r in cross]
    log_x_min, log_x_max = math.log2(min(sizes)), math.log2(max(sizes))
    def x_sz(b: int) -> float:
        return px + ((math.log2(b) - log_x_min) / (log_x_max - log_x_min)) * pw

    for tick, lbl in [(0.01, "0.01"), (0.1, "0.1"), (1.0, "1"), (10.0, "10")]:
        ty = y_us(tick)
        lines.append(f'  <line x1="{px}" y1="{ty:.1f}" x2="{px + pw}" y2="{ty:.1f}" stroke="{GRID}" stroke-width="1"/>')
        lines.append(f'  <text x="{px - 8}" y="{ty + 4:.1f}" text-anchor="end" font-family="{FONT_MONO}" font-size="10" fill="{MUTED}">{lbl}</text>')
    lines.append(f'  <text x="18" y="{py + ph / 2:.1f}" transform="rotate(-90 18 {py + ph / 2:.1f})" text-anchor="middle" font-family="{FONT_SANS}" font-size="11" fill="{SLATE}">Execution Latency (us, log scale)</text>')

    sz_labels = {1024: "1K", 4096: "4K", 16384: "16K", 65536: "64K", 262144: "256K", 1048576: "1M", 4194304: "4M"}
    for b in sizes:
        tx = x_sz(b)
        lines.append(f'  <line x1="{tx:.1f}" y1="{py}" x2="{tx:.1f}" y2="{py + ph}" stroke="{GRID}" stroke-width="1"/>')
        lines.append(f'  <text x="{tx:.1f}" y="{py + ph + 16}" text-anchor="middle" font-family="{FONT_MONO}" font-size="9.5" fill="{SLATE}">{sz_labels[b]}</text>')
    lines.append(f'  <text x="{px + pw / 2:.1f}" y="{py + ph + 33}" text-anchor="middle" font-family="{FONT_SANS}" font-size="10.5" fill="{SLATE}">Tensor Size (RMSNorm + Dot Reduction, log2 scale)</text>')

    # Coherent UMA 423.2 ns one-way reference line (label placed in open lower-right whitespace)
    y_coh = y_us(0.4232)
    lines.append(f'  <line x1="{px}" y1="{y_coh:.1f}" x2="{px + pw}" y2="{y_coh:.1f}" stroke="{OCHRE}" stroke-width="1.3" stroke-dasharray="4,3"/>')
    lines.append(f'  <text x="{px + pw - 6}" y="{y_coh + 15:.1f}" text-anchor="end" font-family="{FONT_MONO}" font-size="9.5" font-weight="600" fill="{OCHRE}">UMA atomic: 0.423 us (19x vs sync)</text>')

    # Plot 3 series
    a_series = [
        ("gpu_sync_us", "GPU Sync", CRIMSON),
        ("gpu_async_us", "GPU Async", STEEL),
        ("cpu_avx512_1t_us", "Zen 5 AVX-512 (1T)", TEAL),
    ]
    for key, lbl, col in a_series:
        coords = " ".join(f"{x_sz(r['bytes']):.1f},{y_us(r[key]):.1f}" for r in cross)
        lines.append(f'  <polyline fill="none" stroke="{col}" stroke-width="2.3" points="{coords}"/>')
        for r in cross:
            lines.append(f'  <circle cx="{x_sz(r["bytes"]):.1f}" cy="{y_us(r[key]):.1f}" r="3.4" fill="{col}"/>')

    # Annotate crossover thresholds cleanly in open whitespace
    x_256k = x_sz(262144)
    x_1m = x_sz(1048576)
    lines.append(f'  <line x1="{x_256k:.1f}" y1="{py}" x2="{x_256k:.1f}" y2="{py + ph}" stroke="{TEAL}" stroke-width="1" stroke-dasharray="2,3"/>')
    lines.append(f'  <line x1="{x_1m:.1f}" y1="{py + 22}" x2="{x_1m:.1f}" y2="{py + ph}" stroke="{CRIMSON}" stroke-width="1" stroke-dasharray="2,3"/>')
    lines.append(f'  <text x="{x_256k - 6:.1f}" y="{py + 14}" text-anchor="end" font-family="{FONT_SANS}" font-size="9.5" font-weight="600" fill="{TEAL}">CPU wins &lt;=256K (async)</text>')
    lines.append(f'  <text x="{x_1m - 6:.1f}" y="{y_us(10.1) - 10:.1f}" text-anchor="end" font-family="{FONT_SANS}" font-size="9.5" font-weight="600" fill="{CRIMSON}">&lt;=1M (sync)</text>')

    # Legend for Panel A (generous spacing, zero overlap)
    ly_a = py + ph + 48
    leg_positions = [(px, "GPU Sync (hipDeviceSynchronize)", CRIMSON), (px + 206, "GPU Async", STEEL), (px + 296, "Zen 5 AVX-512 (1T)", TEAL)]
    for lx_i, lbl, col in leg_positions:
        lines.append(f'  <line x1="{lx_i}" y1="{ly_a + 4}" x2="{lx_i + 14}" y2="{ly_a + 4}" stroke="{col}" stroke-width="2.4"/>')
        lines.append(f'  <text x="{lx_i + 19}" y="{ly_a + 8}" font-family="{FONT_SANS}" font-size="9.8" fill="{SLATE}">{esc(lbl)}</text>')

    # --- Panel B1 (Top Right): NemoChonk-95B Inter-Kernel Dispatch Gap Overhead (% of active GPU time) ---
    bx, by, bw_max, bh1 = 638, 94, 344, 114
    lines.append(f'  <text x="536" y="{by - 13}" font-family="{FONT_SANS}" font-size="12" font-weight="600" fill="{SLATE}">B. NemoChonk-95B (54 GB) Dispatch Gap Overhead (% Active GPU)</text>')

    regimes = [
        ("Decode tg16", nemo["decode_tg16"]["trace_summary"]),
        ("Prefill pp512", nemo["prefill_pp512"]["trace_summary"]),
        ("MTP dmax=2", nemo["mtp_dmax2"]["trace_summary"]),
    ]
    xmax_pct = 27.0
    for tick in [0, 5, 10, 15, 20, 25]:
        tx = bx + (tick / xmax_pct) * bw_max
        lines.append(f'  <line x1="{tx:.1f}" y1="{by}" x2="{tx:.1f}" y2="{by + bh1}" stroke="{GRID}" stroke-width="1"/>')
        lines.append(f'  <text x="{tx:.1f}" y="{by + bh1 + 13}" text-anchor="middle" font-family="{FONT_MONO}" font-size="9.5" fill="{MUTED}">{tick}%</text>')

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
        lines.append(f'  <text x="{bx - 8}" y="{ry + bar_h / 2 + 3.5:.1f}" text-anchor="end" font-family="{FONT_SANS}" font-size="10.5" fill="{SLATE}">{esc(lbl)}</text>')
        if w1 > 0.5:
            lines.append(f'  <rect x="{bx}" y="{ry:.1f}" width="{w1:.1f}" height="{bar_h:.1f}" fill="{NAVY}"/>')
        if w2 > 0.5:
            lines.append(f'  <rect x="{bx + w1:.1f}" y="{ry:.1f}" width="{w2:.1f}" height="{bar_h:.1f}" fill="{CRIMSON}"/>')
        lines.append(f'  <text x="{bx + w1 + w2 + 6:.1f}" y="{ry + bar_h / 2 + 3.5:.1f}" font-family="{FONT_MONO}" font-size="9.3" font-weight="600" fill="{SLATE}">{tot_pct:.1f}% ({gr_pct:.0f}% graph)</text>')

    # Legend for Panel B1
    ly_b1 = by + bh1 + 25
    lines.append(f'  <rect x="{bx}" y="{ly_b1}" width="10" height="10" fill="{NAVY}"/><text x="{bx + 15}" y="{ly_b1 + 9}" font-family="{FONT_SANS}" font-size="9.8" fill="{SLATE}">&lt;10 us AQL/graph gaps</text>')
    lines.append(f'  <rect x="{bx + 158}" y="{ly_b1}" width="10" height="10" fill="{CRIMSON}"/><text x="{bx + 173}" y="{ly_b1 + 9}" font-family="{FONT_SANS}" font-size="9.8" fill="{SLATE}">10-50 us eager launch gaps</text>')

    # --- Panel B2 (Bottom Right): Live ATT ISA Stalls, UTCL2 Pressure & Prefill LDS Bank Conflicts ---
    b2x, b2y, b2w, b2h = 536, 286, 456, 156
    lines.append(f'  <text x="{b2x}" y="{b2y - 12}" font-family="{FONT_SANS}" font-size="11.8" font-weight="600" fill="{SLATE}">C. Verified Hardware Bottlenecks (ATT ISA Stalls, UTCL2, LDS)</text>')

    # Extract exact metrics from JSON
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
    lbl_x = b2x + 168
    bar_max_w = 170.0
    row_h2 = b2h / len(bars_b2)
    for i, (lbl, pct, val_txt, col) in enumerate(bars_b2):
        ry = b2y + i * row_h2 + 3
        bh = row_h2 - 7
        bw_i = (pct / 100.0) * bar_max_w
        lines.append(f'  <text x="{lbl_x - 8}" y="{ry + bh / 2 + 3.5:.1f}" text-anchor="end" font-family="{FONT_SANS}" font-size="10" fill="{SLATE}">{esc(lbl)}</text>')
        lines.append(f'  <rect x="{lbl_x}" y="{ry:.1f}" width="{bar_max_w:.1f}" height="{bh:.1f}" rx="2" fill="{BG_BOX}" stroke="{GRID}" stroke-width="0.8"/>')
        lines.append(f'  <rect x="{lbl_x}" y="{ry:.1f}" width="{bw_i:.1f}" height="{bh:.1f}" rx="2" fill="{col}"/>')
        lines.append(f'  <text x="{lbl_x + bar_max_w + 7:.1f}" y="{ry + bh / 2 + 3.5:.1f}" font-family="{FONT_MONO}" font-size="9.2" font-weight="600" fill="{col}">{esc(val_txt)}</text>')

    (ASSETS / "fig5_uma_and_llm_forensics.svg").write_text(svg_close(lines))


def main() -> None:
    build_fig1()
    build_fig2()
    build_fig3()
    build_fig4()
    build_fig5()
    print("Generated 5 journal SVGs in", ASSETS)


if __name__ == "__main__":
    main()
