#!/usr/bin/env python3
"""Build self-contained interactive GitHub Pages Web Atlas (docs/index.html) from results/*.json + assets/*.svg."""
from __future__ import annotations

import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
ASSETS = ROOT / "assets"
DOCS = ROOT / "docs"


def esc(s: object) -> str:
    return html.escape(str(s), quote=True)


def load_svg_inline(name: str) -> str:
    txt = (ASSETS / name).read_text(encoding="utf-8").strip()
    # Make responsive while preserving viewBox aspect ratio
    txt = txt.replace("<svg ", '<svg class="atlas-svg" role="img" ', 1)
    return txt


def build_mall_tables(df_json: dict, bypass_json: dict) -> tuple[str, str]:
    rows_cliff = []
    for r in df_json["cliff_sweep"]:
        hit = r["mall_hit_pct"]
        cls = "status--pass" if hit >= 60 else "status--fail"
        rows_cliff.append(
            f"<tr>"
            f"<td><code>{esc(r['label'])}</code></td>"
            f"<td class='num'>{r['kernel_gbs']:.1f}</td>"
            f"<td class='num'>{r['df_cs_total_gbs']:.1f}</td>"
            f"<td class='num'>{r['df_dram_miss_gbs']:.1f}</td>"
            f"<td class='num'>{r['df_mall_hit_gbs']:.1f}</td>"
            f"<td class='num'><span class='status {cls}'>{hit:.2f}%</span></td>"
            f"<td class='num'>{r['min_rr']:.2f}</td>"
            f"</tr>"
        )
    tbl_cliff = "\n".join(rows_cliff)

    rows_arms = []
    for a in bypass_json["e1_mall_bypass"]["arms"]:
        bw = a["probe_gbs_med"]
        ret = a.get("mall_retention_pct")
        if ret is None:
            ret_str = "100.0%" if a["name"] == "ARM0_NONE_MALL_HOT" else "n/a"
            cls = "status--info"
        else:
            ret_str = f"{ret:.1f}%"
            cls = "status--pass" if ret >= 85 else ("status--fail" if ret < -5 else "status--warn")
        gl1 = f"{a['probe_gl1_lat_ns']:.1f}" if a.get("probe_gl1_lat_ns") else "n/a"
        ea = f"{a['probe_ea_stall_to_busy']:.2f}" if a.get("probe_ea_stall_to_busy") else "n/a"
        inter = f"{a['inter_gbs_med']:.1f}" if a.get("inter_gbs_med") is not None else "host"
        rows_arms.append(
            f"<tr>"
            f"<td><code>{esc(a['name'])}</code></td>"
            f"<td class='num'>{inter}</td>"
            f"<td class='num'>{bw:.1f}</td>"
            f"<td class='num'><span class='status {cls}'>{ret_str}</span></td>"
            f"<td class='num'>{gl1}</td>"
            f"<td class='num'>{ea}</td>"
            f"</tr>"
        )
    tbl_arms = "\n".join(rows_arms)
    return tbl_cliff, tbl_arms


def build_tlb_table(p1: dict) -> str:
    rows = []
    for r in p1["e2b_allocators"]:
        lat2g = r["lat_2g_2m_ns"]
        cls = "status--pass" if lat2g < 95 else "status--warn"
        pte_mis = int(r["iommu_delta"]["pte_mis"])
        rows.append(
            f"<tr>"
            f"<td><code>{esc(r['name'])}</code></td>"
            f"<td class='num'>{r['stream_2g_gbs']:.1f}</td>"
            f"<td class='num'>{r['stream_utcl2_pct']:.1f}%</td>"
            f"<td class='num'>{r['scatter_720k_gbs']:.1f}</td>"
            f"<td class='num'>{r['lat_512m_64k_ns']:.1f}</td>"
            f"<td class='num'><span class='status {cls}'>{lat2g:.1f} ns</span></td>"
            f"<td class='num'>{pte_mis:,}</td>"
            f"</tr>"
        )
    return "\n".join(rows)


def build_compute_tables(p2: dict) -> tuple[str, str]:
    e4_map = {r["label"]: r for r in p2["e4a_wmma_peak_vgpr"]}
    picks = [
        ("WMMA_IU4_acc4", "WMMA INT4 (16x16x16 -> i32)", "TOPS", "91.8%"),
        ("WMMA_BF16_acc4", "WMMA BF16 (16x16x16 -> f32)", "TFLOPS", "95.1%"),
        ("WMMA_IU8_acc4", "WMMA INT8 (16x16x16 -> i32)", "TOPS", "92.4%"),
        ("WMMA_FP16_acc4", "WMMA FP16 (16x16x16 -> f32)", "TFLOPS", "91.8%"),
        ("SDOT4_INT8", "SUDOT4 INT8 (v_dot4_i32_iu8)", "TOPS", "n/a"),
        ("VOPD_FP32_FMA", "VOPD Dual-Issue FP32 FMA", "TFLOPS", "100% dual"),
    ]
    rows_peak = []
    for k, name, unit, pct in picks:
        r = e4_map[k]
        rows_peak.append(
            f"<tr>"
            f"<td>{esc(name)}</td>"
            f"<td class='num'><strong>{r['tops']:.2f}</strong> {unit}</td>"
            f"<td class='num'>{pct}</td>"
            f"<td class='num'>{r['vgpr']}</td>"
            f"<td class='num'>{r['scratch']} B</td>"
            f"<td class='num'>{r['waves_per_cu']:.1f}</td>"
            f"</tr>"
        )

    rows_cross = []
    for r in p2["e4b_gemm_crossover"]:
        s_ms = r["sdot4_ms"]
        w_ms = r["iu8_ms"]
        ratio = s_ms / w_ms
        win = "WMMA-IU8" if w_ms < s_ms else "SUDOT4"
        cls = "status--pass" if win == "WMMA-IU8" else "status--info"
        rows_cross.append(
            f"<tr>"
            f"<td class='num'><code>M = {r['M']}</code></td>"
            f"<td class='num'>{s_ms:.3f} ms</td>"
            f"<td class='num'>{w_ms:.3f} ms</td>"
            f"<td class='num'>{ratio:.2f}x</td>"
            f"<td><span class='status {cls}'>{win}</span></td>"
            f"</tr>"
        )
    return "\n".join(rows_peak), "\n".join(rows_cross)


def main() -> None:
    df_json = json.loads((RES / "df_mall_direct_counters.json").read_text(encoding="utf-8"))
    p1_json = json.loads((RES / "mall_bypass_and_gpu_tlb.json").read_text(encoding="utf-8"))
    p2_json = json.loads((RES / "lds_and_wmma_roofline.json").read_text(encoding="utf-8"))
    cat_json = json.loads((RES / "pmu_255_catalog.json").read_text(encoding="utf-8"))

    svg1 = load_svg_inline("fig1_memory_mall_hierarchy.svg")
    svg2 = load_svg_inline("fig2_gpu_tlb_architecture.svg")
    svg3 = load_svg_inline("fig3_compute_lds_roofline.svg")
    svg4 = load_svg_inline("fig4_rocm102_pmu_map.svg")
    svg5 = load_svg_inline("fig5_uma_and_llm_forensics.svg")

    tbl_cliff, tbl_arms = build_mall_tables(df_json, p1_json)
    tbl_tlb = build_tlb_table(p1_json)
    tbl_peak, tbl_cross = build_compute_tables(p2_json)

    # Compact counter payload for client-side search/filter (escape </script> safely)
    client_counters = [
        {
            "n": c["name"],
            "b": c["block"],
            "e": c["event"],
            "s": c["slot_limit"],
            "st": c["status"],
            "p": c["provenance"],
            "d": c["description"].replace("\\|", "|"),
            "bl": c["yaml_blank"],
        }
        for c in cat_json["counters"]
    ]
    client_blocks = [
        {"b": b["block"], "t": b["total"], "l": b["verified_live"], "s": b["slot_limit"]}
        for b in cat_json["blocks"]
    ]
    payload_json = json.dumps({"blocks": client_blocks, "counters": client_counters}, separators=(",", ":")).replace("</", "<\\/")

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>AMD Strix Halo (gfx1151) Live-Silicon Microarchitecture &amp; ROCm 10.2 PMU Atlas</title>
  <meta name="description" content="Direct live-silicon characterization of AMD Strix Halo (Radeon 8060S gfx1151 + Zen 5): direct 32 MiB MALL amd_df counters, GPU TLB, 8.26 TB/s LDS, WMMA roofline, UMA coherence, and all 255 ROCm 10.2 GPU counters.">
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600;700&family=Instrument+Serif:ital@0;1&display=swap" rel="stylesheet">
  <style>
    :root {{
      --font-display: 'Instrument Serif', Georgia, serif;
      --font-body: 'IBM Plex Sans', -apple-system, BlinkMacSystemFont, sans-serif;
      --font-mono: 'IBM Plex Mono', ui-monospace, SFMono-Regular, Menlo, monospace;

      --bg: #f6f8fb;
      --bg-dot: rgba(30, 58, 95, 0.09);
      --surface: #ffffff;
      --surface-elevated: #ffffff;
      --surface-recessed: #eef2f7;
      --border: rgba(15, 23, 42, 0.10);
      --border-bright: rgba(15, 23, 42, 0.20);
      --text: #0f172a;
      --text-secondary: #334155;
      --text-dim: #64748b;

      --navy: #1e3a5f;
      --navy-dim: rgba(30, 58, 95, 0.08);
      --teal: #0f766e;
      --teal-dim: rgba(15, 118, 110, 0.10);
      --steel: #2b6cb0;
      --steel-dim: rgba(43, 108, 176, 0.10);
      --ochre: #b45309;
      --ochre-dim: rgba(180, 83, 9, 0.10);
      --crimson: #991b1b;
      --crimson-dim: rgba(153, 27, 27, 0.10);
      --accent: var(--navy);
      --accent-dim: var(--navy-dim);
      --shadow-sm: 0 1px 2px rgba(15, 23, 42, 0.05);
      --shadow-md: 0 4px 18px rgba(15, 23, 42, 0.07), 0 1px 3px rgba(15, 23, 42, 0.04);
    }}

    @media (prefers-color-scheme: dark) {{
      :root:not([data-theme="light"]) {{
        --bg: #0c121b;
        --bg-dot: rgba(148, 163, 184, 0.11);
        --surface: #131c29;
        --surface-elevated: #182334;
        --surface-recessed: #0e1622;
        --border: rgba(148, 163, 184, 0.14);
        --border-bright: rgba(148, 163, 184, 0.28);
        --text: #edf2f7;
        --text-secondary: #cbd5e1;
        --text-dim: #94a3b8;

        --navy: #60a5fa;
        --navy-dim: rgba(96, 165, 250, 0.14);
        --teal: #2dd4bf;
        --teal-dim: rgba(45, 212, 191, 0.13);
        --steel: #7dd3fc;
        --steel-dim: rgba(125, 211, 252, 0.12);
        --ochre: #f59e0b;
        --ochre-dim: rgba(245, 158, 11, 0.14);
        --crimson: #f87171;
        --crimson-dim: rgba(248, 113, 113, 0.14);
        --accent: #2dd4bf;
        --accent-dim: rgba(45, 212, 191, 0.13);
        --shadow-sm: 0 1px 2px rgba(0, 0, 0, 0.30);
        --shadow-md: 0 6px 22px rgba(0, 0, 0, 0.38);
      }}
    }}

    :root[data-theme="dark"] {{
      --bg: #0c121b;
      --bg-dot: rgba(148, 163, 184, 0.11);
      --surface: #131c29;
      --surface-elevated: #182334;
      --surface-recessed: #0e1622;
      --border: rgba(148, 163, 184, 0.14);
      --border-bright: rgba(148, 163, 184, 0.28);
      --text: #edf2f7;
      --text-secondary: #cbd5e1;
      --text-dim: #94a3b8;
      --navy: #60a5fa;
      --navy-dim: rgba(96, 165, 250, 0.14);
      --teal: #2dd4bf;
      --teal-dim: rgba(45, 212, 191, 0.13);
      --steel: #7dd3fc;
      --steel-dim: rgba(125, 211, 252, 0.12);
      --ochre: #f59e0b;
      --ochre-dim: rgba(245, 158, 11, 0.14);
      --crimson: #f87171;
      --crimson-dim: rgba(248, 113, 113, 0.14);
      --accent: #2dd4bf;
      --accent-dim: rgba(45, 212, 191, 0.13);
      --shadow-sm: 0 1px 2px rgba(0, 0, 0, 0.30);
      --shadow-md: 0 6px 22px rgba(0, 0, 0, 0.38);
    }}

    *, *::before, *::after {{ box-sizing: border-box; }}

    html {{ scroll-behavior: smooth; }}

    body {{
      margin: 0;
      padding: 28px 36px 72px;
      font-family: var(--font-body);
      font-size: 15px;
      line-height: 1.62;
      color: var(--text);
      background-color: var(--bg);
      background-image:
        radial-gradient(ellipse at 72% 0%, var(--teal-dim) 0%, transparent 48%),
        radial-gradient(circle, var(--bg-dot) 1px, transparent 1px);
      background-size: 100% 100%, 24px 24px;
      overflow-wrap: break-word;
    }}

    a {{ color: var(--teal); text-decoration: underline; text-underline-offset: 2px; }}
    a:hover {{ color: var(--navy); }}

    code {{
      font-family: var(--font-mono);
      font-size: 0.86em;
      background: var(--navy-dim);
      color: var(--navy);
      padding: 1px 5px;
      border-radius: 4px;
    }}

    /* --- Layout: Sticky Sidebar TOC + Main --- */
    .wrap {{
      max-width: 1340px;
      margin: 0 auto;
      display: grid;
      grid-template-columns: 196px 1fr;
      gap: 0 38px;
    }}
    .wrap > *, .grid > *, .laws-grid > *, .split-grid > *, .hero-metrics > * {{ min-width: 0; }}
    .main {{ min-width: 0; }}

    .toc {{
      position: sticky;
      top: 24px;
      align-self: start;
      padding: 14px 0;
      grid-row: 1 / -1;
      max-height: calc(100dvh - 48px);
      overflow-y: auto;
    }}
    .toc::-webkit-scrollbar {{ width: 3px; }}
    .toc::-webkit-scrollbar-thumb {{ background: var(--border-bright); border-radius: 2px; }}

    .toc-title {{
      font-family: var(--font-mono);
      font-size: 10px;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 1.6px;
      color: var(--text-dim);
      padding: 0 0 10px;
      margin-bottom: 8px;
      border-bottom: 1px solid var(--border);
    }}
    .toc a {{
      display: block;
      font-size: 12.5px;
      color: var(--text-dim);
      text-decoration: none;
      padding: 5px 10px;
      border-radius: 5px;
      border-left: 2px solid transparent;
      transition: background 0.15s ease, color 0.15s ease, border-color 0.15s ease;
      line-height: 1.38;
      margin-bottom: 2px;
    }}
    .toc a:hover {{ color: var(--text); background: var(--surface); }}
    .toc a.active {{ color: var(--text); font-weight: 600; border-left-color: var(--teal); background: var(--surface); }}

    .toc-actions {{
      margin-top: 16px;
      padding-top: 14px;
      border-top: 1px solid var(--border);
      display: flex;
      flex-direction: column;
      gap: 8px;
    }}
    .btn-ghost {{
      appearance: none;
      border: 1px solid var(--border-bright);
      background: var(--surface);
      color: var(--text-secondary);
      font-family: var(--font-mono);
      font-size: 11px;
      padding: 6px 10px;
      border-radius: 6px;
      cursor: pointer;
      text-align: left;
      text-decoration: none;
      transition: border-color 0.15s ease, color 0.15s ease;
    }}
    .btn-ghost:hover {{ border-color: var(--teal); color: var(--text); }}

    /* --- Hero & Cards --- */
    .ve-card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 20px 24px;
      box-shadow: var(--shadow-sm);
    }}
    .ve-card--hero {{
      background: color-mix(in srgb, var(--surface) 93%, var(--navy) 7%);
      border: 1px solid color-mix(in srgb, var(--border) 55%, var(--navy) 45%);
      box-shadow: var(--shadow-md);
      padding: 28px 30px;
      margin-bottom: 28px;
    }}
    .ve-card--recessed {{
      background: var(--surface-recessed);
      border: 1px solid var(--border);
      box-shadow: none;
    }}

    .hero-eyebrow {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      margin-bottom: 12px;
    }}
    .hero-theme-btn {{
      display: none;
    }}
    .spec-strip {{
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
    }}
    .spec-pill {{
      font-family: var(--font-mono);
      font-size: 11px;
      color: var(--text-secondary);
      background: var(--surface);
      border: 1px solid var(--border-bright);
      padding: 3px 8px;
      border-radius: 5px;
    }}

    h1 {{
      font-family: var(--font-display);
      font-size: clamp(32px, 4.2vw, 46px);
      font-weight: 400;
      line-height: 1.1;
      letter-spacing: -0.01em;
      margin: 0 0 12px;
      color: var(--text);
    }}
    h1 code {{
      font-size: 0.64em;
      vertical-align: 0.1em;
      padding: 2px 9px;
      font-weight: 500;
    }}
    h2 code {{
      font-size: 0.70em;
      vertical-align: 0.06em;
      padding: 1px 7px;
      font-weight: 500;
    }}
    .lead {{
      font-size: 16px;
      line-height: 1.58;
      color: var(--text-secondary);
      max-width: 78ch;
      margin: 0 0 22px;
    }}

    /* Asymmetric Highlight Strip: Primary anchor metric + 4 supporting */
    .hero-metrics {{
      display: grid;
      grid-template-columns: 1.35fr repeat(4, 1fr);
      gap: 12px;
    }}
    .metric-box {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 13px 15px;
    }}
    .metric-box--primary {{
      border-left: 3px solid var(--teal);
      background: color-mix(in srgb, var(--surface) 94%, var(--teal) 6%);
    }}
    .metric-val {{
      font-family: var(--font-mono);
      font-size: 21px;
      font-weight: 600;
      font-variant-numeric: tabular-nums;
      color: var(--navy);
      line-height: 1.2;
    }}
    .metric-box--primary .metric-val {{ font-size: 25px; color: var(--teal); }}
    .metric-lbl {{
      font-size: 12px;
      font-weight: 600;
      color: var(--text);
      margin-top: 4px;
    }}
    .metric-sub {{
      font-family: var(--font-mono);
      font-size: 10.5px;
      color: var(--text-dim);
      margin-top: 2px;
    }}

    /* --- Section Headings --- */
    .sec {{
      margin-top: 40px;
      scroll-margin-top: 24px;
    }}
    .sec-head {{
      display: flex;
      align-items: baseline;
      gap: 12px;
      margin-bottom: 14px;
      padding-bottom: 8px;
      border-bottom: 1px solid var(--border-bright);
    }}
    .sec-num {{
      font-family: var(--font-mono);
      font-size: 11px;
      font-weight: 600;
      color: var(--teal);
      background: var(--teal-dim);
      padding: 2px 7px;
      border-radius: 4px;
      letter-spacing: 0.6px;
    }}
    .sec h2 {{
      font-family: var(--font-display);
      font-size: clamp(24px, 2.8vw, 31px);
      font-weight: 400;
      margin: 0;
      line-height: 1.15;
      color: var(--text);
    }}
    .sec-intro {{
      color: var(--text-secondary);
      margin: 0 0 18px;
      max-width: 84ch;
    }}

    /* --- Five Kernel Engineering Laws --- */
    .laws-grid {{
      display: grid;
      grid-template-columns: repeat(2, 1fr);
      gap: 14px;
    }}
    .law-card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-left: 3px solid var(--navy);
      border-radius: 8px;
      padding: 15px 18px;
    }}
    .law-card--teal {{ border-left-color: var(--teal); }}
    .law-card--steel {{ border-left-color: var(--steel); }}
    .law-card--ochre {{ border-left-color: var(--ochre); }}
    .law-card--crimson {{ border-left-color: var(--crimson); }}
    .law-card--wide {{ grid-column: 1 / -1; }}
    .law-kicker {{
      font-family: var(--font-mono);
      font-size: 10.5px;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 1px;
      color: var(--text-dim);
      margin-bottom: 5px;
    }}
    .law-title {{
      font-size: 15px;
      font-weight: 600;
      color: var(--text);
      margin: 0 0 6px;
    }}
    .law-body {{
      font-size: 13.5px;
      color: var(--text-secondary);
      margin: 0;
      line-height: 1.55;
    }}

    /* --- Embedded Journal SVG Figure Plates --- */
    .fig-plate {{
      background: #ffffff;
      border: 1px solid var(--border-bright);
      border-radius: 10px;
      padding: 10px;
      box-shadow: var(--shadow-sm);
      margin-bottom: 18px;
      overflow-x: auto;
    }}
    .atlas-svg {{
      display: block;
      width: 100%;
      height: auto;
      max-width: 1020px;
      margin: 0 auto;
    }}

    /* --- Tabs & Data Tables --- */
    .tab-bar {{
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      margin-bottom: 12px;
    }}
    .tab-btn {{
      appearance: none;
      border: 1px solid var(--border-bright);
      background: var(--surface);
      color: var(--text-secondary);
      font-family: var(--font-mono);
      font-size: 12px;
      padding: 6px 12px;
      border-radius: 6px;
      cursor: pointer;
      transition: all 0.15s ease;
    }}
    .tab-btn:hover {{ border-color: var(--teal); color: var(--text); }}
    .tab-btn.active {{
      background: var(--navy);
      border-color: var(--navy);
      color: #ffffff;
    }}
    [data-theme="dark"] .tab-btn.active {{ color: #0c121b; }}
    @media (prefers-color-scheme: dark) {{
      :root:not([data-theme="light"]) .tab-btn.active {{ color: #0c121b; }}
    }}

    .table-wrap {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      overflow: hidden;
      box-shadow: var(--shadow-sm);
    }}
    .table-scroll {{ overflow-x: auto; -webkit-overflow-scrolling: touch; }}
    .table-scroll--tall {{ max-height: 540px; overflow-y: auto; }}

    .data-table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
      line-height: 1.48;
    }}
    .data-table thead {{ position: sticky; top: 0; z-index: 2; }}
    .data-table th {{
      background: var(--surface-recessed);
      font-family: var(--font-mono);
      font-size: 10.5px;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.8px;
      color: var(--text-dim);
      text-align: left;
      padding: 10px 13px;
      border-bottom: 2px solid var(--border-bright);
      white-space: nowrap;
    }}
    .data-table td {{
      padding: 9px 13px;
      border-bottom: 1px solid var(--border);
      vertical-align: top;
      color: var(--text);
    }}
    .data-table td.num, .data-table th.num {{
      text-align: right;
      font-variant-numeric: tabular-nums;
      font-family: var(--font-mono);
      white-space: nowrap;
    }}
    .data-table tbody tr:nth-child(even) {{ background: color-mix(in srgb, var(--surface) 96%, var(--navy) 4%); }}
    .data-table tbody tr:hover {{ background: var(--teal-dim); }}
    .data-table tbody tr:last-child td {{ border-bottom: none; }}

    .status {{
      display: inline-flex;
      align-items: center;
      gap: 5px;
      font-family: var(--font-mono);
      font-size: 11px;
      font-weight: 600;
      padding: 2px 7px;
      border-radius: 4px;
      white-space: nowrap;
    }}
    .status::before {{
      content: '';
      width: 6px;
      height: 6px;
      border-radius: 50%;
      background: currentColor;
    }}
    .status--pass {{ color: var(--teal); background: var(--teal-dim); }}
    .status--warn {{ color: var(--ochre); background: var(--ochre-dim); }}
    .status--fail {{ color: var(--crimson); background: var(--crimson-dim); }}
    .status--info {{ color: var(--steel); background: var(--steel-dim); }}

    .split-grid {{
      display: grid;
      grid-template-columns: 1.25fr 1fr;
      gap: 16px;
      align-items: start;
    }}

    /* --- Interactive 255-Counter Explorer Controls --- */
    .explorer-controls {{
      display: flex;
      flex-direction: column;
      gap: 10px;
      margin-bottom: 14px;
    }}
    .explorer-row {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
    }}
    .search-input {{
      flex: 1 1 260px;
      font-family: var(--font-mono);
      font-size: 13px;
      padding: 8px 12px;
      border-radius: 7px;
      border: 1px solid var(--border-bright);
      background: var(--surface);
      color: var(--text);
    }}
    .search-input:focus {{ outline: 2px solid var(--teal); outline-offset: 1px; }}
    .filter-select {{
      font-family: var(--font-mono);
      font-size: 12px;
      padding: 8px 10px;
      border-radius: 7px;
      border: 1px solid var(--border-bright);
      background: var(--surface);
      color: var(--text);
    }}
    .count-badge {{
      font-family: var(--font-mono);
      font-size: 12px;
      color: var(--text-dim);
      margin-left: auto;
    }}
    .chip-bar {{
      display: flex;
      flex-wrap: wrap;
      gap: 5px;
    }}
    .chip {{
      appearance: none;
      border: 1px solid var(--border);
      background: var(--surface);
      color: var(--text-secondary);
      font-family: var(--font-mono);
      font-size: 11px;
      padding: 4px 8px;
      border-radius: 5px;
      cursor: pointer;
    }}
    .chip:hover {{ border-color: var(--teal); color: var(--text); }}
    .chip.active {{ background: var(--teal); border-color: var(--teal); color: #ffffff; }}
    [data-theme="dark"] .chip.active {{ color: #0c121b; }}
    @media (prefers-color-scheme: dark) {{
      :root:not([data-theme="light"]) .chip.active {{ color: #0c121b; }}
    }}

    /* --- Recipes / Code Blocks --- */
    .recipe-grid {{
      display: grid;
      grid-template-columns: repeat(2, 1fr);
      gap: 14px;
    }}
    .code-file {{
      border: 1px solid var(--border);
      border-radius: 9px;
      overflow: hidden;
      background: var(--surface);
    }}
    .code-file__header {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      padding: 9px 14px;
      background: var(--surface-recessed);
      border-bottom: 1px solid var(--border);
      font-family: var(--font-mono);
      font-size: 11.5px;
      color: var(--text-secondary);
    }}
    .copy-btn {{
      appearance: none;
      border: 1px solid var(--border-bright);
      background: var(--surface);
      color: var(--text-secondary);
      font-family: var(--font-mono);
      font-size: 10.5px;
      padding: 3px 8px;
      border-radius: 4px;
      cursor: pointer;
    }}
    .copy-btn:hover {{ border-color: var(--teal); color: var(--text); }}
    .code-file__body {{
      margin: 0;
      padding: 14px 16px;
      font-family: var(--font-mono);
      font-size: 12px;
      line-height: 1.55;
      color: var(--text);
      white-space: pre-wrap;
      word-break: break-word;
      overflow-x: auto;
    }}

    .footer {{
      margin-top: 48px;
      padding-top: 18px;
      border-top: 1px solid var(--border);
      font-size: 13px;
      color: var(--text-dim);
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      gap: 12px;
    }}

    .hidden {{ display: none !important; }}

    @media (max-width: 1040px) {{
      body {{ padding: 0 18px 56px; }}
      .wrap {{ grid-template-columns: 1fr; }}
      .toc {{
        position: sticky;
        top: 0;
        z-index: 200;
        max-height: none;
        display: flex;
        align-items: center;
        gap: 4px;
        overflow-x: auto;
        background: var(--bg);
        border-bottom: 1px solid var(--border);
        padding: 10px 18px;
        margin: 0 -18px;
        grid-row: auto;
      }}
      .toc::-webkit-scrollbar {{ display: none; }}
      .toc-title, .toc-actions {{ display: none; }}
      .hero-theme-btn {{ display: inline-block; }}
      .toc a {{
        white-space: nowrap;
        flex-shrink: 0;
        border-left: none;
        border-bottom: 2px solid transparent;
        border-radius: 4px 4px 0 0;
        padding: 6px 10px;
        font-size: 11.5px;
      }}
      .toc a.active {{ border-left: none; border-bottom-color: var(--teal); }}
      .main {{ padding-top: 18px; }}
      .sec {{ scroll-margin-top: 56px; }}
      .hero-metrics {{ grid-template-columns: repeat(2, 1fr); }}
      .metric-box--primary {{ grid-column: 1 / -1; }}
      .laws-grid, .split-grid, .recipe-grid {{ grid-template-columns: 1fr; }}
    }}

    @media (prefers-reduced-motion: reduce) {{
      html {{ scroll-behavior: auto; }}
      * {{ transition: none !important; animation: none !important; }}
    }}
  </style>
</head>
<body>
<div class="wrap">
  <nav class="toc" id="toc" aria-label="Atlas sections">
    <div class="toc-title">Silicon Atlas</div>
    <a href="#s-overview" class="active">Overview</a>
    <a href="#s-laws">1. Kernel Laws</a>
    <a href="#s-mall">2. 32 MiB MALL</a>
    <a href="#s-tlb">3. GPU TLB &amp; GTT</a>
    <a href="#s-compute">4. WMMA &amp; LDS</a>
    <a href="#s-uma">5. UMA &amp; 95B LLM</a>
    <a href="#s-pmu">6. 255-Counter Explorer</a>
    <a href="#s-recipes">7. CLI Recipes</a>
    <div class="toc-actions">
      <button class="btn-ghost" id="themeToggle" type="button">Theme: Auto</button>
      <a class="btn-ghost" href="https://github.com/scientist42-lab/strix-halo-silicon-atlas">GitHub Repository</a>
    </div>
  </nav>

  <main class="main">
    <header id="s-overview" class="ve-card ve-card--hero">
      <div class="hero-eyebrow">
        <div class="spec-strip">
          <span class="spec-pill">Radeon 8060S (gfx1151)</span>
          <span class="spec-pill">20 WGP / 40 CU @ 2.90 GHz</span>
          <span class="spec-pill">16C Zen 5 + 32 MiB MALL</span>
          <span class="spec-pill">128 GiB LPDDR5X-8000</span>
          <span class="spec-pill">ROCm 10.2 / Linux 7.3.9</span>
        </div>
        <button class="btn-ghost hero-theme-btn" id="themeToggleMobile" type="button">Theme: Auto</button>
      </div>
      <h1>AMD Strix Halo (<code>gfx1151</code>) Live-Silicon Microarchitecture &amp; PMU Atlas</h1>
      <p class="lead">
        Empirical hardware laws and a complete 13-block performance counter reference measured directly on physical Strix Halo silicon. Every figure, counter calibration, and threshold below links directly to standalone probes and raw JSON datasets in the repository.
      </p>
      <div class="hero-metrics">
        <div class="metric-box metric-box--primary">
          <div class="metric-val">98.8% MALL Hit</div>
          <div class="metric-lbl">Direct <code>amd_df</code> Hardware Proof</div>
          <div class="metric-sub">ev=0x005+k*0x40 (um=0x20 vs 0x08), 818-930 GB/s</div>
        </div>
        <div class="metric-box">
          <div class="metric-val">185 / 255</div>
          <div class="metric-lbl">Live ROCm 10.2 PMCs</div>
          <div class="metric-sub">13 GPU blocks, 0 errors, ATT live</div>
        </div>
        <div class="metric-box">
          <div class="metric-val">109.0 TOPS</div>
          <div class="metric-lbl">WMMA IU4 / 56.5 BF16</div>
          <div class="metric-sub">2.90 GHz, flat &lt;=176 VGPRs, 0 droop</div>
        </div>
        <div class="metric-box">
          <div class="metric-val">8.26 TB/s</div>
          <div class="metric-lbl">Peak LDS (<code>ds_read_b64</code>)</div>
          <div class="metric-sub">+8B padding = 0.0% conflicts</div>
        </div>
        <div class="metric-box">
          <div class="metric-val">423.2 ns</div>
          <div class="metric-lbl">One-Way UMA Atomic</div>
          <div class="metric-sub">19x faster than hipDeviceSynchronize</div>
        </div>
      </div>
    </header>

    <section id="s-laws" class="sec">
      <div class="sec-head">
        <span class="sec-num">01</span>
        <h2>Five Kernel Engineering Laws for Strix Halo</h2>
      </div>
      <p class="sec-intro">
        Measured hardware behaviors that directly govern throughput in HIP, Vulkan, and <code>llama.cpp</code> kernels on unified LPDDR5X-8000 silicon.
      </p>
      <div class="laws-grid">
        <article class="law-card law-card--teal">
          <div class="law-kicker">32 MiB MALL Cache Policy</div>
          <h3 class="law-title">Bypass MALL with <code>dlc</code> and non-temporal stores, never <code>slc</code> alone</h3>
          <p class="law-body">
            Streaming 64 MiB with <code>dlc</code> or <code>__builtin_nontemporal_load</code> retains 93% to 103% of a 16 MiB hot working set (697 to 749 GB/s), whereas <code>slc</code> without <code>dlc</code> evicts 100% (208 GB/s). Normal cached writes leave 32 MiB of dirty lines and crush the next read to 95.4 GB/s; <code>__builtin_nontemporal_store</code> preserves 770.4 GB/s. CPU 16T RAM streams evict the same shared MALL (211 GB/s).
          </p>
        </article>
        <article class="law-card law-card--steel">
          <div class="law-kicker">GTT Address Translation</div>
          <h3 class="law-title">Use <code>hipMalloc</code> for 2 MiB GPU PTEs; avoid large-stride scattered writes</h3>
          <p class="law-body">
            <code>hipMalloc</code> maps true 2 MiB GPU PTEs (<code>UTCL1</code> = 128 entries / 256 MiB at 35 to 49 ns; <code>UTCL2</code> = 1024 entries / 2 GiB at 75.5 ns). <code>hipHostMalloc</code> and <code>hipHostRegister</code> miss <code>UTCL2</code> at 2 GiB (142 to 159 ns). Contiguous 40-CU streaming hides <code>UTCL2</code> (232.4 GB/s), while 720 KiB strided writes collapse 33.7x to 6.9 GB/s.
          </p>
        </article>
        <article class="law-card law-card--ochre">
          <div class="law-kicker">32-Bank LDS Layout</div>
          <h3 class="law-title">Prefer <code>ds_read_b64</code> (8.26 TB/s) with +8 B stride padding</h3>
          <p class="law-body">
            <code>ds_read_b64</code> beats both <code>b128</code> (7.47 TB/s) and <code>b32</code> (4.38 TB/s) on <code>gfx1151</code>. Adding minimal stride padding (+4 B for <code>b32</code>, +8 B for <code>b64</code>, +16 B for <code>b128</code>) drops bank conflicts to 0.0%, eliminating the 2.00 billion conflict cycles measured in 95B MoE prefill.
          </p>
        </article>
        <article class="law-card law-card--crimson">
          <div class="law-kicker">WMMA Register &amp; Batch Budget</div>
          <h3 class="law-title">Stay at or below 176 VGPRs; switch from SUDOT4 to WMMA-IU8 at M = 8</h3>
          <p class="law-body">
            <code>BF16 WMMA</code> holds 55.1 to 56.5 TFLOPS (at least 97.5% peak) all the way through 176 VGPRs (0 B scratch) at sustained 2.90 GHz (131 W, 75 C, zero 15 s STAPM droop), then drops -50.5% to 27.35 TFLOPS when 192 VGPRs spill 228 B. For small-batch INT8 GEMMs, <code>SUDOT4</code> wins M = 2, 4; <code>WMMA-IU8</code> crosses over at M = 8 (2.13x at M = 32).
          </p>
        </article>
        <article class="law-card law-card--wide">
          <div class="law-kicker">Hybrid Zen 5 + RDNA 3.5 Execution</div>
          <h3 class="law-title">Keep small warm tensors on Zen 5 AVX-512 (&lt;=256 KiB async / &lt;=1 MiB sync) and hand off via coherent atomics</h3>
          <p class="law-body">
            A single warm Zen 5 AVX-512 core completes <code>RMSNorm</code> + reduction in 1.08 us at 256 KiB vs. 3.74 us GPU async and 4.84 us at 1 MiB vs. 9.92 us GPU sync. When CPU and GPU must coordinate tightly without <code>hipDeviceSynchronize</code> (8.0 to 8.5 us), system-scope coherent atomics complete in 423.2 ns one-way (846.3 ns RTT, 19x faster).
          </p>
        </article>
      </div>
    </section>

    <section id="s-mall" class="sec">
      <div class="sec-head">
        <span class="sec-num">02</span>
        <h2>32 MiB MALL Direct Data Fabric Counters &amp; Selective Bypass</h2>
      </div>
      <p class="sec-intro">
        GPU blocks (<code>GL2C</code>, <code>GCEA</code>) sit upstream of the Data Fabric and cannot distinguish MALL hits from LPDDR5X misses. Sampling the 16 Coherent Slaves (<code>CS 0..15</code>, 2 MiB MALL slice each) via <code>amd_df</code> event <code>0x005 + k*0x40</code> separates total CS 64-byte read beats (<code>um=0x20</code>) from true LPDDR5X DRAM misses (<code>um=0x08</code>) at <code>running_ratio = 1.00</code>.
      </p>
      <div class="fig-plate">{svg1}</div>
      <div class="tab-bar" role="tablist">
        <button class="tab-btn active" type="button" data-tab-group="mall" data-tab-target="mall-cliff">Direct amd_df Cliff Sweep (10 Tiers)</button>
        <button class="tab-btn" type="button" data-tab-group="mall" data-tab-target="mall-bypass">Selective Bypass &amp; Dirty Store Arms (13 Arms)</button>
      </div>
      <div id="mall-cliff" class="table-wrap" data-tab-panel="mall">
        <div class="table-scroll">
          <table class="data-table">
            <thead>
              <tr>
                <th>Working Set / Mode</th>
                <th class="num">Kernel BW (GB/s)</th>
                <th class="num">CS Total um=0x20</th>
                <th class="num">DRAM Miss um=0x08</th>
                <th class="num">MALL Hit BW</th>
                <th class="num">MALL Hit Rate</th>
                <th class="num">Run Ratio</th>
              </tr>
            </thead>
            <tbody>{tbl_cliff}</tbody>
          </table>
        </div>
      </div>
      <div id="mall-bypass" class="table-wrap hidden" data-tab-panel="mall">
        <div class="table-scroll">
          <table class="data-table">
            <thead>
              <tr>
                <th>64 MiB Interferer Arm</th>
                <th class="num">Interferer BW (GB/s)</th>
                <th class="num">16 MiB Hot Probe BW</th>
                <th class="num">MALL Retention</th>
                <th class="num">Hot GL1 Lat (ns)</th>
                <th class="num">EA Stall/Busy</th>
              </tr>
            </thead>
            <tbody>{tbl_arms}</tbody>
          </table>
        </div>
      </div>
    </section>

    <section id="s-tlb" class="sec">
      <div class="sec-head">
        <span class="sec-num">03</span>
        <h2>GPU TLB (<code>UTCL1</code> / <code>UTCL2</code>) Geometry &amp; 2 GiB GTT Allocators</h2>
      </div>
      <p class="sec-intro">
        Randomized 2 MiB-stride pointer chases touch at most 256 KiB of data (100% GL2-resident) across a 4 GiB virtual address span, isolating pure translation cliffs: <code>UTCL1</code> holds 128 entries (256 MiB reach), <code>UTCL2</code> holds 1024 entries (2 GiB reach), and crossing 2 GiB triggers a +74 ns GPU page-table walk.
      </p>
      <div class="fig-plate">{svg2}</div>
      <div class="table-wrap">
        <div class="table-scroll">
          <table class="data-table">
            <thead>
              <tr>
                <th>2 GiB GTT Allocator</th>
                <th class="num">Contiguous Stream (GB/s)</th>
                <th class="num">Stream UTCL2 Busy</th>
                <th class="num">720 KiB Scatter (GB/s)</th>
                <th class="num">512M @ 64K (ns)</th>
                <th class="num">2G @ 2M Chase</th>
                <th class="num">IOMMU PTE Misses</th>
              </tr>
            </thead>
            <tbody>{tbl_tlb}</tbody>
          </table>
        </div>
      </div>
    </section>

    <section id="s-compute" class="sec">
      <div class="sec-head">
        <span class="sec-num">04</span>
        <h2>Compute Roofline (<code>WMMA</code> / <code>SUDOT4</code> / <code>VOPD</code>), VGPR Wall &amp; LDS</h2>
      </div>
      <p class="sec-intro">
        Sustained 2.90 GHz compute benchmarks on 40 CUs verify 91.8% to 95.1% of architectural WMMA peak, a flat VGPR occupancy plateau up to 176 VGPRs, exact <code>SUDOT4</code> vs. <code>WMMA-IU8</code> small-batch crossover at <code>M = 8</code>, and 8.26 TB/s peak LDS read bandwidth on <code>ds_read_b64</code>.
      </p>
      <div class="fig-plate">{svg3}</div>
      <div class="split-grid">
        <div class="table-wrap">
          <div class="table-scroll">
            <table class="data-table">
              <thead>
                <tr>
                  <th>Compute Kernel (2.90 GHz)</th>
                  <th class="num">Measured</th>
                  <th class="num">Peak %</th>
                  <th class="num">VGPR</th>
                  <th class="num">Scratch</th>
                  <th class="num">W/CU</th>
                </tr>
              </thead>
              <tbody>{tbl_peak}</tbody>
            </table>
          </div>
        </div>
        <div class="table-wrap">
          <div class="table-scroll">
            <table class="data-table">
              <thead>
                <tr>
                  <th class="num">Batch M</th>
                  <th class="num">SUDOT4</th>
                  <th class="num">WMMA-IU8</th>
                  <th class="num">Speedup</th>
                  <th>Winner</th>
                </tr>
              </thead>
              <tbody>{tbl_cross}</tbody>
            </table>
          </div>
        </div>
      </div>
    </section>

    <section id="s-uma" class="sec">
      <div class="sec-head">
        <span class="sec-num">05</span>
        <h2>Fine-Grain UMA, AVX-512 Crossover &amp; 95B MoE LLM Forensics</h2>
      </div>
      <p class="sec-intro">
        Applying the complete 13-block hardware counter suite and live ATT (SQTT) to <code>llama.cpp</code> running <code>NemoChonk-Nano-95B-A7B</code> (54 GB GGUF) exposes the exact dispatch-gap, LDS bank-conflict, <code>UTCL2</code>, and instruction-level stall budgets.
      </p>
      <div class="fig-plate">{svg5}</div>
      <div class="laws-grid">
        <article class="law-card">
          <div class="law-kicker">Decode tg16 (19,981 dispatches)</div>
          <h3 class="law-title">9.3% active GPU time lost in &lt;10 us AQL/graph gaps</h3>
          <p class="law-body">
            150 <code>hipGraphLaunch</code> calls cover 84.5% of dispatches with 0 B scratch, yet 19,297 gaps in 2 to 10 us sum to 48.18 ms (mean 2.47 us) against 518.2 ms active GPU time. Live ATT shows 98.8% to 99.4% of <code>mmvq&lt;Q8_0&gt;</code> stalls land on a single <code>s_waitcnt vmcnt(2)</code>.
          </p>
        </article>
        <article class="law-card law-card--crimson">
          <div class="law-kicker">MTP dmax=2 (21,011 dispatches)</div>
          <h3 class="law-title">20.1% active GPU time spent in 10 to 50 us eager launch gaps</h3>
          <p class="law-body">
            HIP graphs cover only 49.3% of MTP dispatches (115 launches, 7 reused target graphs), leaving 10,089 eager host gaps totaling 327.0 ms (20.1% of 1,623.2 ms active time) with <code>CPC_ME1_BUSY_FOR_PACKET_DECODE = 29.7%</code> and <code>UTCL2 = 67.5%</code>.
          </p>
        </article>
        <article class="law-card law-card--ochre">
          <div class="law-kicker">Prefill pp512 (4,393 dispatches)</div>
          <h3 class="law-title">2.00 billion LDS bank-conflict cycles in two kernels</h3>
          <p class="law-body">
            99.8% of all prefill LDS conflicts occur in <code>mul_mat_q&lt;MXFP4, J=32&gt;</code> (1.553B cycles, 77.8%) and <code>mul_mat_q&lt;Q8_0, J=128&gt;</code> (438.9M cycles, 22.0%). MoE <code>quantize_mmq_q8_1</code> hits 93.9% <code>UTCL2</code> busy and <code>EA_Stl/Bsy = 11.37</code>.
          </p>
        </article>
        <article class="law-card law-card--teal">
          <div class="law-kicker">Fine-Grain UMA &amp; Zen 5 AVX-512</div>
          <h3 class="law-title">423.2 ns atomic handoff; CPU beats GPU up to 256K / 1M</h3>
          <p class="law-body">
            System-scope coherent atomics avoid <code>hipDeviceSynchronize</code> (8.0 to 8.5 us) by 19x. On warm small tensors, single-core Zen 5 AVX-512 outruns GPU async up to 256 KiB (3.5x faster) and GPU sync up to 1 MiB (2.05x faster).
          </p>
        </article>
      </div>
    </section>

    <section id="s-pmu" class="sec">
      <div class="sec-head">
        <span class="sec-num">06</span>
        <h2>Full-Stack Telemetry &amp; Interactive 255-Counter Explorer (ROCm 10.2)</h2>
      </div>
      <p class="sec-intro">
        Every raw hardware counter listed by <code>rocprofv3 --list-avail</code> on <code>gfx1151</code> (255 raw counters across 13 blocks, 0 collection errors, 182 live on base workloads, 185 verified live with targeted write/atomic/DP/transcendental excitation, 77 blank descriptions in AMD's YAML decoded or classified).
      </p>
      <div class="fig-plate">{svg4}</div>

      <div class="explorer-controls">
        <div class="explorer-row">
          <input id="pmuSearch" class="search-input" type="search" placeholder="Filter by counter name, HW event ID, or calibrated meaning (e.g. GCEA, LDS, 110, SARB, SPI)..." aria-label="Search 255 GPU counters">
          <select id="pmuStatus" class="filter-select" aria-label="Filter by liveness status">
            <option value="ALL">Status: All (255)</option>
            <option value="LIVE_ANY">Verified Live (185)</option>
            <option value="LIVE">Base Sweep Live (182)</option>
            <option value="LIVE (targeted)">Targeted Live Only (3)</option>
            <option value="ZERO">Zero (70)</option>
            <option value="CALIBRATED">Calibrated / Unit Corrected</option>
            <option value="BLANK_YAML">Blank in ROCm 10.2 YAML (77)</option>
          </select>
          <span id="pmuCount" class="count-badge">Showing 255 / 255 counters</span>
        </div>
        <div id="blockChips" class="chip-bar" role="group" aria-label="Filter by GPU hardware block"></div>
      </div>

      <div class="table-wrap">
        <div class="table-scroll table-scroll--tall">
          <table class="data-table">
            <thead>
              <tr>
                <th>Counter Name</th>
                <th>Block</th>
                <th class="num">Event</th>
                <th class="num">Slots</th>
                <th>Status</th>
                <th>Provenance</th>
                <th>Description / Calibrated Meaning</th>
              </tr>
            </thead>
            <tbody id="pmuTbody"></tbody>
          </table>
        </div>
      </div>
    </section>

    <section id="s-recipes" class="sec">
      <div class="sec-head">
        <span class="sec-num">07</span>
        <h2>Verified CLI Recipes (ROCm 10.2 &amp; Linux 7.3.9)</h2>
      </div>
      <p class="sec-intro">
        Minimal commands verified directly on <code>gfx1151</code> without modifying system libraries. Copy and run from a Linux host with <code>perf_event_paranoid=-1</code> and <code>amd-uncore</code> loaded.
      </p>
      <div class="recipe-grid">
        <div class="code-file">
          <div class="code-file__header">
            <span>Direct 32 MiB MALL Hit / Miss (amd_df)</span>
            <button class="copy-btn" type="button" data-copy="rec-df">Copy</button>
          </div>
          <pre id="rec-df" class="code-file__body"><code>sudo sysctl -w kernel.perf_event_paranoid=-1
sudo modprobe amd-uncore

# CS 0..15 (4 PMCs/pass, running_ratio = 1.00):
#   event = 0x005 + k*0x40, umask = 0x20 -&gt; Total CS 64B beats
#   event = 0x005 + k*0x40, umask = 0x08 -&gt; LPDDR5X miss 64B beats
#   MALL Hit% = 1 - sum(um=0x08) / sum(um=0x20)
python3 probes/probe_df_mall_counters.py</code></pre>
        </div>

        <div class="code-file">
          <div class="code-file__header">
            <span>Safe Multi-Block GPU PMCs (rocprofv3)</span>
            <button class="copy-btn" type="button" data-copy="rec-pmc">Copy</button>
          </div>
          <pre id="rec-pmc" class="code-file__body"><code>export HSA_ENABLE_COREDUMP=0

# Disable HIP graphs on heavy PMC passes to avoid KFD rc=-6 hang:
GGML_CUDA_DISABLE_GRAPHS=1 rocprofv3 --pmc \
  GRBM_COUNT GRBM_GUI_ACTIVE GRBM_UTCL2_BUSY \
  GL2C_HIT GL2C_MISS GL2C_EA_RDREQ_128B \
  GCEA_SARB_BUSY GCEA_SARB_STALLED \
  SQ_WAVE_CYCLES SQ_WAIT_ANY SQ_WAIT_CNT_VMVS \
  SQC_LDS_BANK_CONFLICT -- &lt;command&gt;</code></pre>
        </div>

        <div class="code-file">
          <div class="code-file__header">
            <span>Live ATT / SQTT Instruction Stalls (gfx1151)</span>
            <button class="copy-btn" type="button" data-copy="rec-att">Copy</button>
          </div>
          <pre id="rec-att" class="code-file__body"><code># Working replacement for unsupported PC sampling (#3428):
rocprofv3 --att --att-target-cu 0 \
  --kernel-include-regex "mul_mat_vec_q" \
  --kernel-iteration-range "[2-2]" \
  --output-directory /tmp/att_out -- &lt;command&gt;</code></pre>
        </div>

        <div class="code-file">
          <div class="code-file__header">
            <span>Zero-Perturbation Kernel &amp; HIP Graph Trace</span>
            <button class="copy-btn" type="button" data-copy="rec-trace">Copy</button>
          </div>
          <pre id="rec-trace" class="code-file__body"><code># Exact kernel durations, VGPR/LDS/Scratch, inter-kernel gaps,
# and per-hipGraphLaunch kernel dispatch counts:
rocprofv3 --kernel-trace --hip-graph-trace \
  --output-format csv json \
  --output-directory /tmp/trace_out -- &lt;command&gt;</code></pre>
        </div>
      </div>
    </section>

    <footer class="footer">
      <div>
        <strong>AMD Strix Halo (<code>gfx1151</code>) Silicon Atlas</strong> &middot; MIT License &middot; Measured on Ryzen AI Max+ 395, BIOS 1.07, Linux 7.3.9, ROCm 10.2.
      </div>
      <div>
        <a href="https://github.com/scientist42-lab/strix-halo-silicon-atlas">Source &amp; Probes</a> &middot;
        <a href="https://github.com/scientist42-lab/strix-halo-silicon-atlas/blob/main/docs/SILICON_ATLAS.md">Silicon Atlas MD</a> &middot;
        <a href="https://github.com/scientist42-lab/strix-halo-silicon-atlas/blob/main/docs/ALL_255_COUNTERS.md">255-Counter MD</a> &middot;
        <a href="https://github.com/scientist42-lab/strix-halo-silicon-atlas/blob/main/docs/UPSTREAM_ISSUES_DRAFT.md">Upstream Drafts</a>
      </div>
    </footer>
  </main>
</div>

<script>
(function() {{
  const DATA = {payload_json};

  // --- Theme toggle ---
  const themeBtns = [document.getElementById('themeToggle'), document.getElementById('themeToggleMobile')].filter(Boolean);
  const modes = ['auto', 'light', 'dark'];
  let modeIdx = 0;
  function applyTheme() {{
    const m = modes[modeIdx];
    if (m === 'auto') {{
      document.documentElement.removeAttribute('data-theme');
    }} else {{
      document.documentElement.setAttribute('data-theme', m);
    }}
    const label = 'Theme: ' + m.charAt(0).toUpperCase() + m.slice(1);
    themeBtns.forEach(b => {{ b.textContent = label; }});
  }}
  themeBtns.forEach(b => {{
    b.addEventListener('click', () => {{
      modeIdx = (modeIdx + 1) % modes.length;
      applyTheme();
    }});
  }});

  // --- Tabs ---
  document.querySelectorAll('.tab-btn').forEach(btn => {{
    btn.addEventListener('click', () => {{
      const grp = btn.dataset.tabGroup;
      const target = btn.dataset.tabTarget;
      document.querySelectorAll('.tab-btn[data-tab-group="' + grp + '"]').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      document.querySelectorAll('[data-tab-panel="' + grp + '"]').forEach(p => {{
        p.classList.toggle('hidden', p.id !== target);
      }});
    }});
  }});

  // --- Copy buttons ---
  document.querySelectorAll('.copy-btn').forEach(btn => {{
    btn.addEventListener('click', () => {{
      const el = document.getElementById(btn.dataset.copy);
      if (!el) return;
      navigator.clipboard.writeText(el.innerText).then(() => {{
        const orig = btn.textContent;
        btn.textContent = 'Copied';
        setTimeout(() => {{ btn.textContent = orig; }}, 1400);
      }});
    }});
  }});

  // --- Interactive 255-Counter Explorer ---
  const chipsEl = document.getElementById('blockChips');
  const tbody = document.getElementById('pmuTbody');
  const searchEl = document.getElementById('pmuSearch');
  const statusEl = document.getElementById('pmuStatus');
  const countEl = document.getElementById('pmuCount');
  let activeBlock = 'ALL';

  function escHtml(s) {{
    return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
  }}

  function renderChips() {{
    const allChip = document.createElement('button');
    allChip.type = 'button';
    allChip.className = 'chip active';
    allChip.dataset.block = 'ALL';
    allChip.textContent = 'ALL (' + DATA.counters.length + ')';
    chipsEl.appendChild(allChip);
    DATA.blocks.forEach(b => {{
      const c = document.createElement('button');
      c.type = 'button';
      c.className = 'chip';
      c.dataset.block = b.b;
      c.textContent = b.b + ' (' + b.l + '/' + b.t + ')';
      chipsEl.appendChild(c);
    }});
    chipsEl.addEventListener('click', e => {{
      const btn = e.target.closest('.chip');
      if (!btn) return;
      activeBlock = btn.dataset.block;
      chipsEl.querySelectorAll('.chip').forEach(x => x.classList.toggle('active', x === btn));
      renderTable();
    }});
  }}

  function renderTable() {{
    const q = (searchEl.value || '').trim().toLowerCase();
    const st = statusEl.value;
    const rows = DATA.counters.filter(c => {{
      if (activeBlock !== 'ALL' && c.b !== activeBlock) return false;
      if (st === 'LIVE_ANY' && !c.st.startsWith('LIVE')) return false;
      else if (st === 'LIVE' && c.st !== 'LIVE') return false;
      else if (st === 'LIVE (targeted)' && c.st !== 'LIVE (targeted)') return false;
      else if (st === 'ZERO' && c.st !== 'ZERO') return false;
      else if (st === 'CALIBRATED' && !(c.p.includes('Calibrated') || c.p.includes('Unit') || c.p.includes('Root-caused'))) return false;
      else if (st === 'BLANK_YAML' && !c.bl) return false;
      if (q) {{
        const hay = (c.n + ' ' + c.b + ' ' + (c.e ?? '') + ' ' + c.p + ' ' + c.d).toLowerCase();
        if (!hay.includes(q)) return false;
      }}
      return true;
    }});
    countEl.textContent = 'Showing ' + rows.length + ' / ' + DATA.counters.length + ' counters';
    if (!rows.length) {{
      tbody.innerHTML = '<tr><td colspan="7" style="color:var(--text-dim);text-align:center;padding:24px;">No counters match the active filter.</td></tr>';
      return;
    }}
    const htmlRows = rows.map(c => {{
      const stCls = c.st === 'LIVE' ? 'status--pass' : (c.st.startsWith('LIVE') ? 'status--info' : 'status--warn');
      const ev = c.e === null || c.e === undefined ? 'n/a' : c.e;
      return '<tr>' +
        '<td><code>' + escHtml(c.n) + '</code></td>' +
        '<td><code>' + escHtml(c.b) + '</code></td>' +
        '<td class="num">' + escHtml(ev) + '</td>' +
        '<td class="num">' + escHtml(c.s) + '</td>' +
        '<td><span class="status ' + stCls + '">' + escHtml(c.st) + '</span></td>' +
        '<td>' + escHtml(c.p) + '</td>' +
        '<td>' + escHtml(c.d) + '</td>' +
        '</tr>';
    }});
    tbody.innerHTML = htmlRows.join('');
  }}

  renderChips();
  renderTable();
  searchEl.addEventListener('input', renderTable);
  statusEl.addEventListener('change', renderTable);

  // --- Scroll Spy TOC ---
  const toc = document.getElementById('toc');
  const links = Array.from(toc.querySelectorAll('a[href^="#"]'));
  const sections = links.map(link => ({{
    link,
    el: document.getElementById(link.getAttribute('href').slice(1)),
  }})).filter(s => s.el);

  const observer = new IntersectionObserver(entries => {{
    entries.forEach(entry => {{
      if (entry.isIntersecting) {{
        links.forEach(l => l.classList.remove('active'));
        const match = sections.find(s => s.el === entry.target);
        if (match) {{
          match.link.classList.add('active');
          if (window.innerWidth <= 1040) {{
            match.link.scrollIntoView({{ behavior: 'smooth', block: 'nearest', inline: 'center' }});
          }}
        }}
      }}
    }});
  }}, {{ rootMargin: '-12% 0px -78% 0px' }});
  sections.forEach(s => observer.observe(s.el));
}})();
</script>
</body>
</html>
"""

    (DOCS / "index.html").write_text(html_doc, encoding="utf-8")
    (DOCS / ".nojekyll").write_text("", encoding="utf-8")
    print(f"Wrote docs/index.html ({len(html_doc) // 1024} KiB, {len(client_counters)} embedded counters, 5 inline SVGs) + docs/.nojekyll")


if __name__ == "__main__":
    main()
