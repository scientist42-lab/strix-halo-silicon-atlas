#!/usr/bin/env python3
"""Rebuild the published measurement tables from results/*.json and verify docs/findings.md."""
from __future__ import annotations

import json
import math
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FINDINGS = ROOT / "docs" / "findings.md"
GPU_METRICS_V3_0_FMT = "<HBB49H2xQIH2x4I45H2x8I4x"


def check_positive_finite(value: float, label: str) -> float:
    if not (math.isfinite(value) and value > 0.0):
        raise ValueError(f"Expected positive finite value for {label}, got {value}")
    return value


def mall_hit_rate(total_gbs: float, miss_gbs: float, recorded_pct: float) -> float:
    """Verify MALL hit rate = 100 * (1 - miss / total) against the archived percentage."""
    check_positive_finite(total_gbs, "df_cs_total_gbs")
    if not (math.isfinite(miss_gbs) and 0.0 <= miss_gbs <= total_gbs * 1.01):
        raise ValueError(f"Invalid miss bandwidth {miss_gbs} against total {total_gbs}")
    computed = 100.0 * (1.0 - miss_gbs / total_gbs)
    if not math.isclose(computed, recorded_pct, abs_tol=0.05, rel_tol=0.0):
        raise ValueError(
            f"Recorded MALL hit rate {recorded_pct:.2f}% disagrees with "
            f"100*(1 - {miss_gbs}/{total_gbs}) = {computed:.2f}%"
        )
    return computed


def retention_pct(probe_gbs: float, hot_gbs: float, cold_gbs: float, recorded_pct: float) -> float:
    """Verify normalized MALL retention percentage against hot and cold baselines."""
    check_positive_finite(probe_gbs, "probe_gbs")
    check_positive_finite(hot_gbs, "hot_gbs")
    check_positive_finite(cold_gbs, "cold_gbs")
    if hot_gbs <= cold_gbs:
        raise ValueError(f"Hot baseline {hot_gbs} must exceed cold baseline {cold_gbs}")
    computed = 100.0 * (probe_gbs - cold_gbs) / (hot_gbs - cold_gbs)
    if not math.isclose(computed, recorded_pct, abs_tol=0.15, rel_tol=0.0):
        raise ValueError(
            f"Recorded retention {recorded_pct:.1f}% disagrees with computed {computed:.1f}%"
        )
    return computed


def speedup_ratio(reference_us: float, candidate_us: float) -> float:
    """Return reference / candidate, rejecting non-positive or non-finite times."""
    check_positive_finite(reference_us, "reference_us")
    check_positive_finite(candidate_us, "candidate_us")
    return reference_us / candidate_us


def fmt_winner(cpu_us: float, gpu_us: float) -> str:
    check_positive_finite(cpu_us, "cpu_us")
    check_positive_finite(gpu_us, "gpu_us")
    if cpu_us < gpu_us:
        r = gpu_us / cpu_us
        return f"CPU ({r:.0f}x)" if r >= 10.0 else f"CPU ({r:.2f}x)"
    r = cpu_us / gpu_us
    return f"GPU ({r:.0f}x)" if r >= 10.0 else f"GPU ({r:.2f}x)"


def table_mall_cliff(data: dict) -> str:
    lines = [
        "| Working set | Mode | Kernel (GB/s) | CS total (GB/s) | DRAM miss (GB/s) | MALL hit (GB/s) | Hit rate (%) | Running ratio |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    rows = data["cliff_sweep"]
    if len(rows) != 10:
        raise ValueError(f"Expected 10 cliff_sweep rows, found {len(rows)}")
    for r in rows:
        if not math.isclose(float(r["min_rr"]), 1.0, abs_tol=1e-6):
            raise ValueError(f"Expected running ratio 1.00 for {r['label']}, got {r['min_rr']}")
        mall_hit_rate(float(r["df_cs_total_gbs"]), float(r["df_dram_miss_gbs"]), float(r["mall_hit_pct"]))
        mode = "Non-temporal" if r["nt"] else "Cached"
        lines.append(
            f"| {r['mb']} MiB | {mode} | {r['kernel_gbs']:.2f} | {r['df_cs_total_gbs']:.2f} | "
            f"{r['df_dram_miss_gbs']:.2f} | {r['df_mall_hit_gbs']:.2f} | {r['mall_hit_pct']:.2f} | {r['min_rr']:.2f} |"
        )
    return "\n".join(lines)


def table_df_8pmc(data: dict) -> str:
    lines = [
        "| Workload | Kernel (GB/s) | DRAM read (GB/s) | Pre-MALL read (GB/s) | DRAM write (GB/s) | GPU GCM read (GB/s) | GPU GCM write (GB/s) | CPU CCM read (GB/s) | GFX / FCLK (MHz) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    labels = {
        "GPU_READ_16M_MALL": "GPU read 16 MiB (MALL)",
        "GPU_READ_128M_DRAM": "GPU read 128 MiB (DRAM)",
        "GPU_WRITE_128M_DRAM": "GPU write 128 MiB (DRAM)",
    }
    rows = data["rw_and_per_master_8pmc"]
    if len(rows) != 3:
        raise ValueError(f"Expected 3 rw_and_per_master_8pmc rows, found {len(rows)}")
    for r in rows:
        if not (math.isclose(float(r["pass_a_rr"]), 1.0) and math.isclose(float(r["pass_b_rr"]), 1.0)):
            raise ValueError(f"Expected rr=1.00 for {r['tag']}")
        cpu_rd = float(r["cpu_ccm0_rd_gbs"]) + float(r["cpu_ccm1_rd_gbs"])
        gm = r["gpu_metrics_sample"]
        lines.append(
            f"| {labels[r['tag']]} | {r['kernel_gbs']:.2f} | {r['dram_rd_gbs']:.2f} | "
            f"{r['pre_mall_rd_gbs']:.2f} | {r['dram_wr_gbs']:.2f} | {r['gpu_gcm_rd_gbs']:.2f} | "
            f"{r['gpu_gcm_wr_gbs']:.2f} | {cpu_rd:.2f} | "
            f"{gm['average_gfxclk_mhz']} / {gm['average_fclk_mhz']} |"
        )
    return "\n".join(lines)


def table_mall_bypass(data: dict) -> str:
    labels = {
        "ARM0_NONE_MALL_HOT": "Control (no interferer)",
        "ARM1_READ_CACHED": "Cached read (64 MiB)",
        "ARM2_READ_NT_BUILTIN": "`__builtin_nontemporal_load`",
        "ARM3_READ_ISA_GLC": "ISA `global_load_b128 off glc`",
        "ARM4_READ_ISA_SLC": "ISA `global_load_b128 off slc`",
        "ARM5_READ_ISA_DLC": "ISA `global_load_b128 off dlc`",
        "ARM6_READ_ISA_GLC_SLC": "ISA `global_load_b128 off glc slc`",
        "ARM7_READ_ISA_GLC_SLC_DLC": "ISA `global_load_b128 off glc slc dlc`",
        "ARM8_READ_ISA_SLC_DLC": "ISA `global_load_b128 off slc dlc`",
        "ARM9_WRITE_CACHED": "Cached write (64 MiB)",
        "ARM10_WRITE_NT_BUILTIN": "`__builtin_nontemporal_store`",
        "ARM11_WRITE_ISA_GLC": "ISA `global_store_b128 off glc`",
        "ARM12_WRITE_ISA_SLC": "ISA `global_store_b128 off slc`",
        "ARM13_WRITE_ISA_GLC_SLC": "ISA `global_store_b128 off glc slc`",
        "ARM14_CPU_16T_STREAM_128M": "CPU 16-thread stream (128 MiB)",
    }
    e1 = data["e1_mall_bypass"]
    hot_ref = float(e1["hot_ref_gbs"])
    cold_ref = float(e1["cold_ref_gbs"])
    lines = [
        "| Interferer (64 MiB over 16 MiB hot) | Interferer (GB/s) | Hot probe (GB/s) | Retention (%) | GL1 latency (ns) | EA stall/busy |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in e1["arms"]:
        retention_pct(float(arm["probe_gbs_med"]), hot_ref, cold_ref, float(arm["mall_retention_pct"]))
        inter = "host" if arm["name"] == "ARM14_CPU_16T_STREAM_128M" else f"{arm['inter_gbs_med']:.1f}"
        lat = "n/a" if arm["probe_gl1_lat_ns"] is None else f"{arm['probe_gl1_lat_ns']:.1f}"
        ea = "n/a" if arm["probe_ea_stall_to_busy"] is None else f"{arm['probe_ea_stall_to_busy']:.2f}"
        lines.append(
            f"| {labels[arm['name']]} | {inter} | {arm['probe_gbs_med']:.1f} | "
            f"{arm['mall_retention_pct']:.1f} | {lat} | {ea} |"
        )
    return "\n".join(lines)


def table_gpu_tiers(data: dict) -> str:
    labels = {
        "T0_256K_x64": "256 KiB (40 WG)",
        "T1_1M_x64": "1 MiB (GL2 hit)",
        "T2_2M_x32": "2 MiB (GL2 edge)",
        "T3_8M_x8": "8 MiB (32 MiB MALL)",
        "T4_16M_x4": "16 MiB (32 MiB MALL)",
        "T5_64M_x2": "64 MiB (LPDDR5X)",
        "T6_128M_x2": "128 MiB (LPDDR5X)",
        "T7_128M_x2_NT": "128 MiB non-temporal",
    }
    lines = [
        "| Working set | Bare (GB/s) | Eff. SCLK (MHz) | GL1 hit (%) | GL2 hit (%) | GL1-to-GL2 (ns) | EA stall/busy | UTCL2 busy (%) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    tiers = data["memory_tier_calibration"]
    if len(tiers) != 8:
        raise ValueError(f"Expected 8 memory tiers, found {len(tiers)}")
    for t in tiers:
        raw = t["raw"]
        eff_sclk = float(raw["GRBM_COUNT"]) / (float(t["bare_ms"]) * 1000.0)
        gl1_hit = 100.0 * (1.0 - float(raw["GL1C_REQ_MISS"]) / float(raw["GL1C_REQ"]))
        lat_cyc = float(raw["GL1C_GL2_REQ_READ_LATENCY"]) / float(raw["GL1C_REQ_MISS"])
        lat_ns = lat_cyc / (eff_sclk / 1000.0)
        lines.append(
            f"| {labels[t['tier']]} | {t['bare_gbs']:.1f} | {eff_sclk:.0f} | {gl1_hit:.1f} | "
            f"{t['gl2_hit_pct']:.2f} | {lat_ns:.1f} | {t['ea_stall_to_busy']:.2f} | {t['utcl2_busy_pct']:.1f} |"
        )
    return "\n".join(lines)


def table_allocators(data: dict) -> str:
    labels = {
        "hipMalloc_2G": "`hipMalloc`",
        "hipHostMalloc_2G": "`hipHostMalloc`",
        "mmap_2M_THP_reg_2G": "`mmap` (2 MiB THP) + `hipHostRegister`",
        "mmap_4K_reg_2G": "`mmap` (4 KiB) + `hipHostRegister`",
    }
    order = ["hipMalloc_2G", "hipHostMalloc_2G", "mmap_2M_THP_reg_2G", "mmap_4K_reg_2G"]
    by_name = {a["name"]: a for a in data["e2b_allocators"]}
    if set(by_name) != set(order):
        raise ValueError(f"Unexpected allocator keys: {sorted(by_name)}")
    if not (by_name["mmap_2M_THP_reg_2G"]["thp_verified"] and math.isclose(by_name["mmap_2M_THP_reg_2G"]["anon_huge_mb"], 2048.0)):
        raise ValueError("2 MiB THP arm must record 2048.0 MiB verified THP")
    if by_name["mmap_4K_reg_2G"]["anon_huge_mb"] != 0.0:
        raise ValueError("4 KiB control arm must record 0.0 MiB THP")
    lines = [
        "| Allocator (2 GiB GTT) | Host THP (MiB) | Stream (GB/s) | Stream UTCL2 (%) | Coalesced scatter (GB/s) | Scatter UTCL2 (%) | Uncoalesced (GB/s) | 512 MiB chase (ns) | 2 GiB chase (ns) | IOMMU PTE misses |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in order:
        a = by_name[name]
        thp_s = "n/a" if name in ("hipMalloc_2G", "hipHostMalloc_2G") else f"{a['anon_huge_mb']:.0f}"
        lines.append(
            f"| {labels[name]} | {thp_s} | {a['stream_2g_gbs']:.1f} | {a['stream_utcl2_pct']:.1f} | "
            f"{a['coalesced_scatter_gbs']:.1f} | {a['coalesced_scatter_utcl2_pct']:.1f} | "
            f"{a['scatter_720k_gbs']:.1f} | {a['lat_512m_64k_ns']:.1f} | "
            f"{a['lat_2g_2m_ns']:.1f} | {a['iommu_delta']['pte_mis']} |"
        )
    return "\n".join(lines)


def table_lds(data: dict) -> str:
    lines = [
        "| Pattern | Width (B) | Bandwidth (TB/s) | Conflict ratio (%) | Conflict cyc / inst | LDS wait (%) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    rows = data["e3_lds_bank_conflicts"]
    if len(rows) != 18:
        raise ValueError(f"Expected 18 LDS rows, found {len(rows)}")
    for r in rows:
        lines.append(
            f"| `{r['label']}` | {r['elem_bytes']} | {r['tbs']:.3f} | "
            f"{r['bc_pct_idx']:.1f} | {r['bc_per_lds_inst']:.2f} | {r['lds_wait_pct']:.1f} |"
        )
    return "\n".join(lines)


def table_compute(data: dict) -> str:
    theo = {
        "WMMA_IU4_acc4": 118.78,
        "WMMA_BF16_acc4": 59.39,
        "WMMA_IU8_acc4": 59.39,
        "WMMA_FP16_acc4": 59.39,
    }
    units = {
        "WMMA_IU4_acc4": "TOPS",
        "WMMA_BF16_acc4": "TFLOPS",
        "WMMA_IU8_acc4": "TOPS",
        "WMMA_FP16_acc4": "TFLOPS",
        "SDOT4_INT8": "TOPS",
        "VOPD_FP32_FMA": "TFLOPS",
    }
    lines = [
        "| Kernel | Throughput | Peak (%) | VGPRs | Scratch (B) | Waves / CU | Dual-issue (%) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    rows = data["e4a_wmma_peak_vgpr"]
    if len(rows) != 13:
        raise ValueError(f"Expected 13 compute rows, found {len(rows)}")
    for r in rows:
        lbl = r["label"]
        unit = units.get(lbl, "TFLOPS")
        peak_s = f"{100.0 * r['tops'] / theo[lbl]:.1f}" if lbl in theo else "n/a"
        lines.append(
            f"| `{lbl}` | {r['tops']:.2f} {unit} | {peak_s} | {r['vgpr']} | "
            f"{r['scratch']} | {r['waves_per_cu']:.2f} | {r['dual_valu_pct']:.1f} |"
        )
    return "\n".join(lines)


def table_small_gemm(data: dict) -> str:
    lines = [
        "| M | BF16 WMMA (ms) | IU8 WMMA (ms) | SUDOT4 (ms) | IU8 vs SUDOT4 |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]
    rows = data["e4b_gemm_crossover"]
    if len(rows) != 7:
        raise ValueError(f"Expected 7 small-GEMM rows, found {len(rows)}")
    for r in rows:
        ratio = speedup_ratio(float(r["sdot4_ms"]), float(r["iu8_ms"]))
        lines.append(
            f"| {r['M']} | {r['bf16_ms']:.4f} | {r['iu8_ms']:.4f} | "
            f"{r['sdot4_ms']:.4f} | {ratio:.2f}x |"
        )
    return "\n".join(lines)


def table_uma_crossover(data: dict) -> str:
    size_names = {
        1024: "1 KiB",
        4096: "4 KiB",
        16384: "16 KiB",
        65536: "64 KiB",
        262144: "256 KiB",
        1048576: "1 MiB",
        4194304: "4 MiB",
    }
    lines = [
        "| Size | CPU warm (us) | CPU cold DRAM (us) | GPU sync (us) | GPU async (us) | Warm vs async | Cold vs async |",
        "| ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    rows = data["e5b_cpu_gpu_crossover"]
    if len(rows) != 7:
        raise ValueError(f"Expected 7 UMA crossover rows, found {len(rows)}")
    for r in rows:
        w = fmt_winner(float(r["cpu_avx512_1t_us"]), float(r["gpu_async_us"]))
        c = fmt_winner(float(r["cpu_cold_1t_us"]), float(r["gpu_async_us"]))
        if not w.startswith(r["winner_warm_vs_async"]):
            raise ValueError(f"Warm winner mismatch at {r['bytes']} B")
        if not c.startswith(r["winner_cold_vs_async"]):
            raise ValueError(f"Cold winner mismatch at {r['bytes']} B")
        lines.append(
            f"| {size_names[r['bytes']]} | {r['cpu_avx512_1t_us']:.3f} | {r['cpu_cold_1t_us']:.3f} | "
            f"{r['gpu_sync_us']:.2f} | {r['gpu_async_us']:.2f} | {w} | {c} |"
        )
    return "\n".join(lines)


def table_dlc_hit_control(data: dict) -> str:
    ctrl = data["e1_flush_control_and_dlc_hit_policy"]
    rows = ctrl["rows"]
    if len(rows) != 6:
        raise ValueError(f"Expected 6 dlc flush control rows, found {len(rows)}")
    by_case = {r["case"]: r for r in rows}
    clean_nt = check_positive_finite(float(by_case["clean_flush_128m_nt"]["bw_med_gbs"]), "clean_flush_128m_nt")
    if clean_nt >= 256.0:
        raise ValueError(f"Clean-flushed 64 MiB NT read {clean_nt} GB/s must stay below 256.0 GB/s wire peak")
    direct_nt = check_positive_finite(float(by_case["direct_hot16m_nt"]["bw_med_gbs"]), "direct_hot16m_nt")
    if direct_nt <= 500.0:
        raise ValueError(f"Direct MALL-resident NT read {direct_nt} GB/s must hit MALL (>500 GB/s)")
    lines = [
        "| Control case (median of 5 runs) | Read BW (GB/s) | Hot 16 MiB probe (GB/s) |",
        "| --- | ---: | ---: |",
    ]
    for r in rows:
        bw = check_positive_finite(float(r["bw_med_gbs"]), r["case"])
        pr = "n/a" if r["probe_med_gbs"] is None else f"{float(r['probe_med_gbs']):.2f}"
        lines.append(f"| {r['label']} | {bw:.2f} | {pr} |")
    return "\n".join(lines)


def table_gtt_coherence(data: dict) -> str:
    labels = {
        "hipMalloc": "`hipMalloc`",
        "hipHostMalloc_Default": "`hipHostMalloc` (default, coherent)",
        "hipHostMalloc_NonCoherent": "`hipHostMalloc` (`NonCoherent`)",
        "mmap_2M_THP_reg": "`mmap` (2 MiB THP) + `hipHostRegister`",
        "mmap_4K_reg": "`mmap` (4 KiB) + `hipHostRegister`",
    }
    rows = data["allocators"]
    if len(rows) != 5:
        raise ValueError(f"Expected 5 GTT coherence allocators, found {len(rows)}")
    by_name = {r["name"]: r for r in rows}
    nc = by_name["hipHostMalloc_NonCoherent"]
    if nc["pmc_2048m"]["gl2_hit_pct"] < 98.0 or nc["span_lat_ns"]["2048"] >= 90.0:
        raise ValueError("hipHostMalloc_NonCoherent control must restore GL2 caching (>=98%) and <90 ns at 2 GiB")
    for coh in ("hipHostMalloc_Default", "mmap_2M_THP_reg", "mmap_4K_reg"):
        if by_name[coh]["pmc_2048m"]["gl2_hit_pct"] > 1.0:
            raise ValueError(f"Coherent allocator {coh} unexpectedly cached in GL2")
    lines = [
        "| Allocator (2 MiB stride) | 16 MiB (ns) | 512 MiB (ns) | 2048 MiB (ns) | 4096 MiB (ns) | GL1 @ 16M (%) | GL2 @ 2048M (%) | GL2 @ 4096M (%) | UTCL2 @ 4096M (%) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        sp = r["span_lat_ns"]
        lines.append(
            f"| {labels[r['name']]} | {sp['16']:.2f} | {sp['512']:.2f} | {sp['2048']:.2f} | {sp['4096']:.2f} | "
            f"{r['pmc_16m']['gl1_hit_pct']:.2f} | {r['pmc_2048m']['gl2_hit_pct']:.2f} | "
            f"{r['pmc_4096m']['gl2_hit_pct']:.2f} | {r['pmc_4096m']['utcl2_busy_pct']:.2f} |"
        )
    return "\n".join(lines)


def table_tiled_gemm(data: dict) -> str:
    ver = {v["name"]: v["max_abs_err"] for v in data["verification"]}
    for exact in ("tiled_wmma_iu8", "tiled_sdot4", "rocblas_i8"):
        if ver.get(exact) != 0.0:
            raise ValueError(f"Exact INT8 verification failed for {exact}: {ver.get(exact)}")
    if ver.get("neg_control_corrupt_1_weight", 0.0) <= 0.0:
        raise ValueError("Negative control must detect corrupted weight entry")
    rows = data["rows"]
    if len(rows) != 9:
        raise ValueError(f"Expected 9 tiled GEMM rows, found {len(rows)}")
    lines = [
        "| M | Tiled WMMA-IU8 (ms) | Tiled SUDOT4 (ms) | `rocBLAS` INT8 (ms) | `rocBLAS` BF16 (ms) | `rocBLAS` FP16 (ms) | `hipBLASLt` BF16 (ms) | `hipBLASLt` vs `rocBLAS` BF16 |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        rb_bf = check_positive_finite(float(r["rocblas_bf16_ms"]), "rocblas_bf16_ms")
        hlt_bf = check_positive_finite(float(r["hipblaslt_bf16_ms"]), "hipblaslt_bf16_ms")
        ratio = rb_bf / hlt_bf
        lines.append(
            f"| {r['M']} | {r['tiled_wmma_iu8_ms']:.4f} | {r['tiled_sdot4_ms']:.4f} | "
            f"{r['rocblas_i8_ms']:.4f} | {rb_bf:.4f} | {r['rocblas_fp16_ms']:.4f} | "
            f"{hlt_bf:.4f} | {ratio:.2f}x |"
        )
    return "\n".join(lines)


def table_dpm_abba(data: dict) -> str:
    if data.get("order") != ["A1", "B1", "B2", "A2"]:
        raise ValueError(f"Expected AB/BA order A1,B1,B2,A2, got {data.get('order')}")
    for idle in data["idle_samples"]:
        if float(idle["gfx_act_pct"]) > 5.0:
            raise ValueError(f"Unsettled idle sample in {idle['arm']}: gfx_act_pct={idle['gfx_act_pct']}")
    for m in data["microbenchmarks"]:
        if int(m["n_used_samples"]) < 40 or float(m["gfxclk_mhz"]) < 2800.0:
            raise ValueError(f"Unsettled microbenchmark telemetry in {m['arm']} {m['workload']}")
    rows = data["llm_workloads"]
    if len(rows) != 8:
        raise ValueError(f"Expected 8 LLM AB/BA rows (4 arms x 2 models), found {len(rows)}")
    lines = [
        "| Model | Arm | DPM | Prefill (t/s) | Prefill power (W) | Prefill GFX (MHz) | Decode (t/s) | Decode power (W) | Decode GFX (MHz) | Decode (tok/J) |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for model in ("Nemotron-30B-A3B-IQ4_NL_M", "NemoChonk-95B-A7B-UD-Q4_K_XL"):
        sub = [r for r in rows if r["model"] == model]
        if [r["arm"] for r in sub] != ["A1", "B1", "B2", "A2"]:
            raise ValueError(f"Incomplete AB/BA arms for {model}")
        short = "Nemotron-30B-A3B (`pp2048`/`tg256`)" if "30B" in model else "NemoChonk-95B-A7B (`pp512`/`tg64`)"
        for r in sub:
            pp_t = r["pp_telem"]
            tg_t = r["tg_telem"]
            tg_tps = check_positive_finite(float(r["tg_tps"]), f"{model} {r['arm']} tg_tps")
            tg_w = check_positive_finite(float(tg_t["socket_power_w"]), f"{model} {r['arm']} tg_w")
            tpj = tg_tps / tg_w
            if not math.isclose(tpj, float(r["tg_tok_per_j"]), abs_tol=0.002, rel_tol=0.0):
                raise ValueError(f"tok/J mismatch for {model} {r['arm']}")
            lines.append(
                f"| {short} | {r['arm']} | `{r['dpm']}` | {r['pp_tps']:.2f} | {pp_t['socket_power_w']:.1f} | "
                f"{pp_t['gfxclk_mhz']:.0f} | {tg_tps:.2f} | {tg_w:.1f} | {tg_t['gfxclk_mhz']:.0f} | {tpj:.3f} |"
            )
    return "\n".join(lines)


def table_coherence_escape(data: dict) -> str:
    rows = data["exp_a_coherence_escape_512kib"]
    if len(rows) != 8:
        raise ValueError(f"Expected 8 coherence escape rows, found {len(rows)}")
    by_name = {r["name"]: r for r in rows}
    cached_arms = (
        "hipMalloc",
        "hipHostRegister_ReadOnly",
        "hipHostRegister_Portable_ReadOnly",
        "hipHostMalloc_NonCoherent",
        "hipMallocManaged_CoarseGrain",
    )
    coherent_arms = (
        "hipHostRegister_Default",
        "hipHostMalloc_Default",
        "hipMallocManaged_Default",
    )
    for name in cached_arms:
        r = by_name[name]
        if float(r["gl2_hit_pct"]) < 90.0 or float(r["lat_ns_med"]) >= 85.0:
            raise ValueError(
                f"Cached/escape arm {name} must restore GL2 caching (>=90%) and <85 ns, "
                f"got GL2={r['gl2_hit_pct']}% lat={r['lat_ns_med']} ns"
            )
    for name in coherent_arms:
        r = by_name[name]
        if float(r["gl2_hit_pct"]) >= 1.0 or float(r["lat_ns_med"]) <= 110.0:
            raise ValueError(
                f"Coherent arm {name} must bypass GL2 (<1%) and exceed 110 ns, "
                f"got GL2={r['gl2_hit_pct']}% lat={r['lat_ns_med']} ns"
            )
    labels = {
        "hipMalloc": "`hipMalloc`",
        "hipHostRegister_Default": "`hipHostRegister` (`Default`)",
        "hipHostRegister_ReadOnly": "`hipHostRegister` (`ReadOnly`)",
        "hipHostRegister_Portable_ReadOnly": "`hipHostRegister` (`Portable` + `ReadOnly`)",
        "hipHostMalloc_Default": "`hipHostMalloc` (`Default`)",
        "hipHostMalloc_NonCoherent": "`hipHostMalloc` (`NonCoherent`)",
        "hipMallocManaged_Default": "`hipMallocManaged` (raw)",
        "hipMallocManaged_CoarseGrain": "`hipMallocManaged` + `CoarseGrain`",
    }
    lines = [
        "| Allocator / flags (512 KiB) | Latency (ns) | GL2 hit (%) | EA read (MB) |",
        "| --- | ---: | ---: | ---: |",
    ]
    for r in rows:
        lat = check_positive_finite(float(r["lat_ns_med"]), f"{r['name']} lat_ns_med")
        ea = check_positive_finite(float(r["ea_rd_bytes_mb"]), f"{r['name']} ea_rd_bytes_mb")
        lines.append(f"| {labels[r['name']]} | {lat:.2f} | {float(r['gl2_hit_pct']):.2f} | {ea:.2f} |")
    return "\n".join(lines)


def table_slc_vs_dlc_l0_gl2(data: dict) -> str:
    rows = data["exp_b_slc_vs_dlc_l0_gl2"]
    if len(rows) != 9:
        raise ValueError(f"Expected 9 slc-vs-dlc rows, found {len(rows)}")
    by_name = {r["name"]: r for r in rows}
    by_pat: dict[int, set[str]] = {}
    for r in rows:
        chk = str(r.get("xor_checksum", ""))
        if not chk or chk == "00000000":
            raise ValueError(f"Missing or zero XOR checksum in {r['name']}")
        by_pat.setdefault(int(r["pattern"]), set()).add(chk)
        hot = check_positive_finite(float(r["hot_probe_gbs_med"]), f"{r['name']} hot_probe_gbs_med")
        if int(r["mode"]) == 0:
            if hot > 260.0:
                raise ValueError(f"Cached arm {r['name']} should evict MALL (<=260 GB/s), got {hot}")
        else:
            if hot < 550.0:
                raise ValueError(f"dlc arm {r['name']} must protect hot 16 MiB MALL (>=550 GB/s), got {hot}")
    for pat, chks in by_pat.items():
        if len(chks) != 1:
            raise ValueError(f"XOR checksum mismatch across modes in pattern {pat}: {sorted(chks)}")
    for name in (
        "single_b128_cached",
        "single_b128_nt_builtin",
        "single_b128_isa_dlc",
        "intrawave_4xb32_cached",
        "intrawave_4xb32_nt",
        "intrawave_4xb32_dlc",
    ):
        if float(by_name[name]["ea_amp_factor"]) > 1.02:
            raise ValueError(f"Expected ~1.00x EA on {name}, got {by_name[name]['ea_amp_factor']}x")
    nt_gl2 = by_name["gl2_halfline_nt"]
    if float(nt_gl2["ea_amp_factor"]) < 1.75 or float(nt_gl2["gl2_hit_pct"]) > 10.0:
        raise ValueError(
            f"slc dlc must bypass GL2 on gl2_halfline (>=1.75x EA, <=10% GL2), "
            f"got {nt_gl2['ea_amp_factor']}x and {nt_gl2['gl2_hit_pct']}%"
        )
    for name in ("gl2_halfline_cached", "gl2_halfline_dlc"):
        r = by_name[name]
        if float(r["ea_amp_factor"]) > 1.15 or float(r["gl2_hit_pct"]) < 40.0:
            raise ValueError(
                f"{name} must keep GL2 reuse (<=1.15x EA, >=40% GL2), "
                f"got {r['ea_amp_factor']}x and {r['gl2_hit_pct']}%"
            )
    lines = [
        "| Access pattern | Load modifier | Stream (GB/s) | Hot 16 MiB probe (GB/s) | GL2 hit (%) | EA read (MiB) | EA amp |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        st = check_positive_finite(float(r["stream_gbs_med"]), f"{r['name']} stream_gbs_med")
        hp = check_positive_finite(float(r["hot_probe_gbs_med"]), f"{r['name']} hot_probe_gbs_med")
        ea = check_positive_finite(float(r["ea_rd_mib"]), f"{r['name']} ea_rd_mib")
        amp = check_positive_finite(float(r["ea_amp_factor"]), f"{r['name']} ea_amp_factor")
        lines.append(
            f"| {r['pattern_label']} | {r['mode_label']} | {st:.2f} | {hp:.2f} | "
            f"{float(r['gl2_hit_pct']):.2f} | {ea:.2f} | {amp:.2f}x |"
        )
    return "\n".join(lines)


def all_tables() -> dict[str, str]:
    df = json.loads((RESULTS / "df_mall_direct_counters.json").read_text(encoding="utf-8"))
    mt = json.loads((RESULTS / "mall_bypass_and_gpu_tlb.json").read_text(encoding="utf-8"))
    pmu = json.loads((RESULTS / "pmu_rocm102_audit.json").read_text(encoding="utf-8"))
    lds = json.loads((RESULTS / "lds_and_wmma_roofline.json").read_text(encoding="utf-8"))
    uma = json.loads((RESULTS / "uma_coherence_and_special_pmus.json").read_text(encoding="utf-8"))
    gtt = json.loads((RESULTS / "gtt_coherence_gap.json").read_text(encoding="utf-8"))
    tgemm = json.loads((RESULTS / "tiled_gemm_crossover.json").read_text(encoding="utf-8"))
    dpm = json.loads((RESULTS / "dpm_abba_sweep.json").read_text(encoding="utf-8"))
    coh = json.loads((RESULTS / "coherence_escape_and_slc_refetch.json").read_text(encoding="utf-8"))
    if struct.calcsize(GPU_METRICS_V3_0_FMT) != 264:
        raise ValueError(f"gpu_metrics_v3_0 struct size must be 264 B, got {struct.calcsize(GPU_METRICS_V3_0_FMT)}")
    return {
        "mall_cliff": table_mall_cliff(df),
        "df_8pmc": table_df_8pmc(df),
        "mall_bypass": table_mall_bypass(mt),
        "dlc_hit_control": table_dlc_hit_control(mt),
        "slc_vs_dlc_l0_gl2": table_slc_vs_dlc_l0_gl2(coh),
        "gpu_tiers": table_gpu_tiers(pmu),
        "allocators": table_allocators(mt),
        "gtt_coherence": table_gtt_coherence(gtt),
        "coherence_escape": table_coherence_escape(coh),
        "lds": table_lds(lds),
        "compute": table_compute(lds),
        "small_gemm": table_small_gemm(lds),
        "tiled_gemm": table_tiled_gemm(tgemm),
        "uma_crossover": table_uma_crossover(uma),
        "dpm_abba": table_dpm_abba(dpm),
    }


def main() -> int:
    tables = all_tables()
    if "--print" in sys.argv:
        for name, tbl in tables.items():
            print(f"=== {name} ===\n{tbl}\n")
        return 0
    note = FINDINGS.read_text(encoding="utf-8")
    missing = [name for name, tbl in tables.items() if note.count("\n\n" + tbl + "\n\n") != 1]
    if missing:
        print("Measurement table mismatch in docs/findings.md:", ", ".join(missing), file=sys.stderr)
        return 1
    print(f"PASS {len(tables)} published measurement tables match results/*.json verbatim")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
