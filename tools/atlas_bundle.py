#!/usr/bin/env python3
"""Standardized, forward-extensible measurement bundle schema (atlas_bundle_v1).

Pure Python 3.10+ standard library only (zero third-party dependencies, zero sudo).

Three-layer design:
  1. Stable versioned envelope + hardware/OS/firmware provenance + automated PII hygiene.
  2. Extensible `probes` map: each probe entry carries normalized `metrics[]`
     ({name, value, unit, kind}) and `controls[]` ({name, passed}), plus either an
     embedded lossless `raw` payload or a SHA-256-bound `raw_ref` path.
  3. Forward compatibility: unknown future probe IDs, new metric names, and optional
     `extensions` dicts pass validation and flow straight into comparisons and
     CSV/JSONL exports without requiring a schema version bump.
"""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
import io
import json
import math
import os
import platform
import re
import shutil
import statistics
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

SCHEMA_VERSION = "atlas_bundle_v1"
VALID_KINDS = ("invariant", "board_dependent", "diagnostic")
VALID_STATUSES = ("ok", "skipped", "error")
BUNDLE_ID_RE = re.compile(r"^[a-zA-Z0-9._-]+$")

# Privacy patterns built without literal personal directory examples in source code.
_HOME_SEG = "/" + "home" + "/"
_USERS_SEG = "/" + "Users" + "/"
HOME_PATH_RE = re.compile(re.escape(_HOME_SEG) + r"[a-zA-Z0-9_.-]+/")
USERS_PATH_RE = re.compile(re.escape(_USERS_SEG) + r"[a-zA-Z0-9_.-]+/")
UUID_KV_RE = re.compile(r"\b(root|resume)=UUID=[0-9a-fA-F-]+")
BY_UUID_RE = re.compile(r"/dev/disk/by-uuid/[0-9a-fA-F-]+")
BY_PARTUUID_RE = re.compile(r"/dev/disk/by-partuuid/[0-9a-fA-F-]+")

# Default tolerances for classifying hardware invariants as MATCH vs DIFF across boards.
UNIT_INVARIANT_TOL_ABS: dict[str, float] = {
    "pct": 3.0,
    "x": 0.15,
    "ns": 8.0,
    "count": 0.0,
    "B": 0.0,
    "MiB": 0.0,
}

MetricExtractor = Callable[[dict[str, Any]], tuple[list[dict[str, Any]], list[dict[str, Any]]]]


@dataclass(frozen=True)
class ProbeSpec:
    probe_id: str
    script: str | None
    output_filename: str
    probe_version: str
    description: str
    extractor: MetricExtractor


def _is_finite_number(val: Any) -> bool:
    if isinstance(val, bool):
        return False
    if not isinstance(val, (int, float)):
        return False
    return math.isfinite(float(val))


def make_metric(
    name: str,
    value: float | int,
    unit: str,
    kind: str,
    *,
    tol_abs: float | None = None,
) -> dict[str, Any]:
    if not _is_finite_number(value):
        raise ValueError(f"Metric {name!r} has non-finite value: {value!r}")
    if kind not in VALID_KINDS:
        raise ValueError(f"Metric {name!r} has invalid kind: {kind!r}")
    rec: dict[str, Any] = {
        "name": name,
        "value": round(float(value), 6) if isinstance(value, float) else int(value),
        "unit": unit,
        "kind": kind,
    }
    if tol_abs is not None:
        rec["tol_abs"] = float(tol_abs)
    return rec


def make_control(name: str, passed: bool, detail: str | None = None) -> dict[str, Any]:
    rec: dict[str, Any] = {"name": name, "passed": bool(passed)}
    if detail:
        rec["detail"] = detail
    return rec


def canonical_raw_sha256(raw: Any) -> str:
    encoded = json.dumps(raw, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def sanitize_text(text: str) -> str:
    out = HOME_PATH_RE.sub("<home>/", text)
    out = USERS_PATH_RE.sub("<home>/", out)
    out = UUID_KV_RE.sub(r"\1=UUID=<redacted>", out)
    out = BY_UUID_RE.sub("/dev/disk/by-uuid/<redacted>", out)
    out = BY_PARTUUID_RE.sub("/dev/disk/by-partuuid/<redacted>", out)
    return out


def sanitize_value(obj: Any) -> Any:
    if isinstance(obj, str):
        return sanitize_text(obj)
    if isinstance(obj, list):
        return [sanitize_value(v) for v in obj]
    if isinstance(obj, dict):
        return {sanitize_text(str(k)): sanitize_value(v) for k, v in obj.items()}
    return obj


def find_privacy_leaks(obj: Any, path: str = "$") -> list[str]:
    leaks: list[str] = []
    if isinstance(obj, str):
        if HOME_PATH_RE.search(obj) or USERS_PATH_RE.search(obj):
            leaks.append(f"{path}: contains local user home path")
        if UUID_KV_RE.search(obj) or BY_UUID_RE.search(obj) or BY_PARTUUID_RE.search(obj):
            leaks.append(f"{path}: contains raw disk UUID")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            leaks.extend(find_privacy_leaks(item, f"{path}[{idx}]"))
    elif isinstance(obj, dict):
        for key, val in obj.items():
            leaks.extend(find_privacy_leaks(str(key), f"{path}.<key:{key}>"))
            leaks.extend(find_privacy_leaks(val, f"{path}.{key}"))
    return leaks


def slugify(text: str, fallback: str = "board") -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "-", text.strip().lower()).strip("-._")
    return cleaned[:48] if cleaned else fallback


# ---------------------------------------------------------------------------
# Built-in probe metric & control extractors (backward-compatible with results/)
# ---------------------------------------------------------------------------

def _extract_df_mall_counters(raw: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    metrics: list[dict[str, Any]] = []
    controls: list[dict[str, Any]] = []
    cliff = {r["label"]: r for r in raw.get("cliff_sweep", []) if isinstance(r, dict) and "label" in r}
    label_map = (
        ("16M_CACHED", "mall.hit_rate_16mib", "mall_hit_pct", "pct", "invariant"),
        ("32M_CACHED", "mall.hit_rate_32mib", "mall_hit_pct", "pct", "invariant"),
        ("64M_CACHED", "mall.hit_rate_64mib", "mall_hit_pct", "pct", "invariant"),
        ("128M_CACHED", "mall.hit_rate_128mib", "mall_hit_pct", "pct", "invariant"),
        ("16M_NT_BYPASS", "mall.hit_rate_16mib_nt", "mall_hit_pct", "pct", "invariant"),
        ("16M_CACHED", "mall.bw_16mib_cached", "kernel_gbs", "GB/s", "board_dependent"),
        ("128M_CACHED", "dram.bw_128mib_cached", "kernel_gbs", "GB/s", "board_dependent"),
    )
    for lbl, mname, key, unit, kind in label_map:
        if lbl in cliff and _is_finite_number(cliff[lbl].get(key)):
            metrics.append(make_metric(mname, float(cliff[lbl][key]), unit, kind))

    rw = {r["tag"]: r for r in raw.get("rw_and_per_master_8pmc", []) if isinstance(r, dict) and "tag" in r}
    if "GPU_WRITE_128M_DRAM" in rw and _is_finite_number(rw["GPU_WRITE_128M_DRAM"].get("dram_wr_gbs")):
        metrics.append(make_metric("dram.bw_128mib_write", float(rw["GPU_WRITE_128M_DRAM"]["dram_wr_gbs"]), "GB/s", "board_dependent"))

    if cliff:
        all_rr = all(math.isclose(float(r.get("min_rr", 0.0)), 1.0, abs_tol=1e-6) for r in cliff.values())
        if rw:
            all_rr = all_rr and all(
                math.isclose(float(r.get("pass_a_rr", 0.0)), 1.0, abs_tol=1e-6)
                and math.isclose(float(r.get("pass_b_rr", 0.0)), 1.0, abs_tol=1e-6)
                for r in rw.values()
            )
        controls.append(make_control("df_running_ratio_1_0", all_rr))
    if "16M_CACHED" in cliff:
        controls.append(make_control("mall_hit_high_at_16mib", float(cliff["16M_CACHED"]["mall_hit_pct"]) >= 90.0))
    if "16M_NT_BYPASS" in cliff:
        controls.append(make_control("nt_bypasses_mall", float(cliff["16M_NT_BYPASS"]["mall_hit_pct"]) <= 5.0))
    if "GPU_WRITE_128M_DRAM" in rw:
        controls.append(make_control("write_only_gcm_read_near_zero", float(rw["GPU_WRITE_128M_DRAM"]["gpu_gcm_rd_gbs"]) < 5.0))
    return metrics, controls


def _extract_mall_and_tlb(raw: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    metrics: list[dict[str, Any]] = []
    controls: list[dict[str, Any]] = []
    e1 = raw.get("e1_mall_bypass", {})
    if _is_finite_number(e1.get("hot_ref_gbs")):
        metrics.append(make_metric("mall.hot_ref_bw", float(e1["hot_ref_gbs"]), "GB/s", "board_dependent"))
    if _is_finite_number(e1.get("cold_ref_gbs")):
        metrics.append(make_metric("mall.cold_ref_bw", float(e1["cold_ref_gbs"]), "GB/s", "board_dependent"))
    arms = {a["name"]: a for a in e1.get("arms", []) if isinstance(a, dict) and "name" in a}
    arm_map = (
        ("ARM1_READ_CACHED", "mall.retention_cached_read"),
        ("ARM2_READ_NT_BUILTIN", "mall.retention_nt_builtin"),
        ("ARM4_READ_ISA_SLC", "mall.retention_isa_slc"),
        ("ARM5_READ_ISA_DLC", "mall.retention_isa_dlc"),
        ("ARM14_CPU_16T_STREAM_128M", "mall.retention_cpu_stream"),
    )
    for arm_name, mname in arm_map:
        if arm_name in arms and _is_finite_number(arms[arm_name].get("mall_retention_pct")):
            metrics.append(make_metric(mname, float(arms[arm_name]["mall_retention_pct"]), "pct", "invariant", tol_abs=12.0))

    flush_rows = {
        r["case"]: r
        for r in raw.get("e1_flush_control_and_dlc_hit_policy", {}).get("rows", [])
        if isinstance(r, dict) and "case" in r
    }
    if "clean_flush_128m_nt" in flush_rows:
        bw = float(flush_rows["clean_flush_128m_nt"]["bw_med_gbs"])
        metrics.append(make_metric("mall.dlc_clean_flush_bw", bw, "GB/s", "board_dependent"))
        controls.append(make_control("clean_flush_nt_below_wire_ceiling", bw < 256.0))
    if "direct_hot16m_nt" in flush_rows:
        bw = float(flush_rows["direct_hot16m_nt"]["bw_med_gbs"])
        metrics.append(make_metric("mall.dlc_direct_hot_bw", bw, "GB/s", "board_dependent"))
        controls.append(make_control("direct_hot_nt_hits_mall", bw > 500.0))

    allocs = {a["name"]: a for a in raw.get("e2b_allocators", []) if isinstance(a, dict) and "name" in a}
    if "mmap_2M_THP_reg_2G" in allocs:
        a = allocs["mmap_2M_THP_reg_2G"]
        metrics.append(make_metric("tlb.thp_2m_utcl2_busy", float(a["stream_utcl2_pct"]), "pct", "invariant", tol_abs=5.0))
        if isinstance(a.get("iommu_delta"), dict) and _is_finite_number(a["iommu_delta"].get("pte_mis")):
            metrics.append(make_metric("tlb.thp_2m_iommu_pte_misses", int(a["iommu_delta"]["pte_mis"]), "count", "board_dependent"))
        controls.append(make_control("thp_2048mib_verified", bool(a.get("thp_verified")) and math.isclose(float(a.get("anon_huge_mb", 0.0)), 2048.0)))
    if "mmap_4K_reg_2G" in allocs:
        a = allocs["mmap_4K_reg_2G"]
        metrics.append(make_metric("tlb.4k_utcl2_busy", float(a["stream_utcl2_pct"]), "pct", "invariant", tol_abs=10.0))
        if isinstance(a.get("iommu_delta"), dict) and _is_finite_number(a["iommu_delta"].get("pte_mis")):
            metrics.append(make_metric("tlb.4k_iommu_pte_misses", int(a["iommu_delta"]["pte_mis"]), "count", "board_dependent"))

    isa = raw.get("e1_compiled_isa", {})
    if isinstance(isa, dict) and isa:
        nt_load_lines = " ".join(isa.get("_Z12k_inter_readILi1EEvPK15HIP_vector_typeIfLj4EEPfm", []))
        nt_store_lines = " ".join(isa.get("_Z13k_inter_writeILi1EEvP15HIP_vector_typeIfLj4EEm", []))
        controls.append(make_control("nt_load_emits_slc_dlc", "slc dlc" in nt_load_lines))
        controls.append(make_control("nt_store_emits_glc_slc_dlc", "glc slc dlc" in nt_store_lines))
    if "ARM5_READ_ISA_DLC" in arms:
        controls.append(make_control("isa_dlc_protects_mall", float(arms["ARM5_READ_ISA_DLC"]["mall_retention_pct"]) >= 85.0))
    return metrics, controls


def _extract_coherence_escape(raw: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    metrics: list[dict[str, Any]] = []
    controls: list[dict[str, Any]] = []
    exp_a = {r["name"]: r for r in raw.get("exp_a_coherence_escape_512kib", []) if isinstance(r, dict) and "name" in r}
    a_map = (
        ("hipMalloc", "coherence.hipmalloc_gl2_hit", "gl2_hit_pct", "pct", "invariant"),
        ("hipHostRegister_Default", "coherence.hostreg_default_gl2_hit", "gl2_hit_pct", "pct", "invariant"),
        ("hipHostRegister_ReadOnly", "coherence.hostreg_readonly_gl2_hit", "gl2_hit_pct", "pct", "invariant"),
        ("hipHostMalloc_NonCoherent", "coherence.hostmalloc_noncoherent_gl2_hit", "gl2_hit_pct", "pct", "invariant"),
        ("hipMallocManaged_CoarseGrain", "coherence.managed_coarsegrain_gl2_hit", "gl2_hit_pct", "pct", "invariant"),
        ("hipMalloc", "coherence.hipmalloc_lat_512kib", "lat_ns_med", "ns", "board_dependent"),
        ("hipHostRegister_Default", "coherence.hostreg_default_lat_512kib", "lat_ns_med", "ns", "board_dependent"),
        ("hipHostRegister_ReadOnly", "coherence.hostreg_readonly_lat_512kib", "lat_ns_med", "ns", "board_dependent"),
    )
    for arm_name, mname, key, unit, kind in a_map:
        if arm_name in exp_a and _is_finite_number(exp_a[arm_name].get(key)):
            metrics.append(make_metric(mname, float(exp_a[arm_name][key]), unit, kind))

    cached_names = (
        "hipMalloc",
        "hipHostRegister_ReadOnly",
        "hipHostRegister_Portable_ReadOnly",
        "hipHostMalloc_NonCoherent",
        "hipMallocManaged_CoarseGrain",
    )
    coherent_names = ("hipHostRegister_Default", "hipHostMalloc_Default", "hipMallocManaged_Default")
    if all(n in exp_a for n in cached_names):
        controls.append(make_control("escape_arms_restore_gl2", all(float(exp_a[n]["gl2_hit_pct"]) >= 90.0 for n in cached_names)))
    if all(n in exp_a for n in coherent_names):
        controls.append(make_control("coherent_arms_bypass_gl2", all(float(exp_a[n]["gl2_hit_pct"]) < 1.0 for n in coherent_names)))

    exp_b_rows = raw.get("exp_b_slc_vs_dlc_l0_gl2", [])
    exp_b = {r["name"]: r for r in exp_b_rows if isinstance(r, dict) and "name" in r}
    b_map = (
        ("gl2_halfline_nt", "cache.gl2_halfline_nt_ea_amp", "ea_amp_factor", "x", "invariant"),
        ("gl2_halfline_dlc", "cache.gl2_halfline_dlc_ea_amp", "ea_amp_factor", "x", "invariant"),
        ("gl2_halfline_nt", "cache.gl2_halfline_nt_gl2_hit", "gl2_hit_pct", "pct", "invariant"),
        ("gl2_halfline_dlc", "cache.gl2_halfline_dlc_gl2_hit", "gl2_hit_pct", "pct", "invariant"),
        ("gl2_halfline_dlc", "cache.gl2_halfline_dlc_hot_bw", "hot_probe_gbs_med", "GB/s", "board_dependent"),
    )
    for arm_name, mname, key, unit, kind in b_map:
        if arm_name in exp_b and _is_finite_number(exp_b[arm_name].get(key)):
            tol = 5.0 if unit == "pct" else None
            metrics.append(make_metric(mname, float(exp_b[arm_name][key]), unit, kind, tol_abs=tol))

    if "gl2_halfline_nt" in exp_b and "gl2_halfline_dlc" in exp_b:
        controls.append(
            make_control(
                "slc_dlc_bypasses_gl2",
                float(exp_b["gl2_halfline_nt"]["ea_amp_factor"]) >= 1.75
                and float(exp_b["gl2_halfline_nt"]["gl2_hit_pct"]) <= 10.0,
            )
        )
        controls.append(
            make_control(
                "isa_dlc_keeps_gl2_and_mall",
                float(exp_b["gl2_halfline_dlc"]["ea_amp_factor"]) <= 1.15
                and float(exp_b["gl2_halfline_dlc"]["gl2_hit_pct"]) >= 40.0
                and float(exp_b["gl2_halfline_dlc"]["hot_probe_gbs_med"]) >= 550.0,
            )
        )
    if exp_b_rows:
        by_pat: dict[int, set[str]] = {}
        ok_nonempty = True
        for r in exp_b_rows:
            chk = str(r.get("xor_checksum", ""))
            if not chk or chk == "00000000":
                ok_nonempty = False
            by_pat.setdefault(int(r["pattern"]), set()).add(chk)
        controls.append(make_control("xor_checksums_bit_exact", ok_nonempty and all(len(v) == 1 for v in by_pat.values())))
    return metrics, controls


def _extract_gtt_coherence_gap(raw: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    metrics: list[dict[str, Any]] = []
    controls: list[dict[str, Any]] = []
    allocs = {a["name"]: a for a in raw.get("allocators", []) if isinstance(a, dict) and "name" in a}
    if "hipMalloc" in allocs:
        sp = allocs["hipMalloc"]["span_lat_ns"]
        metrics.append(make_metric("utcl2.hipmalloc_lat_2048m", float(sp["2048"]), "ns", "board_dependent"))
        metrics.append(make_metric("utcl2.hipmalloc_lat_4096m", float(sp["4096"]), "ns", "board_dependent"))
    if "hipHostMalloc_NonCoherent" in allocs:
        nc = allocs["hipHostMalloc_NonCoherent"]
        metrics.append(make_metric("utcl2.noncoherent_lat_2048m", float(nc["span_lat_ns"]["2048"]), "ns", "board_dependent"))
        metrics.append(make_metric("utcl2.noncoherent_gl2_hit_2048m", float(nc["pmc_2048m"]["gl2_hit_pct"]), "pct", "invariant"))
        controls.append(make_control("noncoherent_restores_gl2", float(nc["pmc_2048m"]["gl2_hit_pct"]) >= 98.0))
    if "hipHostMalloc_Default" in allocs:
        df = allocs["hipHostMalloc_Default"]
        step = float(df["span_lat_ns"]["4096"]) - float(df["span_lat_ns"]["2048"])
        metrics.append(make_metric("utcl2.coherent_step_2g_to_4g_ns", step, "ns", "invariant", tol_abs=10.0))
        metrics.append(make_metric("utcl2.default_gl2_hit_2048m", float(df["pmc_2048m"]["gl2_hit_pct"]), "pct", "invariant"))
        metrics.append(make_metric("utcl2.default_busy_4096m", float(df["pmc_4096m"]["utcl2_busy_pct"]), "pct", "invariant", tol_abs=5.0))
        controls.append(make_control("utcl2_2gib_step_visible", step >= 15.0))
    coh_names = ("hipHostMalloc_Default", "mmap_2M_THP_reg", "mmap_4K_reg")
    if all(n in allocs for n in coh_names):
        controls.append(make_control("coherent_allocators_bypass_gl2", all(float(allocs[n]["pmc_2048m"]["gl2_hit_pct"]) <= 1.0 for n in coh_names)))
    return metrics, controls


def _extract_lds_and_wmma(raw: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    metrics: list[dict[str, Any]] = []
    controls: list[dict[str, Any]] = []
    lds = {r["label"]: r for r in raw.get("e3_lds_bank_conflicts", []) if isinstance(r, dict) and "label" in r}
    if "b64_s1_clean" in lds:
        metrics.append(make_metric("lds.b64_clean_bw", float(lds["b64_s1_clean"]["tbs"]), "TB/s", "board_dependent"))
    if "b128_s1_clean" in lds:
        metrics.append(make_metric("lds.b128_clean_bw", float(lds["b128_s1_clean"]["tbs"]), "TB/s", "board_dependent"))
    if "b32_s33_pad4B" in lds:
        metrics.append(make_metric("lds.b32_pad4b_bw", float(lds["b32_s33_pad4B"]["tbs"]), "TB/s", "board_dependent"))
        metrics.append(make_metric("lds.b32_pad4b_conflict_pct", float(lds["b32_s33_pad4B"]["bc_pct_idx"]), "pct", "invariant", tol_abs=0.5))
        controls.append(make_control("lds_padding_zero_conflicts", float(lds["b32_s33_pad4B"]["bc_pct_idx"]) == 0.0))
    if "b32_s32_32way" in lds:
        metrics.append(make_metric("lds.b32_s32_conflict_pct", float(lds["b32_s32_32way"]["bc_pct_idx"]), "pct", "invariant", tol_abs=2.0))
        controls.append(make_control("lds_s32_high_conflicts", float(lds["b32_s32_32way"]["bc_pct_idx"]) >= 90.0))

    comp = {r["label"]: r for r in raw.get("e4a_wmma_peak_vgpr", []) if isinstance(r, dict) and "label" in r}
    comp_map = (
        ("WMMA_IU4_acc4", "compute.wmma_iu4_tops", "tops", "TOPS", "board_dependent"),
        ("WMMA_BF16_acc4", "compute.wmma_bf16_tflops", "tops", "TFLOPS", "board_dependent"),
        ("WMMA_IU8_acc4", "compute.wmma_iu8_tops", "tops", "TOPS", "board_dependent"),
        ("VOPD_FP32_FMA", "compute.vopd_fp32_tflops", "tops", "TFLOPS", "board_dependent"),
        ("VOPD_FP32_FMA", "compute.vopd_dual_issue_pct", "dual_valu_pct", "pct", "invariant"),
    )
    for lbl, mname, key, unit, kind in comp_map:
        if lbl in comp and _is_finite_number(comp[lbl].get(key)):
            metrics.append(make_metric(mname, float(comp[lbl][key]), unit, kind))
    if "VOPD_FP32_FMA" in comp:
        controls.append(make_control("vopd_dual_issue_active", float(comp["VOPD_FP32_FMA"]["dual_valu_pct"]) >= 95.0))

    vgpr_rows = [r for r in raw.get("e4a_wmma_peak_vgpr", []) if isinstance(r, dict) and str(r.get("label", "")).startswith("BF16_VGPR_")]
    if vgpr_rows:
        zero_spill = [int(r["vgpr"]) for r in vgpr_rows if int(r.get("scratch", 0)) == 0]
        spilling = [r for r in vgpr_rows if int(r.get("scratch", 0)) > 0]
        if zero_spill:
            metrics.append(make_metric("compute.vgpr_max_zero_spill", max(zero_spill), "count", "invariant"))
        if spilling:
            first_spill = min(spilling, key=lambda r: int(r["vgpr"]))
            metrics.append(make_metric("compute.vgpr_first_spill_bytes", int(first_spill["scratch"]), "B", "invariant"))
        controls.append(make_control("vgpr_spill_cliff_detected", bool(zero_spill) and bool(spilling)))

    soak_obj = raw.get("e4c_wmma_stapm_15s", {})
    soak_steps = soak_obj.get("soak", []) if isinstance(soak_obj, dict) else []
    if len(soak_steps) >= 20:
        head = statistics.mean(float(s["bf16_tflops"]) for s in soak_steps[:10])
        tail = statistics.mean(float(s["bf16_tflops"]) for s in soak_steps[-10:])
        if head > 0:
            metrics.append(make_metric("soak.bf16_15s_retention_pct", 100.0 * tail / head, "pct", "board_dependent"))
    telem = soak_obj.get("telemetry", []) if isinstance(soak_obj, dict) else []
    if telem:
        last = telem[-1]
        if _is_finite_number(last.get("ppt_w")):
            metrics.append(make_metric("soak.ppt_end_w", float(last["ppt_w"]), "W", "board_dependent"))
        if _is_finite_number(last.get("temp_c")):
            metrics.append(make_metric("soak.temp_end_c", float(last["temp_c"]), "C", "board_dependent"))
    return metrics, controls


def _extract_tiled_gemm(raw: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    metrics: list[dict[str, Any]] = []
    controls: list[dict[str, Any]] = []
    rows = {int(r["M"]): r for r in raw.get("rows", []) if isinstance(r, dict) and "M" in r}
    for m_val in (16, 128):
        if m_val in rows:
            r = rows[m_val]
            metrics.append(
                make_metric(
                    f"gemm.m{m_val}_wmma_vs_sdot4_speedup",
                    float(r["tiled_sdot4_ms"]) / float(r["tiled_wmma_iu8_ms"]),
                    "x",
                    "board_dependent",
                )
            )
    for m_val in (16, 32):
        if m_val in rows:
            r = rows[m_val]
            metrics.append(
                make_metric(
                    f"gemm.m{m_val}_hipblaslt_vs_rocblas_bf16_speedup",
                    float(r["rocblas_bf16_ms"]) / float(r["hipblaslt_bf16_ms"]),
                    "x",
                    "board_dependent",
                )
            )
    if 256 in rows and _is_finite_number(rows[256].get("rocblas_i8_tops")):
        metrics.append(make_metric("gemm.m256_rocblas_i8_tops", float(rows[256]["rocblas_i8_tops"]), "TOPS", "board_dependent"))

    ver = {v["name"]: float(v["max_abs_err"]) for v in raw.get("verification", []) if isinstance(v, dict) and "name" in v}
    if all(k in ver for k in ("tiled_wmma_iu8", "tiled_sdot4", "rocblas_i8")):
        controls.append(make_control("exact_int8_zero_error", all(ver[k] == 0.0 for k in ("tiled_wmma_iu8", "tiled_sdot4", "rocblas_i8"))))
    if "neg_control_corrupt_1_weight" in ver:
        controls.append(make_control("neg_control_corrupt_weight_detected", ver["neg_control_corrupt_1_weight"] > 0.0))
    return metrics, controls


def _extract_uma_and_gaps(raw: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    metrics: list[dict[str, Any]] = []
    controls: list[dict[str, Any]] = []
    pp_stdout = str(raw.get("e5a_coherent_pingpong", {}).get("bare_stdout", ""))
    m_ow = re.search(r"one_way_ns=([0-9]+(?:\.[0-9]+)?)", pp_stdout)
    if m_ow:
        metrics.append(make_metric("uma.pingpong_one_way_ns", float(m_ow.group(1)), "ns", "board_dependent"))
    m_pay = re.search(r"final_payload=([0-9]+(?:\.[0-9]+)?)", pp_stdout)
    if m_pay:
        controls.append(make_control("pingpong_payload_verified", math.isclose(float(m_pay.group(1)), 2201.0, abs_tol=1e-3)))

    rows = raw.get("e5b_cpu_gpu_crossover", [])
    if rows:
        cold_cpu_bytes = [int(r["bytes"]) for r in rows if r.get("winner_cold_vs_async") == "CPU"]
        warm_cpu_bytes = [int(r["bytes"]) for r in rows if r.get("winner_warm_vs_async") == "CPU"]
        if cold_cpu_bytes:
            metrics.append(make_metric("uma.cpu_cold_vs_gpu_async_max_kib", max(cold_cpu_bytes) // 1024, "KiB", "board_dependent"))
        if warm_cpu_bytes:
            metrics.append(make_metric("uma.cpu_warm_vs_gpu_async_max_kib", max(warm_cpu_bytes) // 1024, "KiB", "board_dependent"))
        by_bytes = {int(r["bytes"]): r for r in rows if "bytes" in r}
        if 1024 in by_bytes:
            metrics.append(make_metric("uma.gpu_sync_1kib_us", float(by_bytes[1024]["gpu_sync_us"]), "us", "board_dependent"))
            metrics.append(make_metric("uma.gpu_async_1kib_us", float(by_bytes[1024]["gpu_async_us"]), "us", "board_dependent"))
        consistent = all(
            (float(r["cpu_cold_1t_us"]) < float(r["gpu_async_us"])) == (r["winner_cold_vs_async"] == "CPU")
            for r in rows
        )
        controls.append(make_control("crossover_winners_consistent", consistent))
    return metrics, controls


def _extract_pmu_rocm102(raw: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    metrics: list[dict[str, Any]] = []
    controls: list[dict[str, Any]] = []
    bl = raw.get("block_liveness", {})
    if isinstance(bl, dict) and bl:
        total = sum(int(v.get("total", 0)) for v in bl.values() if isinstance(v, dict))
        live = sum(int(v.get("live_count", 0)) for v in bl.values() if isinstance(v, dict))
        metrics.append(make_metric("pmu.raw_counters_total", total, "count", "invariant"))
        metrics.append(make_metric("pmu.base_sweep_live", live, "count", "invariant", tol_abs=10.0))
        spi_live_names = [item[0] for item in bl.get("SPI", {}).get("live", []) if isinstance(item, list) and item]
        spi_csn_live = sum(1 for n in spi_live_names if "_CSN" in str(n))
        metrics.append(make_metric("pmu.spi_csn_live", spi_csn_live, "count", "invariant"))
        controls.append(make_control("pmu_blocks_discovered", len(bl) >= 13 and total > 0))

    tiers = {t["tier"]: t for t in raw.get("memory_tier_calibration", []) if isinstance(t, dict) and "tier" in t}
    for tid, mname in (
        ("T4_16M_x4", "pmu.tier_16mib_bw"),
        ("T6_128M_x2", "pmu.tier_128mib_bw"),
        ("T7_128M_x2_NT", "pmu.tier_128mib_nt_bw"),
    ):
        if tid in tiers and _is_finite_number(tiers[tid].get("bare_gbs")):
            metrics.append(make_metric(mname, float(tiers[tid]["bare_gbs"]), "GB/s", "board_dependent"))
    if tiers:
        controls.append(make_control("tier_calibration_complete", len(tiers) >= 8))

    ev_devs = raw.get("host_pmus", {}).get("event_source_devices", {})
    if isinstance(ev_devs, dict):
        umc_count = sum(1 for k in ev_devs if str(k).startswith("amd_umc_"))
        metrics.append(make_metric("pmu.host_amd_umc_devices", umc_count, "count", "diagnostic"))
    return metrics, controls


def _extract_dpm_abba(raw: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    metrics: list[dict[str, Any]] = []
    controls: list[dict[str, Any]] = []
    order = raw.get("order", [])
    controls.append(make_control("abba_order_exact", order == ["A1", "B1", "B2", "A2"]))

    idle = raw.get("idle_samples", [])
    if idle:
        controls.append(make_control("idle_arms_settled", all(float(s.get("gfx_act_pct", 99.0)) <= 5.0 for s in idle)))
        auto_w = [float(s["socket_power_w"]) for s in idle if s.get("dpm") == "auto"]
        high_w = [float(s["socket_power_w"]) for s in idle if s.get("dpm") == "high"]
        if auto_w:
            metrics.append(make_metric("dpm.idle_auto_power_w", statistics.mean(auto_w), "W", "board_dependent"))
        if high_w:
            metrics.append(make_metric("dpm.idle_high_power_w", statistics.mean(high_w), "W", "board_dependent"))

    micro = raw.get("microbenchmarks", [])
    if micro:
        controls.append(
            make_control(
                "micro_steady_samples_sufficient",
                all(int(m.get("n_used_samples", 0)) >= 40 for m in micro),
            )
        )
        for wl, prefix, unit in (
            ("read_16m_mall", "dpm.mall16m", "GB/s"),
            ("read_128m_dram", "dpm.dram128m", "GB/s"),
            ("wmma_bf16", "dpm.wmma_bf16", "TFLOPS"),
        ):
            for mode in ("auto", "high"):
                vals = [float(m["median"]) for m in micro if m.get("workload") == wl and m.get("dpm") == mode]
                if vals:
                    metrics.append(make_metric(f"{prefix}_{mode}", statistics.mean(vals), unit, "board_dependent"))
    return metrics, controls


def _extract_nemochonk_forensics(raw: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    metrics: list[dict[str, Any]] = []
    controls: list[dict[str, Any]] = []
    ts = raw.get("decode_tg16", {}).get("trace_summary", {})
    if isinstance(ts, dict) and ts:
        k_ms = float(ts.get("total_kernel_ms", 0.0))
        lt10_ms = float(ts.get("dispatch_gap_lt10us_ms", 0.0))
        if k_ms > 0:
            metrics.append(make_metric("llm.tg16_dispatch_gap_lt10us_pct", 100.0 * lt10_ms / k_ms, "pct", "board_dependent"))
        if _is_finite_number(ts.get("max_scratch_bytes")):
            scratch_b = int(ts["max_scratch_bytes"])
            metrics.append(make_metric("llm.tg16_max_scratch_bytes", scratch_b, "B", "invariant"))
            controls.append(make_control("tg16_zero_register_spill", scratch_b == 0))
    return metrics, controls


def _extract_generic_self_describing(raw: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Adopt normalized `metrics` / `controls` from any future or third-party probe JSON."""
    metrics: list[dict[str, Any]] = []
    controls: list[dict[str, Any]] = []
    raw_metrics = raw.get("atlas_metrics", raw.get("metrics"))
    if isinstance(raw_metrics, list):
        for item in raw_metrics:
            if not isinstance(item, dict):
                continue
            name = item.get("name")
            val = item.get("value")
            unit = item.get("unit", "unitless")
            kind = item.get("kind", "board_dependent")
            if isinstance(name, str) and name and _is_finite_number(val) and kind in VALID_KINDS:
                tol = item.get("tol_abs")
                metrics.append(make_metric(name, val, str(unit), kind, tol_abs=float(tol) if _is_finite_number(tol) else None))

    raw_controls = raw.get("atlas_controls", raw.get("controls"))
    if isinstance(raw_controls, list):
        for item in raw_controls:
            if not isinstance(item, dict):
                continue
            name = item.get("name")
            passed = item.get("passed")
            if isinstance(name, str) and name and isinstance(passed, bool):
                detail = item.get("detail")
                controls.append(make_control(name, passed, str(detail) if detail else None))
    return metrics, controls


PROBE_REGISTRY: dict[str, ProbeSpec] = {
    "df_mall_counters": ProbeSpec(
        probe_id="df_mall_counters",
        script="probes/probe_df_mall_counters.py",
        output_filename="df_mall_direct_counters.json",
        probe_version="1.0",
        description="Direct 32 MiB MALL hit/miss sweep and 8-PMC R/W + GCM/CCM check (amd_df).",
        extractor=_extract_df_mall_counters,
    ),
    "mall_and_tlb": ProbeSpec(
        probe_id="mall_and_tlb",
        script="probes/probe_mall_and_tlb.py",
        output_filename="mall_bypass_and_gpu_tlb.json",
        probe_version="1.0",
        description="Selective MALL bypass (dlc/slc/glc/NT/CPU), compiled ISA, GPU TLB, and 4 GTT allocators.",
        extractor=_extract_mall_and_tlb,
    ),
    "coherence_escape_and_slc_refetch": ProbeSpec(
        probe_id="coherence_escape_and_slc_refetch",
        script="probes/probe_coherence_escape_and_slc_refetch.py",
        output_filename="coherence_escape_and_slc_refetch.json",
        probe_version="1.0",
        description="ROCm coherence escape hatches and L0 vs. GL2 slc dlc vs. ISA dlc-only.",
        extractor=_extract_coherence_escape,
    ),
    "gtt_coherence_gap": ProbeSpec(
        probe_id="gtt_coherence_gap",
        script="probes/probe_gtt_coherence_gap.py",
        output_filename="gtt_coherence_gap.json",
        probe_version="1.0",
        description="GTT coherence vs. UTCL2 2 GiB span sweep across 5 allocators.",
        extractor=_extract_gtt_coherence_gap,
    ),
    "lds_and_wmma": ProbeSpec(
        probe_id="lds_and_wmma",
        script="probes/probe_lds_and_wmma.py",
        output_filename="lds_and_wmma_roofline.json",
        probe_version="1.0",
        description="LDS bank conflicts (b32/b64/b128), WMMA/SUDOT4/VOPD peaks, VGPR cliff, and 15 s soak.",
        extractor=_extract_lds_and_wmma,
    ),
    "tiled_gemm_crossover": ProbeSpec(
        probe_id="tiled_gemm_crossover",
        script="probes/probe_tiled_gemm_crossover.py",
        output_filename="tiled_gemm_crossover.json",
        probe_version="1.0",
        description="LDS-tiled WMMA-IU8 vs. SUDOT4 vs. rocBLAS and hipBLASLt (M = 1..256).",
        extractor=_extract_tiled_gemm,
    ),
    "uma_and_gaps": ProbeSpec(
        probe_id="uma_and_gaps",
        script="probes/probe_uma_and_gaps.py",
        output_filename="uma_coherence_and_special_pmus.json",
        probe_version="1.0",
        description="Coherent UMA atomic ping-pong, Zen 5 AVX-512 vs. GPU crossover, and special PMUs.",
        extractor=_extract_uma_and_gaps,
    ),
    "pmu_rocm102": ProbeSpec(
        probe_id="pmu_rocm102",
        script="probes/probe_pmu_rocm102.py",
        output_filename="pmu_rocm102_audit.json",
        probe_version="1.0",
        description="ROCm 10.2 GPU PMU blocks (255-counter sweep, 8 memory tiers, host PMUs).",
        extractor=_extract_pmu_rocm102,
    ),
    "dpm_abba": ProbeSpec(
        probe_id="dpm_abba",
        script="probes/probe_dpm_abba.py",
        output_filename="dpm_abba_sweep.json",
        probe_version="1.0",
        description="Settled interleaved AB/BA DPM=auto vs. high sweep.",
        extractor=_extract_dpm_abba,
    ),
    "nemochonk_95b_forensics": ProbeSpec(
        probe_id="nemochonk_95b_forensics",
        script=None,
        output_filename="nemochonk_95b_forensics.json",
        probe_version="1.0",
        description="Optional llama.cpp 95B MoE ROCm kernel trace, PMC, and ATT stall forensics.",
        extractor=_extract_nemochonk_forensics,
    ),
}

PROFILES: dict[str, tuple[str, ...]] = {
    "quick": (
        "df_mall_counters",
        "mall_and_tlb",
        "coherence_escape_and_slc_refetch",
    ),
    "core": (
        "df_mall_counters",
        "mall_and_tlb",
        "coherence_escape_and_slc_refetch",
        "gtt_coherence_gap",
        "lds_and_wmma",
    ),
    "full": (
        "df_mall_counters",
        "mall_and_tlb",
        "coherence_escape_and_slc_refetch",
        "gtt_coherence_gap",
        "lds_and_wmma",
        "tiled_gemm_crossover",
        "uma_and_gaps",
        "pmu_rocm102",
        "dpm_abba",
    ),
}


def extract_probe_summary(probe_id: str, raw: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Extract normalized metrics and controls; supports both registered and self-describing probes."""
    if probe_id in PROBE_REGISTRY:
        metrics, controls = PROBE_REGISTRY[probe_id].extractor(raw)
        # Also pick up any explicit self-describing metrics/controls added in newer probe revisions.
        extra_m, extra_c = _extract_generic_self_describing(raw)
        seen_m = {m["name"] for m in metrics}
        seen_c = {c["name"] for c in controls}
        metrics.extend(m for m in extra_m if m["name"] not in seen_m)
        controls.extend(c for c in extra_c if c["name"] not in seen_c)
        return metrics, controls
    return _extract_generic_self_describing(raw)


# ---------------------------------------------------------------------------
# Zero-sudo provenance collector (strict superset of strix_provenance_v1)
# ---------------------------------------------------------------------------

def _read_text(path: Path) -> str | None:
    try:
        txt = path.read_text(encoding="utf-8", errors="replace").strip()
        return txt if txt else None
    except OSError:
        return None


def _read_int(path: Path) -> int | None:
    txt = _read_text(path)
    if txt is None:
        return None
    try:
        return int(txt.split()[0])
    except (ValueError, IndexError):
        return None


def _run_cmd(cmd: list[str], timeout: float = 3.0) -> str | None:
    if shutil.which(cmd[0]) is None:
        return None
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=timeout,
            check=False,
        )
        out = (proc.stdout or "").strip()
        return out if proc.returncode == 0 and out else None
    except (OSError, subprocess.SubprocessError):
        return None


def _find_amd_drm_dev(drm_root: Path) -> Path | None:
    if not drm_root.exists():
        return None
    for card in sorted(drm_root.glob("card[0-9]*")):
        if "-" in card.name:
            continue
        dev = card / "device"
        vendor = _read_text(dev / "vendor")
        if vendor is not None and vendor.lower() == "0x1002":
            return dev
    return None


def read_vmswap_kb(pid: int | None = None, proc_root: Path = Path("/proc")) -> int | None:
    if pid is not None:
        status_txt = _read_text(proc_root / str(pid) / "status")
        if status_txt is None:
            return None
        for line in status_txt.splitlines():
            if line.startswith("VmSwap:"):
                parts = line.split()
                if len(parts) >= 2:
                    try:
                        return int(parts[1])
                    except ValueError:
                        return None
        return 0
    meminfo = _read_text(proc_root / "meminfo")
    if meminfo is None:
        return None
    swap_total = None
    swap_free = None
    for line in meminfo.splitlines():
        if line.startswith("SwapTotal:"):
            swap_total = int(line.split()[1])
        elif line.startswith("SwapFree:"):
            swap_free = int(line.split()[1])
    if swap_total is None or swap_free is None:
        return None
    return max(0, swap_total - swap_free)


def _read_dram_total_gib(proc_root: Path) -> float | None:
    meminfo = _read_text(proc_root / "meminfo")
    if not meminfo:
        return None
    for line in meminfo.splitlines():
        if line.startswith("MemTotal:"):
            parts = line.split()
            if len(parts) >= 2:
                try:
                    return round(int(parts[1]) / (1024.0 * 1024.0), 2)
                except ValueError:
                    return None
    return None


def _read_os_pretty_name(etc_root: Path = Path("/etc")) -> str | None:
    txt = _read_text(etc_root / "os-release")
    if not txt:
        return None
    for line in txt.splitlines():
        if line.startswith("PRETTY_NAME="):
            return line.split("=", 1)[1].strip().strip('"')
    return None


def _detect_rocm_version(rocm_root: Path) -> str | None:
    for rel in (".info/version", ".info/version-dev", ".info/version-rocm"):
        val = _read_text(rocm_root / rel)
        if val:
            return val.splitlines()[0].strip()
    return None


def _detect_mesa_version() -> str | None:
    for cmd in (["vulkaninfo", "--summary"], ["glxinfo", "-B"]):
        out = _run_cmd(cmd)
        if out:
            m = re.search(r"Mesa\s+[0-9]+\.[0-9]+\.[0-9]+[^\s,)]*", out)
            if m:
                return m.group(0)
    return None


def _detect_linux_firmware_pkg() -> str | None:
    for cmd in (
        ["pacman", "-Q", "linux-firmware"],
        ["dpkg-query", "-W", "-f=${Package} ${Version}", "linux-firmware"],
        ["rpm", "-q", "linux-firmware"],
    ):
        out = _run_cmd(cmd)
        if out:
            return out.splitlines()[0].strip()
    return None


def _detect_agesa(dmi_root: Path) -> str | None:
    for fname in ("bios_version", "bios_release", "product_version"):
        txt = _read_text(dmi_root / fname)
        if txt and "agesa" in txt.lower():
            return txt
    dmesg = _run_cmd(["dmesg"])
    if dmesg:
        m = re.search(r"AGESA[^\n\r]{0,80}", dmesg, re.IGNORECASE)
        if m:
            return m.group(0).strip()
    return None


def _detect_dram_mts() -> int | None:
    out = _run_cmd(["dmidecode", "-t", "memory"])
    if not out:
        return None
    for pat in (r"Configured Memory Speed:\s*(\d+)\s*MT/s", r"Speed:\s*(\d+)\s*MT/s"):
        m = re.search(pat, out)
        if m:
            return int(m.group(1))
    return None


def _read_amd_power_cap_w(amd_dev: Path | None) -> float | None:
    if amd_dev is None:
        return None
    hwmon_dir = amd_dev / "hwmon"
    if not hwmon_dir.exists():
        return None
    for hm in sorted(hwmon_dir.glob("hwmon*")):
        cap_uw = _read_int(hm / "power1_cap")
        if cap_uw is not None and cap_uw > 0:
            return round(cap_uw / 1_000_000.0, 2)
    return None


def _probe_pmu_availability(sys_root: Path, amd_dev: Path | None) -> dict[str, Any]:
    ev_root = sys_root / "bus" / "event_source" / "devices"
    ev_names = sorted(p.name for p in ev_root.iterdir()) if ev_root.exists() else []
    umc_count = sum(1 for n in ev_names if n.startswith("amd_umc_"))
    gm_bytes = None
    if amd_dev is not None and (amd_dev / "gpu_metrics").exists():
        try:
            gm_bytes = len((amd_dev / "gpu_metrics").read_bytes())
        except OSError:
            gm_bytes = None
    return {
        "amd_df": "amd_df" in ev_names,
        "amd_l3": "amd_l3" in ev_names,
        "amd_iommu": any(n.startswith("amd_iommu") for n in ev_names),
        "amd_umc_count": umc_count,
        "rapl_power": "power" in ev_names,
        "gpu_metrics_bytes": gm_bytes,
    }


def collect_provenance(
    *,
    pid: int | None = None,
    sys_root: Path = Path("/sys"),
    proc_root: Path = Path("/proc"),
    rocm_root: Path = Path("/opt/rocm"),
    dev_root: Path = Path("/dev"),
    firmware_root: Path = Path("/lib/firmware"),
    run_external: bool = True,
) -> dict[str, Any]:
    """Collect zero-sudo sanitized hardware/software provenance."""
    dmi_root = sys_root / "class" / "dmi" / "id"
    ttm_root = sys_root / "module" / "ttm" / "parameters"
    amd_dev = _find_amd_drm_dev(sys_root / "class" / "drm")
    vram_bytes = _read_int(amd_dev / "mem_info_vram_total") if amd_dev else None
    gtt_bytes = _read_int(amd_dev / "mem_info_gtt_total") if amd_dev else None
    cmdline = _read_text(proc_root / "cmdline")

    accel_dir = dev_root / "accel"
    xdna_nodes = sorted(str(p) for p in accel_dir.glob("accel*")) if accel_dir.exists() else []
    amdnpu_dir = firmware_root / "amdnpu"
    amdnpu_present = amdnpu_dir.is_dir() and any(amdnpu_dir.iterdir())

    prov: dict[str, Any] = {
        "schema_version": "strix_provenance_v1",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "board_vendor": _read_text(dmi_root / "board_vendor"),
        "board_product": _read_text(dmi_root / "board_name"),
        "bios_version": _read_text(dmi_root / "bios_version"),
        "bios_date": _read_text(dmi_root / "bios_date"),
        "agesa_string": _detect_agesa(dmi_root) if run_external else None,
        "os_pretty_name": _read_os_pretty_name(),
        "kernel_release": platform.release(),
        "kernel_cmdline": sanitize_text(cmdline) if cmdline else None,
        "linux_firmware_pkg": _detect_linux_firmware_pkg() if run_external else None,
        "rocm_version": _detect_rocm_version(rocm_root),
        "mesa_version": _detect_mesa_version() if run_external else None,
        "gpu_pci_device": _read_text(amd_dev / "device") if amd_dev else None,
        "ttm_pages_limit": _read_int(ttm_root / "pages_limit"),
        "ttm_page_pool_size": _read_int(ttm_root / "page_pool_size"),
        "bios_uma_vram_mib": round(vram_bytes / (1024.0 * 1024.0), 2) if vram_bytes is not None else None,
        "gtt_total_mib": round(gtt_bytes / (1024.0 * 1024.0), 2) if gtt_bytes is not None else None,
        "dram_total_gib": _read_dram_total_gib(proc_root),
        "dram_trained_mts": _detect_dram_mts() if run_external else None,
        "vm_swappiness": _read_int(proc_root / "sys" / "vm" / "swappiness"),
        "vm_watermark_boost_factor": _read_int(proc_root / "sys" / "vm" / "watermark_boost_factor"),
        "platform_profile": _read_text(sys_root / "firmware" / "acpi" / "platform_profile"),
        "dpm_force_level": _read_text(amd_dev / "power_dpm_force_performance_level") if amd_dev else None,
        "ppt_limit_w": _read_amd_power_cap_w(amd_dev),
        "pmu_availability": _probe_pmu_availability(sys_root, amd_dev),
        "xdna_accel_nodes": xdna_nodes,
        "amdnpu_firmware_present": amdnpu_present,
        "vmswap_kb_pre": read_vmswap_kb(pid=pid, proc_root=proc_root),
        "vmswap_kb_post": None,
    }
    return sanitize_value(prov)


def finalize_provenance(prov: dict[str, Any], *, pid: int | None = None, proc_root: Path = Path("/proc")) -> dict[str, Any]:
    out = dict(prov)
    out["vmswap_kb_post"] = read_vmswap_kb(pid=pid, proc_root=proc_root)
    return out


# ---------------------------------------------------------------------------
# Bundle construction & strict validation
# ---------------------------------------------------------------------------

def build_probe_entry(
    *,
    probe_id: str,
    raw: dict[str, Any] | None,
    status: str = "ok",
    probe_version: str | None = None,
    script: str | None = None,
    elapsed_s: float | None = None,
    raw_ref: str | None = None,
    embed_raw: bool = True,
    error_message: str | None = None,
    extensions: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if status not in VALID_STATUSES:
        raise ValueError(f"Invalid probe status: {status!r}")
    spec = PROBE_REGISTRY.get(probe_id)
    version = probe_version or (spec.probe_version if spec else "1.0")
    script_path = script if script is not None else (spec.script if spec else None)

    metrics: list[dict[str, Any]] = []
    controls: list[dict[str, Any]] = []
    clean_raw: dict[str, Any] | None = None
    raw_sha: str | None = None
    if raw is not None:
        clean_raw = sanitize_value(raw)
        raw_sha = canonical_raw_sha256(clean_raw)
        if status == "ok":
            metrics, controls = extract_probe_summary(probe_id, clean_raw)

    entry: dict[str, Any] = {
        "probe_version": version,
        "status": status,
        "metrics": metrics,
        "controls": controls,
    }
    if script_path:
        entry["script"] = script_path
    if elapsed_s is not None:
        entry["elapsed_s"] = round(float(elapsed_s), 3)
    if raw_sha is not None:
        entry["raw_sha256"] = raw_sha
    if raw_ref:
        entry["raw_ref"] = raw_ref
    if embed_raw and clean_raw is not None:
        entry["raw"] = clean_raw
    if error_message:
        entry["error"] = sanitize_text(error_message)
    if extensions:
        entry["extensions"] = sanitize_value(extensions)
    return entry


def build_bundle(
    *,
    bundle_id: str,
    provenance: dict[str, Any],
    probes: dict[str, dict[str, Any]],
    atlas_git_sha: str | None = None,
    atlas_git_dirty: bool | None = None,
    notes: str | None = None,
    extensions: dict[str, Any] | None = None,
) -> dict[str, Any]:
    clean_prov = sanitize_value(provenance)
    clean_probes = sanitize_value(probes)
    bundle: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "bundle_id": bundle_id,
        "atlas_git_sha": atlas_git_sha,
        "atlas_git_dirty": atlas_git_dirty,
        "provenance": clean_prov,
        "hygiene": {
            "sanitized": True,
            "privacy_leaks": 0,
        },
        "probes": clean_probes,
    }
    if notes:
        bundle["notes"] = sanitize_text(notes)
    if extensions:
        bundle["extensions"] = sanitize_value(extensions)
    return bundle


def validate_bundle(
    bundle: Any,
    *,
    repo_root: Path | None = None,
    check_hashes: bool = True,
    strict_controls: bool = False,
) -> list[str]:
    """Validate an atlas_bundle_v1 object. Returns list of errors (empty means PASS)."""
    errors: list[str] = []
    if not isinstance(bundle, dict):
        return ["bundle root must be a JSON object"]

    if bundle.get("schema_version") != SCHEMA_VERSION:
        errors.append(f"schema_version must be {SCHEMA_VERSION!r}, got {bundle.get('schema_version')!r}")

    bid = bundle.get("bundle_id")
    if not isinstance(bid, str) or not BUNDLE_ID_RE.match(bid):
        errors.append(f"bundle_id must match {BUNDLE_ID_RE.pattern}, got {bid!r}")

    prov = bundle.get("provenance")
    if not isinstance(prov, dict):
        errors.append("provenance must be a JSON object")
    else:
        for req_key in ("timestamp_utc", "kernel_release"):
            if not isinstance(prov.get(req_key), str) or not prov.get(req_key).strip():
                errors.append(f"provenance.{req_key} must be a non-empty string")
        for num_key in ("ppt_limit_w", "dram_total_gib", "bios_uma_vram_mib", "gtt_total_mib"):
            val = prov.get(num_key)
            if val is not None and not _is_finite_number(val):
                errors.append(f"provenance.{num_key} must be finite number or null, got {val!r}")
        for swap_key in ("vmswap_kb_pre", "vmswap_kb_post"):
            val = prov.get(swap_key)
            if val is not None and (isinstance(val, bool) or not isinstance(val, int) or val < 0):
                errors.append(f"provenance.{swap_key} must be non-negative int or null, got {val!r}")

    probes = bundle.get("probes")
    if not isinstance(probes, dict) or not probes:
        errors.append("probes must be a non-empty JSON object")
    else:
        for pid, entry in probes.items():
            prefix = f"probes.{pid}"
            if not isinstance(pid, str) or not BUNDLE_ID_RE.match(pid):
                errors.append(f"{prefix}: invalid probe_id")
            if not isinstance(entry, dict):
                errors.append(f"{prefix}: entry must be an object")
                continue
            status = entry.get("status")
            if status not in VALID_STATUSES:
                errors.append(f"{prefix}.status must be one of {VALID_STATUSES}, got {status!r}")
            if not isinstance(entry.get("probe_version"), str) or not entry["probe_version"].strip():
                errors.append(f"{prefix}.probe_version must be a non-empty string")

            metrics = entry.get("metrics")
            if not isinstance(metrics, list):
                errors.append(f"{prefix}.metrics must be a list")
            else:
                seen_names: set[str] = set()
                for idx, m in enumerate(metrics):
                    mp = f"{prefix}.metrics[{idx}]"
                    if not isinstance(m, dict):
                        errors.append(f"{mp}: must be an object")
                        continue
                    mname = m.get("name")
                    if not isinstance(mname, str) or not mname.strip():
                        errors.append(f"{mp}.name must be a non-empty string")
                    elif mname in seen_names:
                        errors.append(f"{mp}: duplicate metric name {mname!r}")
                    else:
                        seen_names.add(mname)
                    if not _is_finite_number(m.get("value")):
                        errors.append(f"{mp}.value must be a finite number, got {m.get('value')!r}")
                    if not isinstance(m.get("unit"), str) or not m["unit"].strip():
                        errors.append(f"{mp}.unit must be a non-empty string")
                    if m.get("kind") not in VALID_KINDS:
                        errors.append(f"{mp}.kind must be one of {VALID_KINDS}, got {m.get('kind')!r}")
                    if "tol_abs" in m and (not _is_finite_number(m["tol_abs"]) or float(m["tol_abs"]) < 0.0):
                        errors.append(f"{mp}.tol_abs must be a non-negative finite number")

            controls = entry.get("controls")
            if not isinstance(controls, list):
                errors.append(f"{prefix}.controls must be a list")
            else:
                for idx, c in enumerate(controls):
                    cp = f"{prefix}.controls[{idx}]"
                    if not isinstance(c, dict):
                        errors.append(f"{cp}: must be an object")
                        continue
                    if not isinstance(c.get("name"), str) or not c["name"].strip():
                        errors.append(f"{cp}.name must be a non-empty string")
                    if not isinstance(c.get("passed"), bool):
                        errors.append(f"{cp}.passed must be boolean, got {c.get('passed')!r}")
                    elif strict_controls and not c["passed"]:
                        errors.append(f"{cp}: control {c.get('name')!r} failed")

            has_raw = "raw" in entry and entry["raw"] is not None
            has_ref = isinstance(entry.get("raw_ref"), str) and bool(entry["raw_ref"].strip())
            if status == "ok" and not (has_raw or has_ref):
                errors.append(f"{prefix}: ok probe must include 'raw' or 'raw_ref'")
            if has_raw and not isinstance(entry["raw"], dict):
                errors.append(f"{prefix}.raw must be a JSON object")

            if check_hashes and "raw_sha256" in entry:
                expected_sha = entry["raw_sha256"]
                if not isinstance(expected_sha, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_sha):
                    errors.append(f"{prefix}.raw_sha256 must be a 64-char lowercase hex digest")
                elif has_raw and isinstance(entry["raw"], dict):
                    actual = canonical_raw_sha256(entry["raw"])
                    if actual != expected_sha:
                        errors.append(f"{prefix}.raw_sha256 mismatch ({actual[:12]} != {expected_sha[:12]})")
                elif has_ref and repo_root is not None:
                    ref_path = (repo_root / entry["raw_ref"]).resolve()
                    try:
                        ref_path.relative_to(repo_root.resolve())
                    except ValueError:
                        errors.append(f"{prefix}.raw_ref escapes repository root: {entry['raw_ref']!r}")
                    else:
                        if not ref_path.is_file():
                            errors.append(f"{prefix}.raw_ref file missing: {entry['raw_ref']!r}")
                        else:
                            ref_raw = json.loads(ref_path.read_text(encoding="utf-8"))
                            actual = canonical_raw_sha256(ref_raw)
                            if actual != expected_sha:
                                errors.append(f"{prefix}.raw_sha256 disagrees with {entry['raw_ref']} ({actual[:12]} != {expected_sha[:12]})")

    errors.extend(find_privacy_leaks(bundle))
    return errors


# ---------------------------------------------------------------------------
# Flattening, comparison, and tidy CSV / JSONL / Markdown export
# ---------------------------------------------------------------------------

def flatten_bundle_rows(bundle: dict[str, Any], *, kind_filter: str = "all") -> list[dict[str, Any]]:
    prov = bundle.get("provenance", {})
    rows: list[dict[str, Any]] = []
    for pid, entry in bundle.get("probes", {}).items():
        if not isinstance(entry, dict):
            continue
        for m in entry.get("metrics", []):
            if kind_filter != "all" and m.get("kind") != kind_filter:
                continue
            rows.append({
                "bundle_id": bundle.get("bundle_id"),
                "board_product": prov.get("board_product") or "",
                "bios_version": prov.get("bios_version") or "",
                "rocm_version": prov.get("rocm_version") or "",
                "kernel_release": prov.get("kernel_release") or "",
                "ppt_limit_w": prov.get("ppt_limit_w"),
                "probe_id": pid,
                "metric": m["name"],
                "kind": m["kind"],
                "unit": m["unit"],
                "value": m["value"],
            })
    return rows


def render_tidy_csv(bundles: list[dict[str, Any]], *, kind_filter: str = "all") -> str:
    fields = [
        "bundle_id",
        "board_product",
        "bios_version",
        "rocm_version",
        "kernel_release",
        "ppt_limit_w",
        "probe_id",
        "metric",
        "kind",
        "unit",
        "value",
    ]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for b in bundles:
        for row in flatten_bundle_rows(b, kind_filter=kind_filter):
            writer.writerow(row)
    return buf.getvalue()


def render_tidy_jsonl(bundles: list[dict[str, Any]], *, kind_filter: str = "all") -> str:
    lines = [
        json.dumps(row, sort_keys=True)
        for b in bundles
        for row in flatten_bundle_rows(b, kind_filter=kind_filter)
    ]
    return "\n".join(lines) + ("\n" if lines else "")


def _fmt_num(val: float | int | None) -> str:
    if val is None:
        return "n/a"
    if isinstance(val, int) and not isinstance(val, bool):
        return str(val)
    return f"{float(val):.2f}"


def _invariant_status(base_val: float, cand_val: float, unit: str, tol_abs: float | None) -> str:
    tol = tol_abs if tol_abs is not None else UNIT_INVARIANT_TOL_ABS.get(unit, 0.0)
    return "MATCH" if abs(cand_val - base_val) <= tol else "DIFF"


def render_comparison_markdown(bundles: list[dict[str, Any]], *, kind_filter: str = "all") -> str:
    if not bundles:
        raise ValueError("At least one bundle is required")

    ref = bundles[0]
    others = bundles[1:]

    # Build lookup: (probe_id, metric_name) -> {meta, values_by_bundle_id}
    index: dict[tuple[str, str], dict[str, Any]] = {}
    ordered_keys: list[tuple[str, str]] = []
    for b in bundles:
        bid = b["bundle_id"]
        for pid, entry in b.get("probes", {}).items():
            for m in entry.get("metrics", []):
                if kind_filter != "all" and m["kind"] != kind_filter:
                    continue
                key = (pid, m["name"])
                if key not in index:
                    ordered_keys.append(key)
                    index[key] = {
                        "probe_id": pid,
                        "metric": m["name"],
                        "kind": m["kind"],
                        "unit": m["unit"],
                        "tol_abs": m.get("tol_abs"),
                        "values": {},
                    }
                index[key]["values"][bid] = m["value"]

    lines: list[str] = ["# Strix Halo Bundle Comparison", ""]
    lines.append("## Boards")
    lines.append("")
    lines.append("| Bundle ID | Board | BIOS | ROCm | Kernel | PPT (W) | Probes OK | Controls passed |")
    lines.append("| --- | --- | --- | --- | --- | ---: | ---: | ---: |")
    for b in bundles:
        p = b.get("provenance", {})
        probes = b.get("probes", {})
        ok_p = sum(1 for v in probes.values() if v.get("status") == "ok")
        c_all = [c for v in probes.values() for c in v.get("controls", [])]
        c_ok = sum(1 for c in c_all if c.get("passed"))
        ppt_s = "n/a" if p.get("ppt_limit_w") is None else f"{float(p['ppt_limit_w']):.1f}"
        lines.append(
            f"| `{b['bundle_id']}` | {p.get('board_product') or 'n/a'} | {p.get('bios_version') or 'n/a'} | "
            f"{p.get('rocm_version') or 'n/a'} | {p.get('kernel_release') or 'n/a'} | {ppt_s} | "
            f"{ok_p}/{len(probes)} | {c_ok}/{len(c_all)} |"
        )
    lines.append("")

    sections = (
        ("invariant", "Hardware Invariants"),
        ("board_dependent", "Board-Dependent Measurements"),
        ("diagnostic", "Diagnostics"),
    )
    for sec_kind, title in sections:
        sec_keys = [k for k in ordered_keys if index[k]["kind"] == sec_kind]
        if not sec_keys:
            continue
        lines.append(f"## {title}")
        lines.append("")
        if not others:
            lines.append(f"| Probe | Metric | Unit | `{ref['bundle_id']}` |")
            lines.append("| --- | --- | --- | ---: |")
            for k in sec_keys:
                rec = index[k]
                lines.append(
                    f"| `{rec['probe_id']}` | `{rec['metric']}` | {rec['unit']} | {_fmt_num(rec['values'].get(ref['bundle_id']))} |"
                )
        else:
            hdr = ["Probe", "Metric", "Unit", f"`{ref['bundle_id']}`"]
            sep = ["---", "---", "---", "---:"]
            for o in others:
                hdr.append(f"`{o['bundle_id']}`")
                sep.append("---:")
                hdr.append("Status" if sec_kind == "invariant" else "Delta")
                sep.append("---" if sec_kind == "invariant" else "---:")
            lines.append("| " + " | ".join(hdr) + " |")
            lines.append("| " + " | ".join(sep) + " |")
            for k in sec_keys:
                rec = index[k]
                base_v = rec["values"].get(ref["bundle_id"])
                row = [f"`{rec['probe_id']}`", f"`{rec['metric']}`", rec["unit"], _fmt_num(base_v)]
                for o in others:
                    cand_v = rec["values"].get(o["bundle_id"])
                    row.append(_fmt_num(cand_v))
                    if base_v is None or cand_v is None:
                        row.append("n/a")
                    elif sec_kind == "invariant":
                        st = _invariant_status(float(base_v), float(cand_v), rec["unit"], rec["tol_abs"])
                        delta = float(cand_v) - float(base_v)
                        row.append(f"{st} ({delta:+.2f})")
                    else:
                        delta = float(cand_v) - float(base_v)
                        if float(base_v) != 0.0:
                            pct = 100.0 * delta / abs(float(base_v))
                            row.append(f"{delta:+.2f} ({pct:+.1f}%)")
                        else:
                            row.append(f"{delta:+.2f}")
                lines.append("| " + " | ".join(row) + " |")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"
