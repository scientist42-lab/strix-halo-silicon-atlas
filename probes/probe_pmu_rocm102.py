#!/usr/bin/env python3
"""Live-Silicon PMU Audit on AMD Strix Halo (gfx1151, ROCm 10.2, Linux 7.3.9).

Covers:
  A) Live GPU idle check + Linux 7.3.9 host/uncore PMU & binary gpu_metrics_v3_0 decoder
  B) Complete 255-counter liveness sweep across ALL 13 GPU hardware blocks (12 packed passes)
     + derived counter inventory + rocprofv3-avail --pc-sampling check
  C) Fixed 8-tier memory hierarchy calibration sweep (256 KiB -> 1M -> 2M -> 8M -> 16M -> 64M -> 128M -> 128M_NT)
     with wall-clock GB/s + exact latency/stall/TLB signatures separating L1 / GL2 / 32 MiB MALL / LPDDR5X
  D) ATT/SQTT (--att) deep inspection (exact CSV columns, ISA stall cycles, DB tables)
"""
from __future__ import annotations

import csv
import ctypes
import ctypes.util
import fcntl
import glob
import json
import math
import mmap
import os
import re
import shutil
import sqlite3
import struct
import subprocess
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

OUT_JSON = Path(os.environ.get("ATLAS_OUT_DIR", "results")) / "pmu_rocm102_audit.json"
HIPCC = shutil.which("hipcc") or "/opt/rocm/bin/hipcc"

ENV = os.environ.copy()
ENV.update({
    "HSA_ENABLE_COREDUMP": "0",
    "ROCR_VISIBLE_DEVICES": "0",
    "HIP_VISIBLE_DEVICES": "0",
})

# Exact Probe 1A hardware PMC slot limits per block on gfx1151 (ROCm 10.2)
SLOT_LIMITS = {
    "CPC": 2,
    "CPF": 1,
    "GCEA": 2,
    "GL1A": 2,
    "GL1C": 4,
    "GL2C": 4,
    "GRBM": 2,
    "SPI": 6,
    "SQ": 8,
    "SQG": 8,
    "TA": 2,
    "TCP": 4,
    "TD": 2,
}

# ==============================================================================
# PART 3A: Linux 7.3.9 Host / Uncore PMUs + gpu_metrics_v3_0
# ==============================================================================
SYS_PERF_EVENT_OPEN = 298
PERF_FLAG_FD_CLOEXEC = 1 << 3
PERF_SAMPLE_IP = 1 << 0
PERF_SAMPLE_RAW = 1 << 10
PERF_RECORD_SAMPLE = 9
PERF_EVENT_IOC_ENABLE = 0x2400
PERF_EVENT_IOC_DISABLE = 0x2401


class PerfEventAttr(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_uint32),
        ("size", ctypes.c_uint32),
        ("config", ctypes.c_uint64),
        ("sample_period", ctypes.c_uint64),
        ("sample_type", ctypes.c_uint64),
        ("read_format", ctypes.c_uint64),
        ("flags", ctypes.c_uint64),
        ("wakeup_events", ctypes.c_uint32),
        ("bp_type", ctypes.c_uint32),
        ("config1", ctypes.c_uint64),
        ("config2", ctypes.c_uint64),
        ("branch_sample_type", ctypes.c_uint64),
        ("sample_regs_user", ctypes.c_uint64),
        ("sample_stack_user", ctypes.c_uint32),
        ("clockid", ctypes.c_int32),
        ("sample_regs_intr", ctypes.c_uint64),
        ("aux_watermark", ctypes.c_uint32),
        ("sample_max_stack", ctypes.c_uint16),
        ("__reserved_2", ctypes.c_uint16),
        ("aux_sample_size", ctypes.c_uint32),
        ("__reserved_3", ctypes.c_uint32),
        ("sig_data", ctypes.c_uint64),
    ]


LIBC = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6", use_errno=True)


def perf_event_open(attr: PerfEventAttr, pid: int, cpu: int, group_fd: int, flags: int) -> tuple[int, int]:
    ctypes.set_errno(0)
    fd = LIBC.syscall(
        ctypes.c_long(SYS_PERF_EVENT_OPEN),
        ctypes.byref(attr),
        ctypes.c_int(pid),
        ctypes.c_int(cpu),
        ctypes.c_int(group_fd),
        ctypes.c_ulong(flags),
    )
    return int(fd), int(ctypes.get_errno())


def find_amdgpu_card() -> Path | None:
    for p in sorted(Path("/sys/class/drm").glob("card[0-9]/device")):
        if (p / "gpu_metrics").exists():
            return p
    return None


_GPU_METRICS_V3_0 = struct.Struct("<HBB49H2xQIH2x4I45H2x8I4x")
assert _GPU_METRICS_V3_0.size == 264


def decode_gpu_metrics_v3_0(raw: bytes) -> dict[str, Any]:
    """Decode Linux amdgpu struct gpu_metrics_v3_0 (format_revision=3, content_revision=0, 264 bytes).
    Exact LP64 C ABI layout from drivers/gpu/drm/amd/include/kgd_pp_interface.h.
    """
    hdr_sz, fmt_rev, cnt_rev = struct.unpack_from("<HBB", raw, 0)
    info: dict[str, Any] = {
        "raw_len": len(raw),
        "structure_size": hdr_sz,
        "format_revision": fmt_rev,
        "content_revision": cnt_rev,
    }
    if fmt_rev == 3 and cnt_rev == 0 and len(raw) >= 264:
        u = _GPU_METRICS_V3_0.unpack_from(raw, 0)
        # Header: u[0..2]; 49x u16: u[3..51]; Q: u[52]; I: u[53]; H: u[54]; 4I: u[55..58]; 45H: u[59..103]; 8I: u[104..111]
        def u16(v: int) -> int | None:
            return None if v == 0xFFFF else int(v)

        def u32(v: int) -> int | None:
            return None if v == 0xFFFFFFFF else int(v)

        def centi_c(v: int) -> float | None:
            return None if v == 0xFFFF else round(v / 100.0, 2)

        def mw_w(v: int, sentinel: int) -> float | None:
            return None if v == sentinel else round(v / 1000.0, 3)

        info["decoded_v3_0"] = {
            "temperature_gfx_c": centi_c(u[3]),
            "temperature_soc_c": centi_c(u[4]),
            "temperature_skin_c": centi_c(u[21]),
            "average_gfx_activity": u16(u[22]),
            "average_dram_reads": u16(u[48]),
            "average_dram_writes": u16(u[49]),
            "average_ipu_reads": u16(u[50]),
            "average_ipu_writes": u16(u[51]),
            "system_clock_counter": None if u[52] == 0xFFFFFFFFFFFFFFFF else int(u[52]),
            "average_socket_power_w": mw_w(u[53], 0xFFFFFFFF),
            "average_ipu_power_w": mw_w(u[54], 0xFFFF),
            "average_apu_power_w": mw_w(u[55], 0xFFFFFFFF),
            "average_gfx_power_w": mw_w(u[56], 0xFFFFFFFF),
            "average_all_core_power_w": mw_w(u[58], 0xFFFFFFFF),
            "sys_power_w": mw_w(u[75], 0xFFFF),
            "stapm_power_limit_w": mw_w(u[76], 0xFFFF),
            "current_stapm_limit_w": mw_w(u[77], 0xFFFF),
            "average_gfxclk_mhz": u16(u[78]),
            "average_socclk_mhz": u16(u[79]),
            "average_vpeclk_mhz": u16(u[80]),
            "average_ipuclk_mhz": u16(u[81]),
            "average_fclk_mhz": u16(u[82]),
            "average_vclk_mhz": u16(u[83]),
            "average_uclk_mhz": u16(u[84]),
            "average_mpipuclk_mhz": u16(u[85]),
            "throttle_residency": {
                "prochot": u32(u[104]),
                "spl": u32(u[105]),
                "fppt": u32(u[106]),
                "sppt": u32(u[107]),
                "thm_core": u32(u[108]),
                "thm_gfx": u32(u[109]),
                "thm_soc": u32(u[110]),
            },
        }
    hdr_paths = glob.glob("/usr/lib/modules/*/build/drivers/gpu/drm/amd/include/kgd_pp_interface.h")
    if hdr_paths:
        info["kernel_header"] = hdr_paths[0]
    for tool, args in [
        ("amd-smi", ["metric", "--json"]),
        ("rocm-smi", ["--showtemp", "--showpower", "--showclocks", "--showuse", "--json"]),
    ]:
        if shutil.which(tool):
            p = subprocess.run([tool, *args], capture_output=True, text=True, timeout=15)
            if p.returncode == 0:
                info[f"{tool}_sample"] = p.stdout[:1200]
                break
    return info


def audit_host_pmus() -> dict[str, Any]:
    res: dict[str, Any] = {}
    res["uname"] = os.uname().release
    res["cmdline"] = Path("/proc/cmdline").read_text().strip()
    res["perf_event_paranoid"] = int(Path("/proc/sys/kernel/perf_event_paranoid").read_text().strip())
    res["nmi_watchdog"] = int(Path("/proc/sys/kernel/nmi_watchdog").read_text().strip())

    # Enumerate /sys/bus/event_source/devices
    ev_devs = {}
    for d in sorted(Path("/sys/bus/event_source/devices").iterdir()):
        tpath = d / "type"
        ev_dir = d / "events"
        ev_names = sorted(e.name for e in ev_dir.iterdir() if not e.name.endswith((".scale", ".unit"))) if ev_dir.exists() else []
        ev_devs[d.name] = {
            "type": int(tpath.read_text().strip()) if tpath.exists() else None,
            "n_events": len(ev_names),
            "sample_events": ev_names[:12],
        }
    res["event_source_devices"] = ev_devs

    # Check amd-uncore module presence & load state
    lsmod_out = subprocess.check_output(["lsmod"], text=True)
    res["loaded_amd_modules"] = [ln.split()[0] for ln in lsmod_out.splitlines() if "amd" in ln.lower()]
    mi = subprocess.run(["modinfo", "amd-uncore"], capture_output=True, text=True)
    res["modinfo_amd_uncore"] = mi.stdout.strip() if mi.returncode == 0 else f"rc={mi.returncode}: {mi.stderr.strip()}"

    # GPU sysfs telemetry & idle check
    card = find_amdgpu_card()
    if card:
        gpu_info: dict[str, Any] = {"card_path": str(card)}
        for fname in ["gpu_busy_percent", "power_dpm_force_performance_level", "mem_info_vram_total", "mem_info_vram_used", "mem_info_gtt_total", "mem_info_gtt_used"]:
            fp = card / fname
            if fp.exists():
                gpu_info[fname] = fp.read_text().strip()
        hwmons = list((card / "hwmon").glob("hwmon*"))
        if hwmons:
            hw = hwmons[0]
            for hf in ["power1_average", "power1_cap", "temp1_input"]:
                if (hw / hf).exists():
                    gpu_info[f"hwmon_{hf}"] = (hw / hf).read_text().strip()
        gm_raw = (card / "gpu_metrics").read_bytes()
        gpu_info["gpu_metrics"] = decode_gpu_metrics_v3_0(gm_raw)
        res["gpu_sysfs"] = gpu_info

    # Live non-root perf_event_open tests on Zen 5 core, RAPL power, power_core, msr, amd_iommu_0, ibs_fetch, ibs_op
    live_tests: dict[str, Any] = {}

    def busy_loop(sec: float = 0.06) -> int:
        t0 = time.perf_counter()
        x = 1
        while time.perf_counter() - t0 < sec:
            for j in range(1000):
                x = (x * 1664525 + 1013904223 + j) & 0xFFFFFFFF
        return x

    # 1) Zen 5 core HW events (check how many simultaneous GP counters open cleanly with nmi_watchdog=1)
    core_events = [
        ("hw_cycles", 0, 0),
        ("hw_instructions", 0, 1),
        ("hw_cache_refs", 0, 2),
        ("hw_cache_misses", 0, 3),
        ("hw_branches", 0, 4),
        ("hw_branch_misses", 0, 5),
    ]
    core_res = []
    # Open individually
    for name, etype, cfg in core_events:
        attr = PerfEventAttr(type=etype, size=ctypes.sizeof(PerfEventAttr), config=cfg)
        fd, err = perf_event_open(attr, 0, -1, -1, PERF_FLAG_FD_CLOEXEC)
        if fd >= 0:
            v0 = int.from_bytes(os.read(fd, 8), "little")
            _ = busy_loop(0.02)
            v1 = int.from_bytes(os.read(fd, 8), "little")
            os.close(fd)
            core_res.append({"name": name, "ok": True, "delta": v1 - v0})
        else:
            core_res.append({"name": name, "ok": False, "errno": err})
    live_tests["zen5_core"] = core_res

    # Test simultaneous GP counter multiplexing (how many raw Zen 5 GP counters run 100% non-multiplexed)
    raw_cfgs = [0x76, 0xC0, 0xC2, 0xC3, 0x40, 0x41]  # cycles, ret_inst, ret_br, ret_br_misp, dc_acc, ls_dmnd
    mux_res = {}
    for k in [4, 5, 6]:
        fds = []
        ok = True
        for cfg in raw_cfgs[:k]:
            attr = PerfEventAttr(type=4, size=ctypes.sizeof(PerfEventAttr), config=cfg, read_format=3)  # enabled+running
            fd, err = perf_event_open(attr, 0, -1, -1, PERF_FLAG_FD_CLOEXEC)
            if fd < 0:
                ok = False
                break
            fds.append(fd)
        ratios = []
        if ok:
            _ = busy_loop(0.05)
            for fd in fds:
                val, en, run = struct.unpack("<QQQ", os.read(fd, 24))
                ratios.append(round(run / en, 3) if en > 0 else 0.0)
        for fd in fds:
            os.close(fd)
        mux_res[f"k={k}"] = {"opened": ok, "min_running_ratio": min(ratios) if ratios else 0.0, "ratios": ratios}
    live_tests["zen5_gp_simultaneous"] = mux_res

    # 2) RAPL power, power_core, msr, amd_iommu_0
    for pmu_name, ev_file, cpu_arg in [
        ("power", "energy-pkg", 0),
        ("power_core", "energy-core", 0),
        ("msr", "aperf", 0),
        ("msr", "mperf", 0),
        ("amd_iommu_0", "mem_pass_untrans", 0),
    ]:
        pdir = Path(f"/sys/bus/event_source/devices/{pmu_name}")
        if not pdir.exists():
            live_tests[f"{pmu_name}/{ev_file}"] = {"present": False}
            continue
        ptype = int((pdir / "type").read_text().strip())
        ev_txt = (pdir / "events" / ev_file).read_text().strip()
        m = re.search(r"(?:event|csource)=0x([0-9a-fA-F]+)", ev_txt)
        cfg = int(m.group(1), 16) if m else 0
        attr = PerfEventAttr(type=ptype, size=ctypes.sizeof(PerfEventAttr), config=cfg)
        fd, err = perf_event_open(attr, -1, cpu_arg, -1, PERF_FLAG_FD_CLOEXEC)
        if fd >= 0:
            v0 = int.from_bytes(os.read(fd, 8), "little")
            _ = busy_loop(0.05)
            v1 = int.from_bytes(os.read(fd, 8), "little")
            os.close(fd)
            scale_p = pdir / "events" / f"{ev_file}.scale"
            unit_p = pdir / "events" / f"{ev_file}.unit"
            scale = float(scale_p.read_text().strip()) if scale_p.exists() else 1.0
            unit = unit_p.read_text().strip() if unit_p.exists() else "raw"
            live_tests[f"{pmu_name}/{ev_file}"] = {
                "present": True, "ok": True, "delta_raw": v1 - v0,
                "scaled": round((v1 - v0) * scale, 6), "unit": unit,
            }
        else:
            live_tests[f"{pmu_name}/{ev_file}"] = {"present": True, "ok": False, "errno": err}

    # 3) IBS live ring-buffer sample delivery
    page_sz = os.sysconf("SC_PAGESIZE")
    mmap_len = (1 + 16) * page_sz
    prev_aff = os.sched_getaffinity(0)
    os.sched_setaffinity(0, {0})
    try:
        for ibs_name, cfg in [("ibs_fetch", 1 << 57), ("ibs_op", 0)]:
            pdir = Path(f"/sys/bus/event_source/devices/{ibs_name}")
            if not pdir.exists():
                live_tests[ibs_name] = {"present": False}
                continue
            ptype = int((pdir / "type").read_text().strip())
            attr = PerfEventAttr(
                type=ptype, size=ctypes.sizeof(PerfEventAttr), config=cfg,
                sample_period=50000, sample_type=PERF_SAMPLE_IP | PERF_SAMPLE_RAW, flags=1,
            )
            fd, err = perf_event_open(attr, -1, 0, -1, PERF_FLAG_FD_CLOEXEC)
            if fd < 0:
                live_tests[ibs_name] = {"present": True, "ok": False, "errno": err}
                continue
            mm = mmap.mmap(fd, mmap_len, prot=mmap.PROT_READ | mmap.PROT_WRITE, flags=mmap.MAP_SHARED)
            try:
                fcntl.ioctl(fd, PERF_EVENT_IOC_ENABLE, 0)
                _ = busy_loop(0.08)
                fcntl.ioctl(fd, PERF_EVENT_IOC_DISABLE, 0)
                data_head = struct.unpack_from("<Q", mm, 1024)[0]
                data_off = struct.unpack_from("<Q", mm, 1040)[0] or page_sz
                data_sz = struct.unpack_from("<Q", mm, 1048)[0] or (16 * page_sz)
                pos, n_samp = 0, 0
                lim = min(data_head, data_sz)
                while pos + 8 <= lim:
                    rt, _, rsz = struct.unpack_from("<IHH", mm, data_off + (pos % data_sz))
                    if rsz < 8 or pos + rsz > lim:
                        break
                    if rt == PERF_RECORD_SAMPLE:
                        n_samp += 1
                    pos += rsz
                live_tests[ibs_name] = {"present": True, "ok": True, "samples": n_samp, "bytes": data_head}
            finally:
                mm.close()
                os.close(fd)
    finally:
        os.sched_setaffinity(0, prev_aff)

    res["live_tests"] = live_tests
    return res


# ==============================================================================
# PART 3B / 3C / 3D: GPU All-255-Counter Liveness, 8-Tier Memory Calibration, ATT
# ==============================================================================
GPU_BENCH_SRC = r"""
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <cstdio>
#include <cstdint>

static __device__ __forceinline__ float4 load_nt(const float4 * p) {
    float4 v;
    v.x = __builtin_nontemporal_load(&p->x);
    v.y = __builtin_nontemporal_load(&p->y);
    v.z = __builtin_nontemporal_load(&p->z);
    v.w = __builtin_nontemporal_load(&p->w);
    return v;
}

__global__ void k_warmup(const float4 * __restrict__ src, float * __restrict__ out, size_t n4) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n4) { float4 v = src[tid]; if (tid == 0) out[0] = v.x; }
}

// Multi-pass working-set reader inside ONE dispatch so caches are NOT flushed between passes!
// Pass 0 warms up; passes 1..REPS-1 hit the target cache tier (L1 / GL2 / MALL / DRAM).
// Use a data-dependent shift (r * 37) to strictly prevent LLVM from hoisting loads out of r-loop.
template <int REPS, bool NT>
__global__ void k_tier_read(const float4 * __restrict__ src, float * __restrict__ out, size_t n4) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    float acc = 0.0f;
    for (int r = 0; r < REPS; ++r) {
        size_t rot = ((size_t)r * 64ULL) & (n4 - 1ULL);
        for (size_t i = tid; i < n4; i += stride) {
            size_t idx = (i + rot) & (n4 - 1ULL);
            float4 v = NT ? load_nt(src + idx) : src[idx];
            acc += (v.x + v.y) + (v.z + v.w);
        }
        asm volatile("" : "+v"(acc));
    }
    if (tid == 0) out[0] = acc;
}

// Rich excitation kernel: VMEM read+write, SMEM/scalar, LDS + intentional bank conflicts, barriers,
// dual-issue VALU, and high VGPR/LDS occupancy pressure (excites SQ, SPI, GL1C, GL2C, GCEA, TA, TCP, TD)
__global__ void k_excite_all(const float4 * __restrict__ src, float4 * __restrict__ dst, size_t n4, const float * __restrict__ sbuf) {
    __shared__ float smem[256 * 16]; // 16 KiB LDS -> triggers SPI LDS pressure at high waves
    int tid = threadIdx.x;
    size_t idx = (size_t)blockIdx.x * blockDim.x + tid;
    float s0 = sbuf[0]; // scalar load (SMEM / SQC)
    float s1 = sbuf[1];
    float4 v = (idx < n4) ? src[idx] : make_float4(s0, s1, 1.0f, 2.0f);
    // Intentional 4-way LDS bank conflict stride (* 4) + normal stores
    smem[(tid * 4) & 4095] = v.x;
    smem[((tid * 4) + 1) & 4095] = v.y;
    smem[((tid * 4) + 2) & 4095] = v.z;
    smem[((tid * 4) + 3) & 4095] = v.w;
    __syncthreads();
    float a = smem[(tid * 8) & 4095] + s0;
    float b = smem[((tid * 8) + 32) & 4095] + s1; // bank conflict!
    float c = smem[((tid * 8) + 64) & 4095];
    float d = smem[((tid * 8) + 96) & 4095];
    #pragma unroll 8
    for (int k = 0; k < 128; ++k) {
        a = fmaf(a, 1.00001f, b);
        b = fmaf(b, 0.99999f, c);
        c = fmaf(c, 1.00002f, d);
        d = fmaf(d, 0.99998f, a);
    }
    __syncthreads();
    if (idx < n4) dst[idx] = make_float4(a, b, c, d);
}

int main(int argc, char ** argv) {
    int mode = (argc > 1) ? atoi(argv[1]) : 0;
    // mode 0: 8-tier memory hierarchy sweep (timed via hipEvents)
    // mode 1: fast 2-kernel excitation (16 MiB MALL + k_excite_all) for 255-counter liveness sweep
    // mode 2: tiny ATT target (k_excite_all + 16 MiB read)
    const size_t n128m = (128ULL * 1024 * 1024) / sizeof(float4); // power of 2: 8,388,608 float4s
    const size_t n64m  = (64ULL  * 1024 * 1024) / sizeof(float4);
    const size_t n16m  = (16ULL  * 1024 * 1024) / sizeof(float4);
    const size_t n8m   = (8ULL   * 1024 * 1024) / sizeof(float4);
    const size_t n2m   = (2ULL   * 1024 * 1024) / sizeof(float4);
    const size_t n1m   = (1ULL   * 1024 * 1024) / sizeof(float4);
    const size_t n256k = (256ULL * 1024)        / sizeof(float4);

    float4 * d_src = nullptr;
    float4 * d_dst = nullptr;
    float  * d_out = nullptr;
    float  * d_s   = nullptr;
    size_t alloc_n = (mode == 0) ? n128m : n16m;
    if (hipMalloc(&d_src, alloc_n * sizeof(float4)) != hipSuccess) return 2;
    if (hipMalloc(&d_dst, n2m * sizeof(float4)) != hipSuccess) return 2;
    if (hipMalloc(&d_out, 64) != hipSuccess) return 2;
    if (hipMalloc(&d_s, 64) != hipSuccess) return 2;
    (void)hipMemset(d_src, 0x3f, alloc_n * sizeof(float4));
    (void)hipMemset(d_s, 0x3f, 64);
    (void)hipDeviceSynchronize();

    if (mode == 1) {
        // 16 MiB x 2 = 32 MiB read + rich compute/LDS/write excitation
        k_tier_read<2, false><<<160, 256>>>(d_src, d_out, n16m);
        k_excite_all<<<2048, 256>>>(d_src, d_dst, n2m, d_s);
        (void)hipDeviceSynchronize();
    } else if (mode == 2) {
        k_excite_all<<<320, 256>>>(d_src, d_dst, n2m / 4, d_s);
        k_tier_read<2, false><<<160, 256>>>(d_src, d_out, n16m);
        (void)hipDeviceSynchronize();
    } else {
        // mode == 0: 8-tier power-of-2 working-set sweep!
        // Use grid=160, block=256 (40,960 threads -> 4 waves/CU on 40 CUs; enough parallelism to saturate bus)
        // Wait: for 256 KiB (16,384 float4), use grid=40, block=256 (10,240 threads) so every CU stays busy
        struct Tier { const char * name; size_t n4; int reps; bool nt; int grid; };
        // Each tier reads >= 64 MiB total (except 256K: 64 reps = 16 MiB, 1M: 64 reps = 64 MiB)
        hipEvent_t e0, e1;
        (void)hipEventCreate(&e0); (void)hipEventCreate(&e1);
        k_warmup<<<160, 256>>>(d_src, d_out, n1m);
        (void)hipDeviceSynchronize();
        auto run_t = [&](const char * label, auto fn, size_t total_bytes) {
            (void)hipEventRecord(e0);
            fn();
            (void)hipEventRecord(e1);
            (void)hipEventSynchronize(e1);
            float ms = 0.0f;
            (void)hipEventElapsedTime(&ms, e0, e1);
            double gbs = (double)total_bytes / (ms * 1e6);
            std::printf("TIER %s bytes=%zu ms=%.4f gbs=%.2f\n", label, total_bytes, ms, gbs);
        };
        // T0: 256 KiB x 64 = 16 MiB (fits in 1.25 MiB L1 + 2 MiB GL2)
        run_t("T0_256K_x64",  [&]{ k_tier_read<64, false><<<40,  256>>>(d_src, d_out, n256k); }, 64ULL * 256 * 1024);
        // T1: 1 MiB x 64 = 64 MiB (fits in 2 MiB GL2!)
        run_t("T1_1M_x64",    [&]{ k_tier_read<64, false><<<160, 256>>>(d_src, d_out, n1m);   }, 64ULL * 1024 * 1024);
        // T2: 2 MiB x 32 = 64 MiB (at GL2 2 MiB cliff!)
        run_t("T2_2M_x32",    [&]{ k_tier_read<32, false><<<160, 256>>>(d_src, d_out, n2m);   }, 64ULL * 1024 * 1024);
        // T3: 8 MiB x 8 = 64 MiB (misses GL2, fits comfortably in 32 MiB MALL!)
        run_t("T3_8M_x8",     [&]{ k_tier_read<8,  false><<<160, 256>>>(d_src, d_out, n8m);   }, 64ULL * 1024 * 1024);
        // T4: 16 MiB x 4 = 64 MiB (fits in 32 MiB MALL!)
        run_t("T4_16M_x4",    [&]{ k_tier_read<4,  false><<<160, 256>>>(d_src, d_out, n16m);  }, 64ULL * 1024 * 1024);
        // T5: 64 MiB x 2 = 128 MiB (spills 32 MiB MALL -> LPDDR5X DRAM!)
        run_t("T5_64M_x2",    [&]{ k_tier_read<2,  false><<<160, 256>>>(d_src, d_out, n64m);  }, 128ULL * 1024 * 1024);
        // T6: 128 MiB x 2 = 256 MiB (deep LPDDR5X DRAM!)
        run_t("T6_128M_x2",   [&]{ k_tier_read<2,  false><<<160, 256>>>(d_src, d_out, n128m); }, 256ULL * 1024 * 1024);
        // T7: 128 MiB x 2 NT (non-temporal bypass)
        run_t("T7_128M_x2_NT",[&]{ k_tier_read<2,  true> <<<160, 256>>>(d_src, d_out, n128m); }, 256ULL * 1024 * 1024);
        (void)hipEventDestroy(e0); (void)hipEventDestroy(e1);
    }

    (void)hipFree(d_src); (void)hipFree(d_dst); (void)hipFree(d_out); (void)hipFree(d_s);
    return 0;
}
"""


def parse_list_avail() -> tuple[dict[str, list[str]], list[str]]:
    out = subprocess.check_output(["rocprofv3", "--list-avail"], env=ENV, text=True, stderr=subprocess.DEVNULL)
    blocks: dict[str, list[str]] = defaultdict(list)
    derived: list[str] = []
    cur_name = None
    cur_block = None
    for ln in out.splitlines():
        s = ln.strip()
        if s.startswith("Counter_Name") or s.startswith("Metric_Name") or "Counter_Name:" in s:
            if cur_name and cur_block is None:
                derived.append(cur_name)
            cur_name = s.split(":", 1)[1].strip()
            cur_block = None
        elif s.startswith("Block") and cur_name:
            cur_block = s.split(":", 1)[1].strip()
            blocks[cur_block].append(cur_name)
        elif s.startswith("Expression") and cur_name and cur_block is None:
            derived.append(cur_name)
            cur_name = None
    if cur_name and cur_block is None:
        derived.append(cur_name)
    return dict(blocks), sorted(set(derived))


def run_pmc_dispatches(exe: Path, pmcs: list[str], mode: int, timeout: int = 60) -> tuple[bool, list[dict[str, Any]], str, str]:
    with tempfile.TemporaryDirectory(prefix="pmu3_") as d:
        cmd = ["rocprofv3", "--pmc", *pmcs, "--output-format", "csv", "-d", d, "-o", "out", "--", str(exe), str(mode)]
        p = subprocess.run(cmd, env=ENV, capture_output=True, text=True, timeout=timeout)
        if p.returncode != 0:
            err = (p.stderr + "\n" + p.stdout).strip().splitlines()
            return False, [], p.stdout, "\n".join(err[-6:])
        csvs = glob.glob(os.path.join(d, "**", "*counter_collection*.csv"), recursive=True)
        if not csvs:
            return False, [], p.stdout, "no counter_collection csv"
        by_disp: dict[int, dict[str, float]] = defaultdict(dict)
        knames: dict[int, str] = {}
        with open(csvs[0]) as f:
            for r in csv.DictReader(f):
                did = int(r["Dispatch_Id"])
                knames[did] = r["Kernel_Name"]
                by_disp[did][r["Counter_Name"]] = float(r["Counter_Value"])
        disps = [
            {"did": d_id, "kernel": knames[d_id], "counters": by_disp[d_id]}
            for d_id in sorted(by_disp)
            if "k_tier_read" in knames[d_id] or "k_excite_all" in knames[d_id]
        ]
        return True, disps, p.stdout, ""


def main() -> None:
    report: dict[str, Any] = {}

    # ===== 3A: Host / Uncore PMUs + GPU Idle Check =====
    print("=== 3A: Linux 7.3.9 Host/Uncore PMUs & GPU Idle Check ===", flush=True)
    host_res = audit_host_pmus()
    report["host_pmus"] = host_res
    gpu_busy = host_res.get("gpu_sysfs", {}).get("gpu_busy_percent", "?")
    print(f"  Kernel: {host_res['uname']} | paranoid={host_res['perf_event_paranoid']} | nmi_watchdog={host_res['nmi_watchdog']}", flush=True)
    print(f"  GPU busy right now: {gpu_busy}% | VRAM={host_res.get('gpu_sysfs',{}).get('mem_info_vram_used','?')}/{host_res.get('gpu_sysfs',{}).get('mem_info_vram_total','?')}", flush=True)
    print(f"  Event sources ({len(host_res['event_source_devices'])}): {', '.join(sorted(host_res['event_source_devices']))}", flush=True)
    print(f"  Zen5 GP simultaneous: {host_res['live_tests']['zen5_gp_simultaneous']}", flush=True)
    for k in ["power/energy-pkg", "power_core/energy-core", "msr/aperf", "amd_iommu_0/mem_pass_untrans", "ibs_fetch", "ibs_op"]:
        print(f"  {k:30s}: {host_res['live_tests'].get(k)}", flush=True)

    # Check rocprofv3-avail info --pc-sampling (search PATH + /opt/rocm)
    avail_bin = shutil.which("rocprofv3-avail")
    if not avail_bin:
        for cand in [
            "/opt/rocm/bin/rocprofv3-avail",
            "/opt/rocm/libexec/rocprofiler-sdk/rocprofv3-avail",
            "/opt/rocm/lib/rocprofiler-sdk/rocprofv3-avail",
        ]:
            if os.path.exists(cand):
                avail_bin = cand
                break
    if avail_bin:
        pc_avail = subprocess.run([avail_bin, "info", "--pc-sampling"], env=ENV, capture_output=True, text=True, timeout=15)
        report["pc_sampling_avail"] = {"bin": avail_bin, "rc": pc_avail.returncode, "stdout": pc_avail.stdout.strip(), "stderr": pc_avail.stderr.strip()}
        print(f"\n=== {avail_bin} info --pc-sampling (rc={pc_avail.returncode}) ===", flush=True)
        print("  " + (pc_avail.stdout.strip() or pc_avail.stderr.strip()).replace("\n", "\n  ")[:600], flush=True)
    else:
        pc_avail = subprocess.run(["rocprofv3", "--list-avail"], env=ENV, capture_output=True, text=True, timeout=15)
        pc_lines = [ln for ln in (pc_avail.stdout + "\n" + pc_avail.stderr).splitlines() if "pc_sampl" in ln.lower() or "stochastic" in ln.lower() or "host_trap" in ln.lower()]
        report["pc_sampling_avail"] = {"bin": None, "pc_lines_in_list_avail": pc_lines}
        print(f"\n=== rocprofv3-avail not found; pc-sampling lines in --list-avail: {pc_lines} ===", flush=True)

    # Build GPU microbench
    with tempfile.TemporaryDirectory(prefix="pmu3_bin_") as bdir:
        src = Path(bdir) / "gpu_bench.hip.cpp"
        exe = Path(bdir) / "gpu_bench"
        src.write_text(GPU_BENCH_SRC)
        cp = subprocess.run([HIPCC, "-O3", "--offload-arch=gfx1151", str(src), "-o", str(exe)], capture_output=True, text=True, timeout=60)
        assert cp.returncode == 0, f"hipcc failed:\n{cp.stderr}"
        print("\n[BUILD] gpu_bench OK", flush=True)

        # ===== 3B: Complete 255-Counter Liveness Sweep across ALL 13 Blocks =====
        print("\n=== 3B: Complete 255-Counter Hardware Liveness Sweep (13 blocks, packed passes) ===", flush=True)
        blocks, derived = parse_list_avail()
        report["inventory"] = {
            "n_blocks": len(blocks),
            "n_hw_counters": sum(len(v) for v in blocks.values()),
            "n_derived_metrics": len(derived),
            "per_block_counts": {b: len(v) for b, v in sorted(blocks.items())},
            "derived_sample": derived[:30],
        }
        # Pack across blocks respecting SLOT_LIMITS
        queues = {b: list(v) for b, v in sorted(blocks.items())}
        passes: list[list[str]] = []
        while any(queues.values()):
            batch: list[str] = []
            for b in sorted(queues):
                lim = SLOT_LIMITS.get(b, 1)
                take = queues[b][:lim]
                queues[b] = queues[b][lim:]
                batch.extend(take)
            if batch:
                passes.append(batch)
        print(f"  Sweeping {sum(len(v) for v in blocks.values())} HW counters in {len(passes)} packed passes...", flush=True)

        counter_vals: dict[str, dict[str, float]] = {}
        failed_counters: list[tuple[str, str]] = []
        for pi, batch in enumerate(passes, 1):
            ok, disps, _, err = run_pmc_dispatches(exe, batch, mode=1)
            if ok and disps:
                for c in batch:
                    v_read = disps[0]["counters"].get(c, None) if len(disps) >= 1 else None
                    v_exc = disps[1]["counters"].get(c, None) if len(disps) >= 2 else None
                    counter_vals[c] = {"k_read16m": v_read, "k_excite_all": v_exc}
            else:
                # Bisect / individual fallback if any single counter in batch broke
                for c in batch:
                    ok1, d1, _, e1 = run_pmc_dispatches(exe, [c], mode=1)
                    if ok1 and d1:
                        counter_vals[c] = {
                            "k_read16m": d1[0]["counters"].get(c, None) if len(d1) >= 1 else None,
                            "k_excite_all": d1[1]["counters"].get(c, None) if len(d1) >= 2 else None,
                        }
                    else:
                        failed_counters.append((c, e1))
            print(f"  pass {pi:2d}/{len(passes)} ({len(batch):2d} ctrs): ok={ok}", flush=True)

        # Summarize per block: LIVE vs ALWAYS_ZERO vs FAILED
        block_summary: dict[str, Any] = {}
        for b, ctrs in sorted(blocks.items()):
            live, zero, missing = [], [], []
            for c in ctrs:
                if c not in counter_vals:
                    missing.append(c)
                else:
                    v0 = counter_vals[c].get("k_read16m") or 0.0
                    v1 = counter_vals[c].get("k_excite_all") or 0.0
                    if v0 != 0.0 or v1 != 0.0:
                        live.append((c, round(v0, 1), round(v1, 1)))
                    else:
                        zero.append(c)
            block_summary[b] = {
                "total": len(ctrs),
                "slot_limit": SLOT_LIMITS.get(b, 1),
                "live_count": len(live),
                "zero_count": len(zero),
                "failed_count": len(missing),
                "live": live,
                "zero": zero,
                "failed": missing,
            }
            print(f"  Block {b:5s} (slots={SLOT_LIMITS.get(b,1)}): LIVE={len(live):2d}/{len(ctrs):2d} | ZERO={len(zero):2d} | FAIL={len(missing)}", flush=True)
            if b in ("TCP", "SPI", "GCEA", "CPC", "GRBM", "GL1A", "TA", "TD", "SQG", "CPF"):
                if live:
                    print("    LIVE: " + ", ".join(f"{n}({v0:.0f}/{v1:.0f})" for n, v0, v1 in live[:10]), flush=True)
                if zero:
                    print("    ZERO: " + ", ".join(zero[:10]), flush=True)
        report["block_liveness"] = block_summary
        report["failed_counters"] = failed_counters

        # ===== 3C: Fixed 8-Tier Memory Hierarchy Calibration Sweep =====
        print("\n=== 3C: Fixed 8-Tier Memory Hierarchy Calibration (L1 -> GL2 -> MALL -> LPDDR5X -> NT) ===", flush=True)
        # First get clean wall-clock GB/s WITHOUT rocprofv3 overhead
        bare = subprocess.run([str(exe), "0"], env=ENV, capture_output=True, text=True, timeout=60)
        bare_tiers: list[dict[str, Any]] = []
        for ln in bare.stdout.splitlines():
            m = re.match(r"TIER\s+(\S+)\s+bytes=(\d+)\s+ms=([0-9.]+)\s+gbs=([0-9.]+)", ln)
            if m:
                bare_tiers.append({
                    "tier": m.group(1),
                    "bytes": int(m.group(2)),
                    "bare_ms": float(m.group(3)),
                    "bare_gbs": float(m.group(4)),
                })

        # Select the best verified counters across GL1C, GL2C, GCEA, GRBM, SQ, CPC (obeying SLOT_LIMITS!)
        tier_passes = [
            ["GL1C_REQ", "GL1C_REQ_MISS", "GL1C_GL2_REQ_READ_LATENCY", "GL2C_HIT", "GL2C_MISS", "GL2C_EA_RDREQ_128B", "GL2C_EA_RDREQ_DRAM",
             "GCEA_RDRAM_SIZE_REQ", "GCEA_SARB_BUSY", "GRBM_COUNT", "GRBM_UTCL2_BUSY",
             "SQ_WAVES", "SQ_WAVE_CYCLES", "SQ_WAIT_ANY", "SQ_WAIT_CNT_VMVS", "SQ_WAIT_CNT_LGKM", "SQ_WAIT_DELAY_ALU", "SQ_INSTS_VALU", "SQ_INSTS_DUAL_VALU_WAVE32"],
            ["GCEA_SARB_STALLED", "GCEA_SARB_STARVING", "GRBM_EA_BUSY", "CPC_UTCL1_STALL_ON_TRANSLATION", "CPC_CPC_STAT_BUSY",
             "GL2C_EA_RDREQ_64B", "GL2C_MC_RDREQ"],
        ]
        # Add any live TCP counters automatically if found!
        live_tcp = [x[0] for x in block_summary.get("TCP", {}).get("live", [])][:4]
        if live_tcp:
            tier_passes[1].extend(live_tcp)

        tier_counters: list[dict[str, float]] = [{} for _ in range(len(bare_tiers))]
        for tp in tier_passes:
            ok, disps, _, err = run_pmc_dispatches(exe, tp, mode=0, timeout=90)
            if not ok:
                print(f"  [WARN] tier pass failed: {err}", flush=True)
                continue
            for idx in range(min(len(disps), len(tier_counters))):
                tier_counters[idx].update(disps[idx]["counters"])

        tier_table = []
        hdr = (
            f"{'Tier':14s} | {'GB/s':>7s} | {'GL2_Hit%':>8s} | {'GL1_Lat':>7s} | "
            f"{'EA_Stl/Bsy':>10s} | {'UTCL2%':>6s} | {'VMVS%':>5s} | {'EA_128B':>9s} | {'GCEA_32B':>9s}"
        )
        print(hdr, flush=True)
        print("-" * len(hdr), flush=True)
        for tinfo, c in zip(bare_tiers, tier_counters):
            gl2_h = c.get("GL2C_HIT", 0.0)
            gl2_m = c.get("GL2C_MISS", 0.0)
            gl2_hr = (100.0 * gl2_h / (gl2_h + gl2_m)) if (gl2_h + gl2_m) > 0 else 0.0
            gl1_m = c.get("GL1C_REQ_MISS", 0.0)
            gl1_lat = c.get("GL1C_GL2_REQ_READ_LATENCY", 0.0) / gl1_m if gl1_m > 0 else 0.0
            ea_b = c.get("GCEA_SARB_BUSY", 0.0)
            ea_s = c.get("GCEA_SARB_STALLED", 0.0)
            ea_rat = ea_s / ea_b if ea_b > 0 else 0.0
            grbm = c.get("GRBM_COUNT", 0.0)
            utcl2_pct = 100.0 * c.get("GRBM_UTCL2_BUSY", 0.0) / grbm if grbm > 0 else 0.0
            sq_cyc = c.get("SQ_WAVE_CYCLES", 0.0)
            vmvs_pct = 100.0 * c.get("SQ_WAIT_CNT_VMVS", 0.0) / sq_cyc if sq_cyc > 0 else 0.0
            row = {
                **tinfo,
                "gl2_hit_pct": round(gl2_hr, 2),
                "gl1_gl2_lat_cyc": round(gl1_lat, 1),
                "ea_stall_to_busy": round(ea_rat, 3),
                "utcl2_busy_pct": round(utcl2_pct, 2),
                "sq_vmvs_wait_pct": round(vmvs_pct, 2),
                "raw": c,
            }
            tier_table.append(row)
            print(
                f"{tinfo['tier']:14s} | {tinfo['bare_gbs']:7.1f} | {gl2_hr:7.2f}% | {gl1_lat:7.1f} | "
                f"{ea_rat:10.3f} | {utcl2_pct:5.1f}% | {vmvs_pct:4.1f}% | "
                f"{c.get('GL2C_EA_RDREQ_128B', 0):9.0f} | {c.get('GCEA_RDRAM_SIZE_REQ', 0):9.0f}",
                flush=True,
            )
        report["memory_tier_calibration"] = tier_table

        # ===== 3D: ATT / SQTT Deep Inspection =====
        print("\n=== 3D: ATT / SQTT Deep Inspection (--att) ===", flush=True)
        att_info: dict[str, Any] = {}
        with tempfile.TemporaryDirectory(prefix="pmu3_att_") as adir:
            cmd = ["rocprofv3", "--att", "-d", adir, "-o", "att_probe", "--", str(exe), "2"]
            p = subprocess.run(cmd, env=ENV, capture_output=True, text=True, timeout=60)
            att_info["rc"] = p.returncode
            csv_files = sorted(glob.glob(os.path.join(adir, "**", "*.csv"), recursive=True))
            db_files = sorted(glob.glob(os.path.join(adir, "**", "*.db"), recursive=True))
            att_info["csv_files"] = [(os.path.basename(f), os.path.getsize(f)) for f in csv_files]
            att_info["db_files"] = [(os.path.basename(f), os.path.getsize(f)) for f in db_files]
            print(f"  rc={p.returncode} | CSVs={len(csv_files)} | DBs={len(db_files)}", flush=True)
            # Inspect the largest CSV (likely k_excite_all!)
            if csv_files:
                biggest = max(csv_files, key=os.path.getsize)
                with open(biggest) as f:
                    lines = [f.readline().rstrip("\n") for _ in range(18)]
                att_info["sample_csv_name"] = os.path.basename(biggest)
                att_info["sample_csv_head"] = lines
                print(f"  Sample CSV: {os.path.basename(biggest)} ({os.path.getsize(biggest)} B)", flush=True)
                for ln in lines[:12]:
                    print("    " + ln[:140], flush=True)
            if db_files:
                con = sqlite3.connect(db_files[0])
                tables = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
                att_info["db_tables"] = tables
                con.close()
                print(f"  DB tables ({len(tables)}): {', '.join(tables[:15])}", flush=True)
        report["att_inspection"] = att_info

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2))
    print(f"\n[SAVED] {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
