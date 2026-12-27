#!/usr/bin/env python3
"""0%-multiplex, READY-synchronized proof of Strix Halo's direct hardware 32 MiB MALL counters in `amd_df`.

Calibrated AMD Strix Halo (Family 1Ah Model 70h, DF 4.5, 8 simultaneous PMCs at rr=1.00):
  - `amd_df` ev = 0x005 + k*0x40, umask = 0x20  : Pre-MALL Total CS 64B read beats (all masters, MALL + DRAM)
  - `amd_df` ev = 0x005 + k*0x40, umask = 0x08  : Post-MALL LPDDR5X DRAM read misses ONLY (64B beats)
  - `amd_df` ev = 0x01F + k*0x40, umask = 0xFFF : LPDDR5X DRAM writes (all masters, 64B beats)
  - `amd_df` ev = 0x41F + k*0x40, umask = 0xFFE/0xFFF : Per-master GPU GCM0..7 (inst 16..23) Read / Write
  - `amd_df` ev = 0x61E / 0x65E,  umask = 0xFFE/0xFFF : Per-master CPU CCD0 (CCM0) / CCD1 (CCM1) Read / Write
  - Note: `ev = 0x007 + k*0x40, umask = 0x02` counts GPU-only pre-MALL reads (misses CPU reads).

Measures numerator (um=0x08) and denominator (um=0x20) SIMULTANEOUSLY across 4 CS pairs per pass
(8 PMCs/pass -> guaranteed rr=1.000 on DF 4.5!) from 8 MiB to 128 MiB cached plus non-temporal bypass.
"""
from __future__ import annotations

import ctypes
import json
import os
import re
import statistics
import struct
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

OUT_JSON = Path(os.environ.get("ATLAS_OUT_DIR", "results")) / "df_mall_direct_counters.json"
HIPCC = "/opt/rocm/bin/hipcc"

ENV = os.environ.copy()
ENV.update({"HSA_ENABLE_COREDUMP": "0", "ROCR_VISIBLE_DEVICES": "0", "HIP_VISIBLE_DEVICES": "0"})

_SYS_PERF_EVENT_OPEN = 298
_PERF_FLAG_FD_CLOEXEC = 8
_LIBC = ctypes.CDLL(None, use_errno=True)


class _PerfEventAttr(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_uint32), ("size", ctypes.c_uint32), ("config", ctypes.c_uint64),
        ("sample_period", ctypes.c_uint64), ("sample_type", ctypes.c_uint64), ("read_format", ctypes.c_uint64),
        ("flags", ctypes.c_uint64), ("wakeup_events", ctypes.c_uint32), ("bp_type", ctypes.c_uint32),
        ("config1", ctypes.c_uint64), ("config2", ctypes.c_uint64), ("branch_sample_type", ctypes.c_uint64),
        ("sample_regs_user", ctypes.c_uint64), ("sample_stack_user", ctypes.c_uint32), ("clockid", ctypes.c_int32),
        ("sample_regs_intr", ctypes.c_uint64), ("aux_watermark", ctypes.c_uint32),
        ("sample_max_stack", ctypes.c_uint16), ("__reserved_2", ctypes.c_uint16),
    ]


def _df_cfg(event: int, umask: int) -> int:
    return (event & 0xFF) | (((event >> 8) & 0x3F) << 32) | ((umask & 0xFF) << 8) | (((umask >> 8) & 0xF) << 24)


def _open_df(df_type: int, event: int, umask: int) -> int:
    attr = _PerfEventAttr(type=df_type, size=ctypes.sizeof(_PerfEventAttr), config=_df_cfg(event, umask), read_format=3)
    return int(_LIBC.syscall(_SYS_PERF_EVENT_OPEN, ctypes.byref(attr), -1, 0, -1, _PERF_FLAG_FD_CLOEXEC))


def _read_pmu(fd: int) -> tuple[int, float]:
    val, en, run = struct.unpack("3Q", os.read(fd, 24))
    rr = (run / en) if en > 0 else 1.0
    if en > run > 0:
        val = int(val * (en / run))
    return val, rr


SRC = r"""
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>

static __device__ __forceinline__ float4 ld_nt(const float4 * p) {
    float4 v;
    v.x = __builtin_nontemporal_load(&p->x);
    v.y = __builtin_nontemporal_load(&p->y);
    v.z = __builtin_nontemporal_load(&p->z);
    v.w = __builtin_nontemporal_load(&p->w);
    return v;
}

template <bool NT, int REPS>
__global__ void k_read_steady(const float4 * __restrict__ src, float * __restrict__ out, size_t n4) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    float acc = 0.0f;
    for (int r = 0; r < REPS; ++r) {
        size_t rot = ((size_t)r * 64ULL) % n4;
        for (size_t i = tid; i < n4; i += stride) {
            size_t idx = i + rot;
            if (idx >= n4) idx -= n4;
            float4 v = NT ? ld_nt(src + idx) : src[idx];
            acc += (v.x + v.y) + (v.z + v.w);
        }
        asm volatile("" : "+v"(acc));
    }
    if (tid == 0) out[0] = acc;
}

int main(int argc, char ** argv) {
    size_t mb = (argc > 1) ? (size_t)atoi(argv[1]) : 16;
    int nt    = (argc > 2) ? atoi(argv[2]) : 0;
    int dur_ms = (argc > 3) ? atoi(argv[3]) : 1600;

    const size_t bytes = mb * 1024ULL * 1024ULL;
    const size_t n4 = bytes / sizeof(float4);
    const size_t flush_n4 = (128ULL * 1024 * 1024) / sizeof(float4);

    float4 * d_buf = nullptr, * d_flush = nullptr;
    float  * d_out = nullptr;
    if (hipMalloc(&d_buf, bytes) != hipSuccess) return 2;
    if (hipMalloc(&d_flush, flush_n4 * sizeof(float4)) != hipSuccess) return 2;
    if (hipMalloc(&d_out, 64) != hipSuccess) return 2;
    (void)hipMemset(d_buf, 0x3f, bytes);
    (void)hipMemset(d_flush, 0x3f, flush_n4 * sizeof(float4));
    (void)hipDeviceSynchronize();

    // Flush MALL cold for NT mode; prime cleanly for cached mode
    if (nt) {
        k_read_steady<false, 2><<<320, 256>>>(d_flush, d_out, flush_n4);
    } else {
        k_read_steady<false, 8><<<320, 256>>>(d_buf, d_out, n4);
    }
    (void)hipDeviceSynchronize();

    // Signal Python host that initialization & priming are 100% done!
    std::printf("READY\n");
    std::fflush(stdout);

    hipEvent_t e0, e1;
    (void)hipEventCreate(&e0); (void)hipEventCreate(&e1);
    double tot_ms = 0.0;
    double tot_bytes = 0.0;
    while (tot_ms < (double)dur_ms) {
        (void)hipEventRecord(e0);
        if (!nt) {
            if (mb <= 32) { k_read_steady<false, 64><<<320, 256>>>(d_buf, d_out, n4); tot_bytes += (double)bytes * 64.0; }
            else          { k_read_steady<false,  8><<<320, 256>>>(d_buf, d_out, n4); tot_bytes += (double)bytes *  8.0; }
        } else {
            if (mb <= 32) { k_read_steady<true,  32><<<320, 256>>>(d_buf, d_out, n4); tot_bytes += (double)bytes * 32.0; }
            else          { k_read_steady<true,   8><<<320, 256>>>(d_buf, d_out, n4); tot_bytes += (double)bytes *  8.0; }
        }
        (void)hipEventRecord(e1);
        (void)hipEventSynchronize(e1);
        float ms = 0.0f;
        (void)hipEventElapsedTime(&ms, e0, e1);
        tot_ms += ms;
    }
    std::printf("DONE mb=%zu nt=%d tot_ms=%.1f gbs=%.2f\n", mb, nt, tot_ms, tot_bytes / (tot_ms * 1e6));
    (void)hipEventDestroy(e0); (void)hipEventDestroy(e1);
    (void)hipFree(d_buf); (void)hipFree(d_flush); (void)hipFree(d_out);
    return 0;
}
"""


def measure_point(exe: Path, mb: int, nt: int, label: str) -> dict[str, Any]:
    df_type = int(Path("/sys/bus/event_source/devices/amd_df/type").read_text().strip())
    proc = subprocess.Popen([str(exe), str(mb), str(nt), "1800"], env=ENV, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    # Wait for READY so hipMemset never contaminates amd_df!
    assert proc.stdout is not None
    while True:
        ln = proc.stdout.readline()
        if not ln or ln.strip() == "READY":
            break
    time.sleep(0.08)

    # Measure ALL 16 CS in 4 clean 8-PMC batches (4 CS x {um=0x20, um=0x08} simultaneously -> rr = 1.000 on DF 4.5!)
    rates_20: list[float] = []
    rates_08: list[float] = []
    min_rr = 1.0
    for start in range(0, 16, 4):
        fds = {}
        batch_ks = tuple(range(start, min(start + 4, 16)))
        for k in batch_ks:
            fds[(k, 0x20)] = _open_df(df_type, 0x05 + k * 0x40, 0x20)
            fds[(k, 0x08)] = _open_df(df_type, 0x05 + k * 0x40, 0x08)
        t0 = time.monotonic()
        s0 = {key: _read_pmu(fd)[0] for key, fd in fds.items()}
        time.sleep(0.18)
        t1 = time.monotonic()
        dt = max(1e-6, t1 - t0)
        for k in batch_ks:
            v20, rr20 = _read_pmu(fds[(k, 0x20)])
            v08, rr08 = _read_pmu(fds[(k, 0x08)])
            os.close(fds[(k, 0x20)])
            os.close(fds[(k, 0x08)])
            min_rr = min(min_rr, rr20, rr08)
            rates_20.append(max(0, v20 - s0[(k, 0x20)]) / dt)
            rates_08.append(max(0, v08 - s0[(k, 0x08)]) / dt)

    rest_out, _ = proc.communicate(timeout=20)
    m = re.search(r"gbs=([0-9.]+)", rest_out)
    kgbs = float(m.group(1)) if m else 0.0

    tot_20_gbs = (sum(rates_20) * 64.0) / 1e9
    tot_08_gbs = (sum(rates_08) * 64.0) / 1e9
    mall_hit_pct = 100.0 * (1.0 - sum(rates_08) / max(1.0, sum(rates_20)))
    cv20 = statistics.stdev(rates_20) / max(1e-6, statistics.mean(rates_20))
    cv08 = statistics.stdev(rates_08) / max(1e-6, statistics.mean(rates_08))
    return {
        "label": label, "mb": mb, "nt": bool(nt),
        "kernel_gbs": round(kgbs, 2),
        "df_cs_total_gbs": round(tot_20_gbs, 2),
        "df_dram_miss_gbs": round(tot_08_gbs, 2),
        "df_mall_hit_gbs": round(max(0.0, tot_20_gbs - tot_08_gbs), 2),
        "mall_hit_pct": round(mall_hit_pct, 2),
        "cv_total": round(cv20, 4),
        "cv_miss": round(cv08, 4),
        "min_rr": round(min_rr, 4),
    }


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="e7d_", dir="/tmp") as bdir:
        src = Path(bdir) / "e7d.hip.cpp"
        exe = Path(bdir) / "e7d"
        src.write_text(SRC)
        cp = subprocess.run([HIPCC, "-O3", "--offload-arch=gfx1151", str(src), "-o", str(exe)], capture_output=True, text=True, timeout=60)
        assert cp.returncode == 0, f"hipcc failed:\n{cp.stderr}"

        points = [
            (8,   0, "8M_CACHED"),
            (16,  0, "16M_CACHED"),
            (24,  0, "24M_CACHED"),
            (32,  0, "32M_CACHED"),
            (40,  0, "40M_CACHED"),
            (48,  0, "48M_CACHED"),
            (64,  0, "64M_CACHED"),
            (128, 0, "128M_CACHED"),
            (16,  1, "16M_NT_BYPASS"),
            (128, 1, "128M_NT_BYPASS"),
        ]
        print("=== CLEAN 0%-MULTIPLEX DIRECT 32 MiB MALL CLIFF & NT-BYPASS PROOF (amd_df 16x CS: ev=0x05 um=0x08 vs 0x20) ===", flush=True)
        print(f"  {'Point':16s} | {'Kernel GB/s':>11s} | {'CS Tot (0x20)':>13s} | {'DRAM Miss (0x08)':>16s} | {'MALL Hit GB/s':>13s} | {'MALL Hit%':>9s} | {'rr':>4s}", flush=True)
        print("  " + "-" * 102, flush=True)
        rows = []
        for mb, nt, lbl in points:
            r = measure_point(exe, mb, nt, lbl)
            rows.append(r)
            print(
                f"  {lbl:16s} | {r['kernel_gbs']:11.2f} | {r['df_cs_total_gbs']:13.2f} | "
                f"{r['df_dram_miss_gbs']:16.2f} | {r['df_mall_hit_gbs']:13.2f} | {r['mall_hit_pct']:8.2f}% | {r['min_rr']:4.2f}",
                flush=True,
            )

        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps({
            "kernel": os.uname().release,
            "formula": {
                "cs_total_read_beats": "sum_{k=0..15} amd_df(event=0x005 + k*0x40, umask=0x20) * 64B",
                "cs_dram_miss_beats": "sum_{k=0..15} amd_df(event=0x005 + k*0x40, umask=0x08) * 64B",
                "cs_dram_write_beats": "sum_{k=0..15} amd_df(event=0x01F + k*0x40, umask=0xFFF) * 64B",
                "mall_hit_rate": "1 - sum(um=0x08) / sum(um=0x20)",
                "per_master_gpu_gcm": "event=0x41F + k*0x40 (k=0..7), umask=0xFFE (R) / 0xFFF (W)",
                "per_master_cpu_ccm": "event=0x61E (CCD0) / 0x65E (CCD1), umask=0xFFE (R) / 0xFFF (W)",
            },
            "cliff_sweep": rows,
        }, indent=2))
        print(f"\n[SAVED] {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
