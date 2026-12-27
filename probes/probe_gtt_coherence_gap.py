#!/usr/bin/env python3
"""Open #2 Probe: Dissect the 57.5 ns 2 GiB chase gap across GTT allocators on gfx1151.

Tests 5 allocators across the full 2 MiB-stride VA span ladder (16 MiB .. 4 GiB):
  0: hipMalloc (device/GTT cached, 2 MiB GPU PTEs)
  1: hipHostMallocDefault (pinned host, coherent MTYPE)
  2: hipHostMallocNonCoherent (pinned host, non-coherent / GL2-cached MTYPE control)
  3: mmap(2 MiB aligned, MADV_HUGEPAGE) + hipHostRegister (verified 2 MiB THP)
  4: mmap(MADV_NOHUGEPAGE) + hipHostRegister (4 KiB control)

Pairs each allocator with rocprofv3 GL2C_HIT / GL2C_MISS / GL2C_EA_RDREQ_128B / GRBM_UTCL2_BUSY
at both 16 MiB (8 pages, fits in UTCL1) and 2048 MiB (1024 pages, fills UTCL2) so GL2 bypass
(MTYPE coherence) and TLB / page-table-walk latency are separated unambiguously.
"""
from __future__ import annotations

import csv
import json
import os
import statistics
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

OUT_JSON = Path(os.environ.get("ATLAS_OUT_DIR", "results")) / "gtt_coherence_gap.json"
HIPCC = "/opt/rocm/bin/hipcc"
ROCPROF = "/opt/rocm/bin/rocprofv3"

ENV = os.environ.copy()
ENV.update({"HSA_ENABLE_COREDUMP": "0", "ROCR_VISIBLE_DEVICES": "0", "HIP_VISIBLE_DEVICES": "0"})

SRC = r"""
#include <hip/hip_runtime.h>
#include <sys/mman.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

__global__ void k_tlb_chase(const uint64_t * __restrict__ base, uint64_t * __restrict__ out,
                            int warmup_steps, int meas_steps) {
    uint64_t idx = 0;
    for (int i = 0; i < warmup_steps; ++i) {
        idx = base[idx];
    }
    uint64_t t0 = wall_clock64();
    for (int i = 0; i < meas_steps; ++i) {
        idx = base[idx];
    }
    uint64_t t1 = wall_clock64();
    out[0] = idx;
    out[1] = t1 - t0;
}

static double query_anon_huge_mb(void * ptr, size_t len) {
    uintptr_t target_lo = reinterpret_cast<uintptr_t>(ptr);
    uintptr_t target_hi = target_lo + len;
    std::ifstream f("/proc/self/smaps");
    std::string line;
    bool in_vma = false;
    double kb = 0.0;
    while (std::getline(f, line)) {
        unsigned long lo = 0, hi = 0;
        char perm[8] = {0};
        if (std::sscanf(line.c_str(), "%lx-%lx %7s", &lo, &hi, perm) == 3 &&
            (perm[0] == 'r' || perm[0] == '-')) {
            in_vma = ((uintptr_t)lo < target_hi && (uintptr_t)hi > target_lo);
        } else if (in_vma && line.rfind("AnonHugePages:", 0) == 0) {
            unsigned long v = 0;
            if (std::sscanf(line.c_str() + 14, "%lu", &v) == 1) kb += (double)v;
        }
    }
    return kb / 1024.0;
}

static void build_cycle(std::vector<uint64_t> & host_u64, size_t stride_bytes, size_t span_bytes) {
    size_t nodes = span_bytes / stride_bytes;
    size_t stride_u64 = stride_bytes / sizeof(uint64_t);
    std::vector<size_t> perm(nodes);
    std::iota(perm.begin(), perm.end(), 0);
    std::mt19937_64 rng(0x51a71a5ULL ^ span_bytes);
    std::shuffle(perm.begin(), perm.end(), rng);
    for (size_t i = 0; i < nodes; ++i) {
        size_t cur = perm[i];
        size_t nxt = perm[(i + 1) % nodes];
        host_u64[cur * stride_u64] = (uint64_t)(nxt * stride_u64);
    }
}

struct AllocBuf {
    void * raw_mmap = nullptr;
    size_t raw_len = 0;
    void * ptr = nullptr;
    int kind = 0;
    double anon_huge_mb = 0.0;
};

static bool alloc_buf(int kind, size_t bytes, AllocBuf & b) {
    b = AllocBuf{};
    b.kind = kind;
    if (kind == 0) {
        if (hipMalloc(&b.ptr, bytes) != hipSuccess) return false;
        (void)hipMemset(b.ptr, 0, bytes);
    } else if (kind == 1) {
        if (hipHostMalloc(&b.ptr, bytes, hipHostMallocDefault) != hipSuccess) return false;
        std::memset(b.ptr, 0, bytes);
    } else if (kind == 2) {
        if (hipHostMalloc(&b.ptr, bytes, hipHostMallocNonCoherent) != hipSuccess) return false;
        std::memset(b.ptr, 0, bytes);
    } else if (kind == 3 || kind == 4) {
        const size_t align = 2ULL << 20;
        b.raw_len = bytes + align;
        b.raw_mmap = mmap(nullptr, b.raw_len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (b.raw_mmap == MAP_FAILED) { b.raw_mmap = nullptr; return false; }
        uintptr_t base = reinterpret_cast<uintptr_t>(b.raw_mmap);
        uintptr_t aligned = (base + align - 1) & ~(align - 1);
        b.ptr = reinterpret_cast<void *>(aligned);
        (void)madvise(b.ptr, bytes, (kind == 3) ? MADV_HUGEPAGE : MADV_NOHUGEPAGE);
        // Touch every 4 KiB page before registering so kernel commits 2 MiB THP or 4 KiB pages
        uint8_t * p8 = static_cast<uint8_t *>(b.ptr);
        for (size_t off = 0; off < bytes; off += 4096) p8[off] = 1;
        b.anon_huge_mb = query_anon_huge_mb(b.ptr, bytes);
        if (hipHostRegister(b.ptr, bytes, hipHostRegisterDefault) != hipSuccess) return false;
    }
    return true;
}

static void free_buf(AllocBuf & b) {
    if (!b.ptr) return;
    if (b.kind == 0) (void)hipFree(b.ptr);
    else if (b.kind == 1 || b.kind == 2) (void)hipHostFree(b.ptr);
    else {
        (void)hipHostUnregister(b.ptr);
        if (b.raw_mmap) munmap(b.raw_mmap, b.raw_len);
    }
    b.ptr = nullptr;
}

int main(int argc, char ** argv) {
    // args: [kind] [span_mb_only_for_pmc]
    int only_kind = (argc > 1) ? atoi(argv[1]) : -1;
    int only_span_mb = (argc > 2) ? atoi(argv[2]) : -1;

    const char * names[] = {
        "hipMalloc",
        "hipHostMalloc_Default",
        "hipHostMalloc_NonCoherent",
        "mmap_2M_THP_reg",
        "mmap_4K_reg"
    };
    const size_t stride = 2ULL << 20; // 2 MiB
    const size_t max_bytes = (only_span_mb > 0 && only_span_mb <= 2048) ? (2048ULL << 20) : (4096ULL << 20);
    const int spans_mb[] = {16, 64, 128, 256, 512, 1024, 2048, 4096};
    const int n_spans = sizeof(spans_mb) / sizeof(spans_mb[0]);

    uint64_t * d_out = nullptr;
    if (hipMalloc(&d_out, 64) != hipSuccess) return 2;

    int wall_khz = 0;
    (void)hipDeviceGetAttribute(&wall_khz, hipDeviceAttributeWallClockRate, 0);
    if (wall_khz <= 0) wall_khz = 100000;
    double ns_per_tick = 1e6 / (double)wall_khz;
    std::printf("META wall_khz=%d ns_per_tick=%.6f\n", wall_khz, ns_per_tick);

    for (int k = 0; k < 5; ++k) {
        if (only_kind >= 0 && k != only_kind) continue;
        AllocBuf buf;
        if (!alloc_buf(k, max_bytes, buf)) {
            std::fprintf(stderr, "alloc failed kind=%d\n", k);
            return 3;
        }
        std::printf("ALLOC kind=%d name=%s anon_huge_mb=%.1f max_mb=%zu\n",
                    k, names[k], buf.anon_huge_mb, max_bytes >> 20);
        for (int si = 0; si < n_spans; ++si) {
            int sm = spans_mb[si];
            if (only_span_mb > 0 && sm != only_span_mb) continue;
            size_t span_bytes = (size_t)sm << 20;
            if (span_bytes > max_bytes) continue;

            // Populate random 2 MiB-stride cycle directly in host or via compact H2D copy
            size_t nodes = span_bytes / stride;
            size_t stride_u64 = stride / sizeof(uint64_t);
            std::vector<size_t> perm(nodes);
            std::iota(perm.begin(), perm.end(), 0);
            std::mt19937_64 rng(0x51a71a5ULL ^ span_bytes);
            std::shuffle(perm.begin(), perm.end(), rng);
            if (k == 0) {
                for (size_t i = 0; i < nodes; ++i) {
                    uint64_t val = (uint64_t)(perm[(i + 1) % nodes] * stride_u64);
                    uint64_t * dst = static_cast<uint64_t *>(buf.ptr) + perm[i] * stride_u64;
                    (void)hipMemcpy(dst, &val, sizeof(uint64_t), hipMemcpyHostToDevice);
                }
            } else {
                uint64_t * p64 = static_cast<uint64_t *>(buf.ptr);
                for (size_t i = 0; i < nodes; ++i) {
                    p64[perm[i] * stride_u64] = (uint64_t)(perm[(i + 1) % nodes] * stride_u64);
                }
            }
            (void)hipDeviceSynchronize();

            int warmup = (int)(nodes * 4);
            if (warmup < 4096) warmup = 4096;
            int meas = (only_span_mb > 0) ? 200000 : 100000;
            int reps = (only_span_mb > 0) ? 1 : 3;
            std::vector<double> lats;
            for (int r = 0; r < reps; ++r) {
                k_tlb_chase<<<1, 1>>>(static_cast<const uint64_t *>(buf.ptr), d_out, warmup, meas);
                (void)hipDeviceSynchronize();
                uint64_t h_out[2] = {0, 0};
                (void)hipMemcpy(h_out, d_out, 16, hipMemcpyDeviceToHost);
                double lat_ns = ((double)h_out[1] * ns_per_tick) / (double)meas;
                lats.push_back(lat_ns);
            }
            std::sort(lats.begin(), lats.end());
            double med = lats[lats.size() / 2];
            std::printf("CHASE kind=%d name=%s span_mb=%d nodes=%zu lat_ns=%.2f\n",
                        k, names[k], sm, nodes, med);
        }
        free_buf(buf);
    }

    (void)hipFree(d_out);
    return 0;
}
"""


def run_pmc_chase(exe: Path, kind: int, span_mb: int) -> dict[str, float]:
    counters = [
        "GL2C_HIT",
        "GL2C_MISS",
        "GL2C_EA_RDREQ_128B",
        "GRBM_COUNT",
        "GRBM_UTCL2_BUSY",
        "GL1C_REQ",
        "GL1C_REQ_MISS",
        "TCP_REQ",
        "TCP_REQ_MISS",
    ]
    with tempfile.TemporaryDirectory() as td:
        cmd = [
            ROCPROF, "--pmc", *counters,
            "--output-format", "csv",
            "-d", td, "-o", "out",
            "--", str(exe), str(kind), str(span_mb),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, env=ENV, check=True)
        vals: dict[str, float] = defaultdict(float)
        for p in sorted(Path(td).rglob("*counter_collection.csv")):
            with p.open(encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    if "k_tlb_chase" in row.get("Kernel_Name", ""):
                        cname = row.get("Counter_Name", "")
                        if cname:
                            vals[cname] += float(row.get("Counter_Value", 0.0))
        gl2_tot = vals["GL2C_HIT"] + vals["GL2C_MISS"]
        gl1_tot = vals["GL1C_REQ"]
        tcp_tot = vals["TCP_REQ"]
        grbm = vals["GRBM_COUNT"]
        return {
            "gl2_hit": round(vals["GL2C_HIT"], 1),
            "gl2_miss": round(vals["GL2C_MISS"], 1),
            "gl2_hit_pct": round(100.0 * vals["GL2C_HIT"] / gl2_tot, 2) if gl2_tot > 0 else 0.0,
            "ea_rdreq_128b": round(vals["GL2C_EA_RDREQ_128B"], 1),
            "gl1_hit_pct": round(100.0 * (1.0 - vals["GL1C_REQ_MISS"] / gl1_tot), 2) if gl1_tot > 0 else 0.0,
            "tcp_hit_pct": round(100.0 * (1.0 - vals["TCP_REQ_MISS"] / tcp_tot), 2) if tcp_tot > 0 else 0.0,
            "utcl2_busy_pct": round(100.0 * vals["GRBM_UTCL2_BUSY"] / grbm, 2) if grbm > 0 else 0.0,
        }


def main() -> None:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "gtt_gap.hip"
        exe = Path(td) / "gtt_gap"
        src.write_text(SRC, encoding="utf-8")
        subprocess.run([HIPCC, "-O3", "--offload-arch=gfx1151", str(src), "-o", str(exe)], check=True, env=ENV)

        print("Running full 16 MiB .. 4 GiB 2 MiB-stride chase sweep across 5 allocators...")
        out = subprocess.run([str(exe)], check=True, capture_output=True, text=True, env=ENV).stdout
        print(out)

        alloc_meta: dict[str, dict[str, Any]] = {}
        spans: dict[str, dict[int, float]] = defaultdict(dict)
        for line in out.splitlines():
            parts = line.split()
            if not parts:
                continue
            kv = dict(p.split("=", 1) for p in parts[1:] if "=" in p)
            if parts[0] == "ALLOC":
                alloc_meta[kv["name"]] = {
                    "kind": int(kv["kind"]),
                    "anon_huge_mb": float(kv["anon_huge_mb"]),
                    "max_mb": int(kv["max_mb"]),
                }
            elif parts[0] == "CHASE":
                spans[kv["name"]][int(kv["span_mb"])] = float(kv["lat_ns"])

        pmc_checks: dict[str, dict[str, Any]] = {}
        for name, meta in alloc_meta.items():
            kind = meta["kind"]
            pmc_checks[name] = {}
            for sm in (16, 512, 2048, 4096):
                print(f"  PMC check: {name} @ {sm} MiB...")
                pmc_checks[name][str(sm)] = run_pmc_chase(exe, kind, sm)

    result = {
        "stride_mb": 2,
        "allocators": [
            {
                "name": name,
                "kind": alloc_meta[name]["kind"],
                "anon_huge_mb": alloc_meta[name]["anon_huge_mb"],
                "span_lat_ns": {str(sm): spans[name][sm] for sm in sorted(spans[name])},
                "pmc_16m": pmc_checks[name]["16"],
                "pmc_512m": pmc_checks[name]["512"],
                "pmc_2048m": pmc_checks[name]["2048"],
                "pmc_4096m": pmc_checks[name]["4096"],
            }
            for name in ["hipMalloc", "hipHostMalloc_Default", "hipHostMalloc_NonCoherent", "mmap_2M_THP_reg", "mmap_4K_reg"]
        ],
    }
    OUT_JSON.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_JSON}")


if __name__ == "__main__":
    main()
