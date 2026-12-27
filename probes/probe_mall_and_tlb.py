#!/usr/bin/env python3
"""Live-Silicon Strix Halo (gfx1151) MALL Cache-Policy & GPU TLB (UTCL1/UTCL2) Probes.

E1: Selective 32 MiB MALL Bypass, NT-Stores, GFX11 ISA cache flags (glc/slc/dlc), & CPU<->GPU MALL Sharing.
    - Primes 16 MiB hot buffer into 32 MiB MALL, runs 64 MiB interferer (11 arms + 16T CPU stream),
      then probes 16 MiB hot buffer BW + GL1C/GL2C/GCEA/GRBM PMCs to measure exact MALL retention!
    - Also dumps llvm-objdump ISA of __builtin_nontemporal_load/store on gfx1151.

E2: GPU TLB (UTCL1 / UTCL2) Geometry & 4 KiB vs 2 MiB GTT Page-Size Penalty.
    - E2a: Single-thread randomized pointer chase (data fits in GL2!) across VA spans 256 KiB .. 4 GiB
           at strides 4 KiB, 64 KiB, 2 MiB -> isolates pure UTCL1 / UTCL2 entry counts & page-walk ns!
    - E2b: 4-allocator comparison (hipMalloc 4 GiB GTT, hipHostMalloc, mmap 4K + hipHostRegister,
           mmap 2M THP + hipHostRegister) on BOTH pointer-chase latency AND 40-CU streaming / 720 KiB strided
           gather-write BW (quantize_mmq_q8_1 pattern!) with GRBM_UTCL2_BUSY + amd_iommu_0 counters.
"""
from __future__ import annotations

import csv
import ctypes
import ctypes.util
import glob
import json
import os
import re
import shutil
import statistics
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

OUT_JSON = Path(os.environ.get("ATLAS_OUT_DIR", "results")) / "mall_bypass_and_gpu_tlb.json"
HIPCC = "/opt/rocm/bin/hipcc"
ROCPROF = "/opt/rocm/bin/rocprofv3"
OBJDUMP = "/opt/rocm/llvm/bin/llvm-objdump"

ENV = os.environ.copy()
ENV.update({"HSA_ENABLE_COREDUMP": "0", "ROCR_VISIBLE_DEVICES": "0", "HIP_VISIBLE_DEVICES": "0"})

# ==============================================================================
# E1: MALL Bypass / NT-Store / CPU-Sharing HIP Benchmark
# ==============================================================================
E1_SRC = r"""
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>
#include <atomic>

static __device__ __forceinline__ float4 ld_nt_builtin(const float4 * p) {
    float4 v;
    v.x = __builtin_nontemporal_load(&p->x);
    v.y = __builtin_nontemporal_load(&p->y);
    v.z = __builtin_nontemporal_load(&p->z);
    v.w = __builtin_nontemporal_load(&p->w);
    return v;
}

static __device__ __forceinline__ void st_nt_builtin(float4 * p, float4 v) {
    __builtin_nontemporal_store(v.x, &p->x);
    __builtin_nontemporal_store(v.y, &p->y);
    __builtin_nontemporal_store(v.z, &p->z);
    __builtin_nontemporal_store(v.w, &p->w);
}

typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));

// Explicit GFX11 ISA cache-modifier loads/stores (glc, slc, dlc)
template <int FLAGS>
static __device__ __forceinline__ float4 ld_isa(const float4 * p) {
    u32x4 raw;
    uint64_t addr = reinterpret_cast<uint64_t>(p);
    if constexpr (FLAGS == 1) { // glc
        asm volatile("global_load_b128 %0, %1, off glc" : "=&v"(raw) : "v"(addr) : "memory");
    } else if constexpr (FLAGS == 2) { // slc
        asm volatile("global_load_b128 %0, %1, off slc" : "=&v"(raw) : "v"(addr) : "memory");
    } else if constexpr (FLAGS == 3) { // dlc
        asm volatile("global_load_b128 %0, %1, off dlc" : "=&v"(raw) : "v"(addr) : "memory");
    } else if constexpr (FLAGS == 4) { // glc slc
        asm volatile("global_load_b128 %0, %1, off glc slc" : "=&v"(raw) : "v"(addr) : "memory");
    } else if constexpr (FLAGS == 5) { // glc slc dlc
        asm volatile("global_load_b128 %0, %1, off glc slc dlc" : "=&v"(raw) : "v"(addr) : "memory");
    } else if constexpr (FLAGS == 6) { // slc dlc
        asm volatile("global_load_b128 %0, %1, off slc dlc" : "=&v"(raw) : "v"(addr) : "memory");
    } else {
        float4 tmp = *p;
        return tmp;
    }
    return make_float4(__uint_as_float(raw[0]), __uint_as_float(raw[1]), __uint_as_float(raw[2]), __uint_as_float(raw[3]));
}

template <int FLAGS>
static __device__ __forceinline__ void st_isa(float4 * p, float4 v) {
    u32x4 raw = {__float_as_uint(v.x), __float_as_uint(v.y), __float_as_uint(v.z), __float_as_uint(v.w)};
    uint64_t addr = reinterpret_cast<uint64_t>(p);
    if constexpr (FLAGS == 1) { // glc
        asm volatile("global_store_b128 %0, %1, off glc" :: "v"(addr), "v"(raw) : "memory");
    } else if constexpr (FLAGS == 2) { // slc
        asm volatile("global_store_b128 %0, %1, off slc" :: "v"(addr), "v"(raw) : "memory");
    } else if constexpr (FLAGS == 3) { // glc slc
        asm volatile("global_store_b128 %0, %1, off glc slc" :: "v"(addr), "v"(raw) : "memory");
    } else {
        *p = v;
    }
}

static __device__ __forceinline__ float wave_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off);
    return v;
}

__global__ void k_prime_hot(const float4 * __restrict__ src, float * __restrict__ out, size_t n4) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    float acc = 0.0f;
    for (int r = 0; r < 2; ++r) {
        for (size_t i = tid; i < n4; i += stride) {
            float4 v = src[i];
            acc += v.x + v.y + v.z + v.w;
        }
        asm volatile("" : "+v"(acc));
    }
    acc = wave_reduce_sum(acc);
    if ((threadIdx.x & 31) == 0) out[(blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5)] = acc;
}

// Single-pass probe of 16 MiB hot buffer (cached read): measures whether hot buffer stayed in 32 MiB MALL!
__global__ void k_probe_hot(const float4 * __restrict__ src, float * __restrict__ out, size_t n4) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    float acc = 0.0f;
    for (size_t i = tid; i < n4; i += stride) {
        float4 v = src[i];
        acc += (v.x + v.y) + (v.z + v.w);
    }
    acc = wave_reduce_sum(acc);
    if ((threadIdx.x & 31) == 0) out[(blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5)] = acc;
}

template <int MODE>
__global__ void k_inter_read(const float4 * __restrict__ src, float * __restrict__ out, size_t n4) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    float acc = 0.0f;
    for (size_t i = tid; i < n4; i += stride) {
        float4 v;
        if constexpr (MODE == 0) v = src[i];
        else if constexpr (MODE == 1) v = ld_nt_builtin(src + i);
        else v = ld_isa<MODE - 1>(src + i); // MODE 2..7 -> FLAGS 1..6
        acc += (v.x + v.y) + (v.z + v.w);
    }
    acc = wave_reduce_sum(acc);
    if ((threadIdx.x & 31) == 0) out[(blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5)] = acc;
}

template <int MODE>
__global__ void k_inter_write(float4 * __restrict__ dst, size_t n4) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    float4 v = make_float4(1.0f, 2.0f, 3.0f, 4.0f);
    for (size_t i = tid; i < n4; i += stride) {
        if constexpr (MODE == 0) dst[i] = v;
        else if constexpr (MODE == 1) st_nt_builtin(dst + i, v);
        else st_isa<MODE - 1>(dst + i, v); // MODE 2..4 -> FLAGS 1..3
    }
}

static void cpu_stream_128m(std::vector<uint64_t> & buf) {
    const int nthreads = 16;
    const size_t n = buf.size();
    std::atomic<uint64_t> sink{0};
    std::vector<std::thread> ts;
    for (int t = 0; t < nthreads; ++t) {
        ts.emplace_back([&, t]() {
            size_t lo = (n * t) / nthreads;
            size_t hi = (n * (t + 1)) / nthreads;
            uint64_t acc = 0;
            for (int rep = 0; rep < 2; ++rep) {
                for (size_t i = lo; i < hi; i += 8) acc += buf[i];
            }
            sink.fetch_add(acc, std::memory_order_relaxed);
        });
    }
    for (auto & th : ts) th.join();
    if (sink.load() == 0xdeadbeefULL) std::printf("x\n");
}

int main(int argc, char ** argv) {
    int arm = (argc > 1) ? atoi(argv[1]) : -1; // -1 = run all arms timed; >=0 = single arm (1 rep) for rocprofv3
    int reps = (argc > 2) ? atoi(argv[2]) : 5;
    const size_t hot_bytes = 16ULL * 1024 * 1024;
    const size_t int_bytes = 64ULL * 1024 * 1024;
    const size_t flush_bytes = 128ULL * 1024 * 1024;
    const size_t n_hot = hot_bytes / sizeof(float4);
    const size_t n_int = int_bytes / sizeof(float4);
    const size_t n_flush = flush_bytes / sizeof(float4);

    float4 * d_hot = nullptr;
    float4 * d_int = nullptr;
    float4 * d_flush = nullptr;
    float  * d_out = nullptr;
    if (hipMalloc(&d_hot, hot_bytes) != hipSuccess) return 2;
    if (hipMalloc(&d_int, int_bytes) != hipSuccess) return 2;
    if (hipMalloc(&d_flush, flush_bytes) != hipSuccess) return 2;
    if (hipMalloc(&d_out, 320 * 8 * sizeof(float)) != hipSuccess) return 2;
    (void)hipMemset(d_hot, 0x3f, hot_bytes);
    (void)hipMemset(d_int, 0x3f, int_bytes);
    (void)hipMemset(d_flush, 0x3f, flush_bytes);
    (void)hipDeviceSynchronize();

    std::vector<uint64_t> cpu_buf((128ULL * 1024 * 1024) / sizeof(uint64_t), 1ULL);

    hipEvent_t e0, e1, e2, e3;
    (void)hipEventCreate(&e0); (void)hipEventCreate(&e1);
    (void)hipEventCreate(&e2); (void)hipEventCreate(&e3);

    // Warmup GPU clocks
    k_inter_read<0><<<320, 256>>>(d_flush, d_out, n_flush);
    (void)hipDeviceSynchronize();

    const char * names[] = {
        "ARM0_NONE_MALL_HOT",
        "ARM1_READ_CACHED",
        "ARM2_READ_NT_BUILTIN",
        "ARM3_READ_ISA_GLC",
        "ARM4_READ_ISA_SLC",
        "ARM5_READ_ISA_DLC",
        "ARM6_READ_ISA_GLC_SLC",
        "ARM7_READ_ISA_GLC_SLC_DLC",
        "ARM8_READ_ISA_SLC_DLC",
        "ARM9_WRITE_CACHED",
        "ARM10_WRITE_NT_BUILTIN",
        "ARM11_WRITE_ISA_GLC",
        "ARM12_WRITE_ISA_SLC",
        "ARM13_WRITE_ISA_GLC_SLC",
        "ARM14_CPU_16T_STREAM_128M"
    };
    const int n_arms = sizeof(names) / sizeof(names[0]);

    auto run_one = [&](int a) {
        // 1) Flush MALL with a separate 128 MiB buffer (not d_int, so zero residual d_int lines stay in MALL),
        //    then prime 16 MiB d_hot into MALL
        k_inter_read<0><<<320, 256>>>(d_flush, d_out, n_flush);
        k_prime_hot<<<320, 256>>>(d_hot, d_out, n_hot);
        (void)hipDeviceSynchronize();

        // 2) Run interferer (timed)
        (void)hipEventRecord(e0);
        switch (a) {
            case 0: break;
            case 1: k_inter_read<0><<<320, 256>>>(d_int, d_out, n_int); break;
            case 2: k_inter_read<1><<<320, 256>>>(d_int, d_out, n_int); break;
            case 3: k_inter_read<2><<<320, 256>>>(d_int, d_out, n_int); break; // glc
            case 4: k_inter_read<3><<<320, 256>>>(d_int, d_out, n_int); break; // slc
            case 5: k_inter_read<4><<<320, 256>>>(d_int, d_out, n_int); break; // dlc
            case 6: k_inter_read<5><<<320, 256>>>(d_int, d_out, n_int); break; // glc slc
            case 7: k_inter_read<6><<<320, 256>>>(d_int, d_out, n_int); break; // glc slc dlc
            case 8: k_inter_read<7><<<320, 256>>>(d_int, d_out, n_int); break; // slc dlc
            case 9: k_inter_write<0><<<320, 256>>>(d_int, n_int); break;
            case 10: k_inter_write<1><<<320, 256>>>(d_int, n_int); break;
            case 11: k_inter_write<2><<<320, 256>>>(d_int, n_int); break; // glc
            case 12: k_inter_write<3><<<320, 256>>>(d_int, n_int); break; // slc
            case 13: k_inter_write<4><<<320, 256>>>(d_int, n_int); break; // glc slc
            case 14: cpu_stream_128m(cpu_buf); break;
        }
        (void)hipEventRecord(e1);
        (void)hipEventSynchronize(e1);
        float inter_ms = 0.0f;
        (void)hipEventElapsedTime(&inter_ms, e0, e1);

        // 3) Probe 16 MiB d_hot (single pass cached read -> fast if still in 32 MiB MALL, slow if evicted!)
        (void)hipEventRecord(e2);
        k_probe_hot<<<320, 256>>>(d_hot, d_out, n_hot);
        (void)hipEventRecord(e3);
        (void)hipEventSynchronize(e3);
        float probe_ms = 0.0f;
        (void)hipEventElapsedTime(&probe_ms, e2, e3);
        double inter_gbs = (a == 0 || a == 14 || inter_ms <= 0.0f) ? 0.0 : ((double)int_bytes / (inter_ms * 1e6));
        double probe_gbs = (double)hot_bytes / (probe_ms * 1e6);
        std::printf("E1 %d %s inter_ms=%.4f inter_gbs=%.2f probe_ms=%.4f probe_gbs=%.2f\n",
                    a, names[a], inter_ms, inter_gbs, probe_ms, probe_gbs);
    };

    if (arm >= 0 && arm < n_arms) {
        run_one(arm);
    } else {
        for (int a = 0; a < n_arms; ++a) {
            for (int r = 0; r < reps; ++r) run_one(a);
        }
    }

    (void)hipEventDestroy(e0); (void)hipEventDestroy(e1);
    (void)hipEventDestroy(e2); (void)hipEventDestroy(e3);
    (void)hipFree(d_hot); (void)hipFree(d_int); (void)hipFree(d_flush); (void)hipFree(d_out);
    return 0;
}
"""

# ==============================================================================
# E2: GPU TLB (UTCL1 / UTCL2) Geometry & 4K vs 2M GTT Allocator Benchmark
# ==============================================================================
E2_SRC = r"""
#include <hip/hip_runtime.h>
#include <sys/mman.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <numeric>
#include <algorithm>
#include <random>
#include <fstream>
#include <string>

// Serial 1-thread pointer chase: visits `steps` hops through uint64_t next-byte-offset array.
// With stride = 64 KiB or 2 MiB, data footprint stays <= 256 KiB (100% inside 2 MiB GL2!),
// so latency steps across VA span 256 KiB .. 4 GiB isolate pure GPU UTCL1 / UTCL2 TLB cliffs!
__global__ void k_tlb_chase(const uint64_t * __restrict__ base, uint64_t * __restrict__ out, int warmup_steps, int meas_steps) {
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

// 40-CU streaming read across 2 GiB buffer (tests real UTCL2 BW impact under full GPU memory parallelism)
__global__ void k_stream_2g(const float4 * __restrict__ src, float * __restrict__ out, size_t n4) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    float acc = 0.0f;
    for (size_t i = tid; i < n4; i += stride) {
        float4 v = src[i];
        acc += (v.x + v.y) + (v.z + v.w);
    }
    if (tid == 0) out[0] = acc;
}

// Strided uncoalesced scatter-write (each thread writes 16 B to a distinct 4 KiB page -> mixes 8x write-amp + UTCL2 misses)
__global__ void k_strided_scatter_720k(float4 * __restrict__ dst, size_t n_pages_4k) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    float4 v = make_float4(1.0f, 2.0f, 3.0f, 4.0f);
    for (int s = 0; s < 32; ++s) {
        size_t page = ((tid * 7ULL + (size_t)s * 180ULL) % n_pages_4k);
        size_t idx = page * 256ULL + (threadIdx.x & 255); // 256 float4 = 4 KiB
        dst[idx] = v;
    }
}

// Pure coalesced TLB scatter-write: each wave32 writes 32 contiguous float4s (512 B = 4 full cachelines)
// inside ONE 4 KiB page before jumping 720 KiB (180 pages) -> isolates UTCL2 translation overhead without sector waste.
__global__ void k_coalesced_tlb_scatter(float4 * __restrict__ dst, size_t n_pages_4k) {
    size_t wave_gid = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    size_t lane = threadIdx.x & 31;
    float4 v = make_float4(1.0f, 2.0f, 3.0f, 4.0f);
    for (int s = 0; s < 32; ++s) {
        size_t page = ((wave_gid * 7ULL + (size_t)s * 180ULL) % n_pages_4k);
        size_t idx = page * 256ULL + lane;
        dst[idx] = v;
    }
}

static size_t check_anon_hugepages_kb(void * ptr) {
    std::ifstream f("/proc/self/smaps");
    std::string line;
    uintptr_t target = reinterpret_cast<uintptr_t>(ptr);
    bool in_vma = false;
    while (std::getline(f, line)) {
        unsigned long lo = 0, hi = 0;
        char perm[8] = {};
        if (std::sscanf(line.c_str(), "%lx-%lx %7s", &lo, &hi, perm) == 3 && (perm[0] == 'r' || perm[0] == '-')) {
            in_vma = (target >= lo && target < hi);
        } else if (in_vma && line.rfind("AnonHugePages:", 0) == 0) {
            size_t kb = 0;
            std::sscanf(line.c_str(), "AnonHugePages: %zu kB", &kb);
            return kb;
        }
    }
    return 0;
}

static void build_chase(void * host_or_staging, size_t span_bytes, size_t stride_bytes, std::vector<uint64_t> & offsets_out) {
    size_t n_nodes = span_bytes / stride_bytes;
    if (n_nodes < 2) n_nodes = 2;
    std::vector<size_t> perm(n_nodes);
    std::iota(perm.begin(), perm.end(), 0);
    std::mt19937_64 rng(42);
    std::shuffle(perm.begin(), perm.end(), rng);
    offsets_out.assign(n_nodes, 0);
    for (size_t i = 0; i < n_nodes; ++i) {
        size_t cur = perm[i];
        size_t nxt = perm[(i + 1) % n_nodes];
        offsets_out[cur] = (nxt * stride_bytes) / sizeof(uint64_t);
    }
    (void)host_or_staging;
}

__global__ void k_write_chase_links(uint64_t * base, const uint64_t * links, size_t n_nodes, size_t stride_u64) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_nodes) {
        base[i * stride_u64] = links[i];
    }
}

int main(int argc, char ** argv) {
    int mode = (argc > 1) ? atoi(argv[1]) : 0; // 0 = E2a VA-span sweep on hipMalloc, 1 = E2b 4-allocator compare (2 GiB)
    int alloc_sel = (argc > 2) ? atoi(argv[2]) : -1; // for mode 1 under rocprofv3: select single allocator 0..3

    // Determine wall_clock64 tick rate (100 MHz on gfx1151 -> verify via hipDeviceAttributeWallClockRate)
    int wall_khz = 100000;
    (void)hipDeviceGetAttribute(&wall_khz, hipDeviceAttributeWallClockRate, 0);
    double ns_per_tick = 1e6 / (double)wall_khz;
    std::printf("META wall_clock_khz=%d ns_per_tick=%.4f\n", wall_khz, ns_per_tick);

    uint64_t * d_out = nullptr;
    float    * d_fout = nullptr;
    if (hipMalloc(&d_out, 320 * 8 * sizeof(float)) != hipSuccess) return 2;
    if (hipMalloc(&d_fout, 64) != hipSuccess) return 2;

    if (mode == 0) {
        // E2a: Allocate 4 GiB via hipMalloc (exceeds 2 GiB VRAM carveout -> GTT!)
        const size_t max_bytes = 4ULL * 1024 * 1024 * 1024;
        uint64_t * d_buf = nullptr;
        if (hipMalloc(&d_buf, max_bytes) != hipSuccess) {
            std::printf("ERR hipMalloc 4GiB failed\n");
            return 3;
        }
        (void)hipMemset(d_buf, 0, max_bytes);
        (void)hipDeviceSynchronize();

        // Sweep 3 strides: 4 KiB (up to 64 MiB), 64 KiB (up to 512 MiB), 2 MiB (up to 4 GiB)
        struct Case { size_t stride; size_t span_mb; };
        std::vector<Case> cases = {
            // 4 KiB stride (tests 4 KiB / 64 KiB PTE coalescing + UTCL1/UTCL2 entry counts!)
            {4096, 1}, {4096, 2}, {4096, 4}, {4096, 8}, {4096, 16}, {4096, 32}, {4096, 64},
            // 64 KiB stride (100% GL2-resident up to 1 GiB VA: 16384 * 128B = 2 MiB!)
            {65536, 4}, {65536, 16}, {65536, 32}, {65536, 64}, {65536, 128}, {65536, 256}, {65536, 512}, {65536, 1024},
            // 2 MiB stride (100% GL2-resident up to 4 GiB VA: 2048 * 128B = 256 KiB!)
            {2097152, 16}, {2097152, 64}, {2097152, 128}, {2097152, 256}, {2097152, 512}, {2097152, 1024}, {2097152, 2048}, {2097152, 4096},
        };
        uint64_t * d_links = nullptr;
        (void)hipMalloc(&d_links, 65536 * sizeof(uint64_t));

        for (auto & c : cases) {
            size_t span = c.span_mb * 1024ULL * 1024ULL;
            size_t n_nodes = span / c.stride;
            std::vector<uint64_t> links;
            build_chase(nullptr, span, c.stride, links);
            (void)hipMemcpy(d_links, links.data(), n_nodes * sizeof(uint64_t), hipMemcpyHostToDevice);
            k_write_chase_links<<<(n_nodes + 255) / 256, 256>>>(d_buf, d_links, n_nodes, c.stride / sizeof(uint64_t));
            (void)hipDeviceSynchronize();

            int warm = (int)std::min<size_t>(n_nodes * 2, 65536);
            int meas = 65536;
            k_tlb_chase<<<1, 1>>>(d_buf, d_out, warm, meas);
            (void)hipDeviceSynchronize();
            uint64_t h_out[2] = {0, 0};
            (void)hipMemcpy(h_out, d_out, 16, hipMemcpyDeviceToHost);
            double lat_ns = ((double)h_out[1] * ns_per_tick) / (double)meas;
            std::printf("E2A stride=%zu span_mb=%zu nodes=%zu data_kb=%.1f lat_ns=%.2f\n",
                        c.stride, c.span_mb, n_nodes, (double)n_nodes * 128.0 / 1024.0, lat_ns);
        }
        (void)hipFree(d_links);
        (void)hipFree(d_buf);
    } else {
        // E2b: Compare 4 allocators at 2 GiB VA span (guaranteed GTT!)
        //   0: hipMalloc(2 GiB)
        //   1: hipHostMalloc(2 GiB)
        //   2: mmap(2 GiB, MADV_NOHUGEPAGE) + hipHostRegister (forced 4 KiB pages)
        //   3: mmap(2 GiB, MADV_HUGEPAGE)   + hipHostRegister (forced 2 MiB THP)
        const size_t sz = 2ULL * 1024 * 1024 * 1024;
        const size_t n4 = sz / sizeof(float4);
        const size_t n_pages_4k = sz / 4096ULL;
        const char * anames[] = {"hipMalloc_2G", "hipHostMalloc_2G", "mmap_4K_reg_2G", "mmap_2M_THP_reg_2G"};

        uint64_t * d_links = nullptr;
        (void)hipMalloc(&d_links, 32768 * sizeof(uint64_t));
        std::vector<uint64_t> links_64k, links_2m;
        build_chase(nullptr, 512ULL * 1024 * 1024, 65536, links_64k);      // 8192 nodes across 512 MiB
        build_chase(nullptr, 2048ULL * 1024 * 1024, 2097152, links_2m);    // 1024 nodes across 2 GiB

        hipEvent_t e0, e1;
        (void)hipEventCreate(&e0); (void)hipEventCreate(&e1);

        int lo = (alloc_sel >= 0) ? alloc_sel : 0;
        int hi = (alloc_sel >= 0) ? (alloc_sel + 1) : 4;
        for (int a = lo; a < hi; ++a) {
            void * ptr = nullptr;
            size_t huge_kb = 0;
            if (a == 0) {
                if (hipMalloc(&ptr, sz) != hipSuccess) { std::printf("ERR alloc %d\n", a); continue; }
                (void)hipMemset(ptr, 0x3f, sz);
            } else if (a == 1) {
                if (hipHostMalloc(&ptr, sz, hipHostMallocDefault) != hipSuccess) { std::printf("ERR alloc %d\n", a); continue; }
                std::memset(ptr, 0x3f, sz);
                huge_kb = check_anon_hugepages_kb(ptr);
            } else {
                // Guarantee 2 MiB virtual alignment for THP promotion by over-mapping and trimming head/tail
                const size_t align2m = 2ULL * 1024 * 1024;
                void * raw = mmap(nullptr, sz + align2m, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                if (raw == MAP_FAILED) { std::printf("ERR mmap %d\n", a); continue; }
                uintptr_t raw_addr = reinterpret_cast<uintptr_t>(raw);
                uintptr_t aligned = (raw_addr + align2m - 1) & ~(align2m - 1);
                size_t head = aligned - raw_addr;
                size_t tail = (raw_addr + sz + align2m) - (aligned + sz);
                if (head > 0) munmap(raw, head);
                if (tail > 0) munmap(reinterpret_cast<void *>(aligned + sz), tail);
                ptr = reinterpret_cast<void *>(aligned);
                madvise(ptr, sz, (a == 2) ? MADV_NOHUGEPAGE : MADV_HUGEPAGE);
                // Fault all pages in!
                volatile char * cp = (volatile char *)ptr;
                for (size_t off = 0; off < sz; off += 4096) cp[off] = 1;
                huge_kb = check_anon_hugepages_kb(ptr);
                if (hipHostRegister(ptr, sz, hipHostRegisterDefault) != hipSuccess) {
                    std::printf("ERR hipHostRegister %d\n", a);
                    munmap(ptr, sz);
                    continue;
                }
            }
            (void)hipDeviceSynchronize();

            // 1) 40-CU streaming read of full 2 GiB (true median of 3)
            double s_gbs[3] = {0.0, 0.0, 0.0};
            for (int r = 0; r < 3; ++r) {
                (void)hipEventRecord(e0);
                k_stream_2g<<<320, 256>>>((const float4 *)ptr, d_fout, n4);
                (void)hipEventRecord(e1);
                (void)hipEventSynchronize(e1);
                float ms = 0.0f;
                (void)hipEventElapsedTime(&ms, e0, e1);
                s_gbs[r] = (double)sz / (ms * 1e6);
            }
            std::sort(s_gbs, s_gbs + 3);
            double stream_gbs = s_gbs[1];

            // 2a) Uncoalesced 720 KiB scatter-write (mixes sector waste + UTCL2)
            float scat_ms = 0.0f;
            for (int r = 0; r < 2; ++r) {
                (void)hipEventRecord(e0);
                k_strided_scatter_720k<<<1024, 256>>>((float4 *)ptr, n_pages_4k);
                (void)hipEventRecord(e1);
                (void)hipEventSynchronize(e1);
                (void)hipEventElapsedTime(&scat_ms, e0, e1);
            }
            // Total bytes written = 1024 * 256 * 32 * 16 B = 134,217,728 B (128 MiB)
            double scat_gbs = (134217728.0) / (scat_ms * 1e6);

            // 2b) Coalesced 512 B/wave TLB scatter-write (isolates UTCL2 without 16B/128B write-amp)
            float coal_ms = 0.0f;
            for (int r = 0; r < 2; ++r) {
                (void)hipEventRecord(e0);
                k_coalesced_tlb_scatter<<<1024, 256>>>((float4 *)ptr, n_pages_4k);
                (void)hipEventRecord(e1);
                (void)hipEventSynchronize(e1);
                (void)hipEventElapsedTime(&coal_ms, e0, e1);
            }
            double coal_gbs = (134217728.0) / (coal_ms * 1e6);

            // 3) 512 MiB 64 KiB-stride chase + 2 GiB 2 MiB-stride chase
            (void)hipMemcpy(d_links, links_64k.data(), links_64k.size() * sizeof(uint64_t), hipMemcpyHostToDevice);
            k_write_chase_links<<<(links_64k.size() + 255) / 256, 256>>>((uint64_t *)ptr, d_links, links_64k.size(), 65536 / 8);
            k_tlb_chase<<<1, 1>>>((const uint64_t *)ptr, d_out, 16384, 65536);
            (void)hipDeviceSynchronize();
            uint64_t h1[2] = {0, 0};
            (void)hipMemcpy(h1, d_out, 16, hipMemcpyDeviceToHost);
            double lat_512m_64k = ((double)h1[1] * ns_per_tick) / 65536.0;

            (void)hipMemcpy(d_links, links_2m.data(), links_2m.size() * sizeof(uint64_t), hipMemcpyHostToDevice);
            k_write_chase_links<<<(links_2m.size() + 255) / 256, 256>>>((uint64_t *)ptr, d_links, links_2m.size(), 2097152 / 8);
            k_tlb_chase<<<1, 1>>>((const uint64_t *)ptr, d_out, 4096, 65536);
            (void)hipDeviceSynchronize();
            uint64_t h2[2] = {0, 0};
            (void)hipMemcpy(h2, d_out, 16, hipMemcpyDeviceToHost);
            double lat_2g_2m = ((double)h2[1] * ns_per_tick) / 65536.0;

            std::printf("E2B %d %s anon_huge_mb=%.1f stream_2g_gbs=%.2f scatter_720k_gbs=%.2f scatter_ms=%.3f coal_scatter_gbs=%.2f lat_512m_64k_ns=%.2f lat_2g_2m_ns=%.2f\n",
                        a, anames[a], huge_kb / 1024.0, stream_gbs, scat_gbs, scat_ms, coal_gbs, lat_512m_64k, lat_2g_2m);

            if (a == 0) (void)hipFree(ptr);
            else if (a == 1) (void)hipHostFree(ptr);
            else { (void)hipHostUnregister(ptr); munmap(ptr, sz); }
        }
        (void)hipEventDestroy(e0); (void)hipEventDestroy(e1);
        (void)hipFree(d_links);
    }

    (void)hipFree(d_out); (void)hipFree(d_fout);
    return 0;
}
"""


def run_pmc_filtered(exe: Path, args: list[str], pmcs: list[str], kfilter: str, timeout: int = 90) -> list[dict[str, Any]]:
    with tempfile.TemporaryDirectory(prefix="p1_pmc_", dir="/tmp") as d:
        cmd = [ROCPROF, "--pmc", *pmcs, "--output-format", "csv", "-d", d, "-o", "out", "--", str(exe), *args]
        p = subprocess.run(cmd, env=ENV, capture_output=True, text=True, timeout=timeout)
        if p.returncode != 0:
            return []
        csvs = glob.glob(os.path.join(d, "**", "*counter_collection*.csv"), recursive=True)
        if not csvs:
            return []
        by_did: dict[int, dict[str, Any]] = {}
        with open(csvs[0]) as f:
            for r in csv.DictReader(f):
                kn = r["Kernel_Name"]
                if kfilter not in kn:
                    continue
                did = int(r["Dispatch_Id"])
                if did not in by_did:
                    by_did[did] = {
                        "did": did,
                        "kernel": kn,
                        "dur_us": (int(r["End_Timestamp"]) - int(r["Start_Timestamp"])) / 1e3,
                        "c": {},
                    }
                by_did[did]["c"][r["Counter_Name"]] = float(r["Counter_Value"])
        return [by_did[k] for k in sorted(by_did)]


def open_iommu_counters() -> list[tuple[str, int]]:
    pdir = Path("/sys/bus/event_source/devices/amd_iommu_0")
    if not pdir.exists():
        return []
    ptype = int((pdir / "type").read_text().strip())
    libc = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6", use_errno=True)

    class Attr(ctypes.Structure):
        _fields_ = [("type", ctypes.c_uint32), ("size", ctypes.c_uint32), ("config", ctypes.c_uint64)] + [(f"p{i}", ctypes.c_uint64) for i in range(14)]

    evs = [("mem_trans_total", 0x05), ("pte_hit", 0x06), ("pte_mis", 0x07), ("pt_read_tot", 0x0C), ("pass_untrans", 0x01)]
    out = []
    for nm, cfg in evs:
        a = Attr(type=ptype, size=128, config=cfg)
        fd = int(libc.syscall(298, ctypes.byref(a), -1, 0, -1, 8))
        if fd >= 0:
            out.append((nm, fd))
    return out


def read_iommu(fds: list[tuple[str, int]]) -> dict[str, int]:
    return {nm: int.from_bytes(os.read(fd, 8), "little") for nm, fd in fds}


def main() -> None:
    report: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="p1_bin_", dir="/tmp") as bdir:
        # ---- Build E1 ----
        e1_src = Path(bdir) / "e1_mall.hip.cpp"
        e1_bin = Path(bdir) / "e1_mall"
        e1_src.write_text(E1_SRC)
        cp = subprocess.run([HIPCC, "-O3", "--offload-arch=gfx1151", "-pthread", str(e1_src), "-o", str(e1_bin)], capture_output=True, text=True, timeout=60)
        assert cp.returncode == 0, f"E1 hipcc failed:\n{cp.stderr}"
        print("[BUILD] E1 MALL probe OK", flush=True)

        # Inspect compiled GFX1151 device ISA directly via --cuda-device-only -S
        e1_asm = Path(bdir) / "e1.s"
        subprocess.run([HIPCC, "-O3", "-S", "--cuda-device-only", "--offload-arch=gfx1151", str(e1_src), "-o", str(e1_asm)], capture_output=True, text=True, timeout=60)
        if e1_asm.exists():
            cur_fn = ""
            by_fn: dict[str, list[str]] = defaultdict(list)
            for ln in e1_asm.read_text().splitlines():
                s = ln.strip()
                m_fn = re.match(r"^(_Z\w+):", s)
                if m_fn:
                    cur_fn = m_fn.group(1)
                elif cur_fn and ("k_inter_read" in cur_fn or "k_inter_write" in cur_fn) and ("global_load" in s or "global_store" in s):
                    by_fn[cur_fn].append(s)
            report["e1_compiled_isa"] = dict(by_fn)
            print("\n=== E1 Compiled GFX1151 ISA (NT builtins vs ISA modifiers) ===", flush=True)
            for fn, ls in sorted(by_fn.items()):
                if "ILi0E" in fn or "ILi1E" in fn or "ILi3E" in fn:
                    print(f"  {fn[:70]} -> {ls[:2]}", flush=True)

        # Run E1 bare timing (N=5 per arm, all 15 arms)
        print("\n=== E1: 32 MiB MALL Retention & Bypass Sweep (16 MiB Hot + 64 MiB Interferer, N=5) ===", flush=True)
        p = subprocess.run([str(e1_bin), "-1", "5"], env=ENV, capture_output=True, text=True, timeout=90)
        assert p.returncode == 0, f"E1 run failed: {p.stderr}"
        arms_raw: dict[int, dict[str, Any]] = {}
        for ln in p.stdout.splitlines():
            m = re.match(r"E1\s+(\d+)\s+(\S+)\s+inter_ms=([0-9.]+)\s+inter_gbs=([0-9.]+)\s+probe_ms=([0-9.]+)\s+probe_gbs=([0-9.]+)", ln)
            if m:
                aid = int(m.group(1))
                d = arms_raw.setdefault(aid, {"arm": aid, "name": m.group(2), "inter_gbs": [], "probe_gbs": [], "inter_ms": [], "probe_ms": []})
                d["inter_ms"].append(float(m.group(3)))
                d["inter_gbs"].append(float(m.group(4)))
                d["probe_ms"].append(float(m.group(5)))
                d["probe_gbs"].append(float(m.group(6)))

        # Also collect HW PMCs on key arms (0, 1, 2, 4, 6, 7, 9, 10, 12, 14) for k_probe_hot!
        pmc_arms = [0, 1, 2, 4, 6, 7, 9, 10, 12, 14]
        e1_pmc_set = ["GL1C_REQ_MISS", "GL1C_GL2_REQ_READ_LATENCY", "GL2C_HIT", "GL2C_MISS", "GCEA_SARB_BUSY", "GRBM_COUNT", "GRBM_UTCL2_BUSY"]
        e1_pmc_set2 = ["GCEA_SARB_STALLED", "GL2C_EA_RDREQ_128B"]
        arm_pmcs: dict[int, dict[str, float]] = {}
        for aid in pmc_arms:
            d1 = run_pmc_filtered(e1_bin, [str(aid), "1"], e1_pmc_set, "k_probe_hot")
            d2 = run_pmc_filtered(e1_bin, [str(aid), "1"], e1_pmc_set2, "k_probe_hot")
            if d1:
                c = dict(d1[-1]["c"])
                if d2:
                    c.update(d2[-1]["c"])
                c["dur_us"] = d1[-1]["dur_us"]
                arm_pmcs[aid] = c

        # Compute retention score normalized to [ARM1_READ_CACHED (0%), ARM0_NONE (100%)]
        hot_ref = statistics.median(arms_raw[0]["probe_gbs"])
        cold_ref = statistics.median(arms_raw[1]["probe_gbs"])
        e1_summary = []
        print(f"  {'Arm':28s} | {'Inter GB/s':>10s} | {'HotProbe GB/s':>13s} | {'MALL Ret%':>9s} | {'GL1_Lat_ns':>10s} | {'EA_Stl/Bsy':>10s}", flush=True)
        print("  " + "-" * 96, flush=True)
        for aid in sorted(arms_raw):
            ar = arms_raw[aid]
            ig = statistics.median(ar["inter_gbs"])
            pg = statistics.median(ar["probe_gbs"])
            ret = 100.0 * (pg - cold_ref) / max(1.0, hot_ref - cold_ref)
            pm = arm_pmcs.get(aid, {})
            gl1_lat_ns = 0.0
            ea_sb = 0.0
            if pm:
                sclk = pm.get("GRBM_COUNT", 0.0) / max(1.0, pm.get("dur_us", 1.0))
                gl1_lat_cyc = pm.get("GL1C_GL2_REQ_READ_LATENCY", 0.0) / max(1.0, pm.get("GL1C_REQ_MISS", 1.0))
                gl1_lat_ns = gl1_lat_cyc / (sclk / 1000.0) if sclk > 100 else 0.0
                ea_sb = pm.get("GCEA_SARB_STALLED", 0.0) / max(1.0, pm.get("GCEA_SARB_BUSY", 1.0))
            row = {
                "arm": aid, "name": ar["name"],
                "inter_gbs_med": round(ig, 2),
                "probe_gbs_med": round(pg, 2),
                "probe_gbs_all": [round(x, 1) for x in ar["probe_gbs"]],
                "mall_retention_pct": round(ret, 1),
                "probe_gl1_lat_ns": round(gl1_lat_ns, 1) if pm else None,
                "probe_ea_stall_to_busy": round(ea_sb, 2) if pm else None,
            }
            e1_summary.append(row)
            lat_s = f"{gl1_lat_ns:10.1f}" if pm else f"{'—':>10s}"
            sb_s = f"{ea_sb:10.2f}" if pm else f"{'—':>10s}"
            print(f"  {ar['name']:28s} | {ig:10.1f} | {pg:13.1f} | {ret:8.1f}% | {lat_s} | {sb_s}", flush=True)
        report["e1_mall_bypass"] = {"hot_ref_gbs": round(hot_ref, 2), "cold_ref_gbs": round(cold_ref, 2), "arms": e1_summary}

        # ---- Build E2 ----
        e2_src = Path(bdir) / "e2_tlb.hip.cpp"
        e2_bin = Path(bdir) / "e2_tlb"
        e2_src.write_text(E2_SRC)
        cp2 = subprocess.run([HIPCC, "-O3", "--offload-arch=gfx1151", str(e2_src), "-o", str(e2_bin)], capture_output=True, text=True, timeout=60)
        assert cp2.returncode == 0, f"E2 hipcc failed:\n{cp2.stderr}"
        print("\n[BUILD] E2 GPU TLB probe OK", flush=True)

        # E2a: VA-span pointer chase across 4 KiB / 64 KiB / 2 MiB strides (up to 4 GiB hipMalloc GTT)
        print("\n=== E2a: GPU TLB (UTCL1 / UTCL2) Pointer-Chase Latency Sweep (hipMalloc 4 GiB) ===", flush=True)
        p2a = subprocess.run([str(e2_bin), "0"], env=ENV, capture_output=True, text=True, timeout=120)
        assert p2a.returncode == 0, f"E2a failed:\n{p2a.stderr}\n{p2a.stdout}"
        e2a_rows = []
        for ln in p2a.stdout.splitlines():
            if ln.startswith("META"):
                print(" ", ln, flush=True)
            m = re.match(r"E2A\s+stride=(\d+)\s+span_mb=(\d+)\s+nodes=(\d+)\s+data_kb=([0-9.]+)\s+lat_ns=([0-9.]+)", ln)
            if m:
                row = {
                    "stride_bytes": int(m.group(1)),
                    "span_mb": int(m.group(2)),
                    "nodes": int(m.group(3)),
                    "data_kb": float(m.group(4)),
                    "lat_ns": float(m.group(5)),
                }
                e2a_rows.append(row)
                print(f"  stride={row['stride_bytes']:7d} B | VA={row['span_mb']:4d} MiB | nodes={row['nodes']:5d} | data={row['data_kb']:6.1f} KiB | lat={row['lat_ns']:7.2f} ns", flush=True)
        report["e2a_tlb_sweep"] = e2a_rows

        # E2b: 4-Allocator comparison (2 GiB GTT) + GRBM_UTCL2_BUSY + amd_iommu_0!
        print("\n=== E2b: 4-Allocator 2 GiB GTT Comparison (hipMalloc vs hipHostMalloc vs mmap 4K vs mmap 2M THP) ===", flush=True)
        e2b_rows = []
        for aid in range(4):
            iom_fds = open_iommu_counters()
            i0 = read_iommu(iom_fds)
            p2b = subprocess.run([str(e2_bin), "1", str(aid)], env=ENV, capture_output=True, text=True, timeout=120)
            i1 = read_iommu(iom_fds)
            for _, fd in iom_fds:
                os.close(fd)
            iom_delta = {k: max(0, i1[k] - i0[k]) for k in i0}

            # Also get UTCL2% on k_stream_2g & k_strided_scatter_720k for this allocator!
            pmc_stream = run_pmc_filtered(e2_bin, ["1", str(aid)], ["GRBM_COUNT", "GRBM_UTCL2_BUSY", "CPC_UTCL1_STALL_ON_TRANSLATION"], "k_stream_2g", timeout=120)
            pmc_scat = run_pmc_filtered(e2_bin, ["1", str(aid)], ["GRBM_COUNT", "GRBM_UTCL2_BUSY", "CPC_UTCL1_STALL_ON_TRANSLATION"], "k_strided_scatter_720k", timeout=120)
            s_utcl2 = 100.0 * pmc_stream[-1]["c"].get("GRBM_UTCL2_BUSY", 0) / max(1.0, pmc_stream[-1]["c"].get("GRBM_COUNT", 1)) if pmc_stream else None
            sc_utcl2 = 100.0 * pmc_scat[-1]["c"].get("GRBM_UTCL2_BUSY", 0) / max(1.0, pmc_scat[-1]["c"].get("GRBM_COUNT", 1)) if pmc_scat else None

            for ln in p2b.stdout.splitlines():
                m = re.match(
                    r"E2B\s+(\d+)\s+(\S+)\s+anon_huge_mb=([0-9.]+)\s+stream_2g_gbs=([0-9.]+)\s+scatter_720k_gbs=([0-9.]+)\s+scatter_ms=([0-9.]+)\s+coal_scatter_gbs=([0-9.]+)\s+lat_512m_64k_ns=([0-9.]+)\s+lat_2g_2m_ns=([0-9.]+)",
                    ln,
                )
                if m:
                    huge_mb = float(m.group(3))
                    row = {
                        "alloc_id": int(m.group(1)),
                        "name": m.group(2),
                        "anon_huge_mb": huge_mb,
                        "thp_verified": huge_mb >= 1800.0,
                        "stream_2g_gbs": float(m.group(4)),
                        "scatter_720k_gbs": float(m.group(5)),
                        "scatter_ms": float(m.group(6)),
                        "coalesced_scatter_gbs": float(m.group(7)),
                        "lat_512m_64k_ns": float(m.group(8)),
                        "lat_2g_2m_ns": float(m.group(9)),
                        "stream_utcl2_pct": round(s_utcl2, 1) if s_utcl2 is not None else None,
                        "scatter_utcl2_pct": round(sc_utcl2, 1) if sc_utcl2 is not None else None,
                        "iommu_delta": iom_delta,
                    }
                    e2b_rows.append(row)
                    print(
                        f"  {row['name']:20s} | THP={row['anon_huge_mb']:6.1f}M | Stream={row['stream_2g_gbs']:6.1f} GB/s (UTCL2={row['stream_utcl2_pct']}%) | "
                        f"Uncoal={row['scatter_720k_gbs']:5.1f} / Coal={row['coalesced_scatter_gbs']:5.1f} GB/s | "
                        f"Chase512M={row['lat_512m_64k_ns']:6.1f}ns | Chase2G={row['lat_2g_2m_ns']:6.1f}ns | IOMMU_mis={iom_delta.get('pte_mis',0)}",
                        flush=True,
                    )
        report["e2b_allocators"] = e2b_rows

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2))
    print(f"\n[SAVED] {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
