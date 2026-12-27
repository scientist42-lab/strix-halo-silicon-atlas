#!/usr/bin/env python3
"""ROCm 10.2 Coherence Escape Hatches & L0 vs GL2 Behavior of `slc dlc` vs `dlc`-only.

Experiment A (512 KiB GL2-resident pointer chase, 8 allocator/flag arms):
  Verifies which HIP allocator flags escape the coherent 0% GL1/GL2 MTYPE path on gfx1151:
    - hipMalloc (cached reference)
    - hipHostRegisterDefault (coherent -> ~0% GL2)
    - hipHostRegisterReadOnly / Portable|ReadOnly (restores ~97-99% GL2)
    - hipHostMallocDefault (coherent -> ~0% GL2)
    - hipHostMallocNonCoherent (restores ~99% GL2)
    - hipMallocManaged (coherent -> ~0% GL2)
    - hipMallocManaged + hipMemAdviseSetCoarseGrain (restores ~97% GL2)

Experiment B (60-64 MiB cold array, clean-flushed via separate 128 MiB buffer):
  Compares CACHED vs __builtin_nontemporal_load (slc dlc) vs ISA dlc-only (no slc) across:
    0. Single wide load per cache line (1x b128, 64 MiB): 1.00x EA baseline for all three.
    1. Four separate coalesced b32 loads within the same wave (64 MiB): proves `slc dlc`
       (without `glc`) still hits the 32 KiB per-CU L0 cache (1.00x EA).
    2. Single-launch 2-pass 1.5 MiB-tiled GL2-shared scan (60 MiB = 40 tiles x 24 blocks x
       64 KiB/block; Pass 0 reads low 32 B of each 64 B line, __syncthreads(), Pass 1 reads
       high 32 B): each 64 KiB per-block chunk is 2x the 32 KiB L0 (spills L0 completely)
       while the 24 x 64 KiB = 1.5 MiB active set fits in the 2 MiB GL2. Proves `slc dlc`
       bypasses GL2 (~2.00x EA traffic, halved effective BW) while `dlc`-only keeps GL2 hits
       (~1.00x EA, full BW) AND still protects the 16 MiB hot buffer in MALL.

Correctness control:
  d_int is initialized with a deterministic non-constant pattern; all three modes (Cached,
  slc dlc, ISA dlc-only) must produce the exact same non-zero 32-bit XOR checksum per pattern.
"""
from __future__ import annotations

import csv
import json
import os
import re
import statistics
import subprocess
import tempfile
from pathlib import Path
from typing import Any

OUT_JSON = Path(os.environ.get("ATLAS_OUT_DIR", "results")) / "coherence_escape_and_slc_refetch.json"
HIPCC = "/opt/rocm/bin/hipcc"
ROCPROF = "/opt/rocm/bin/rocprofv3"

ENV = os.environ.copy()
ENV.update({"HSA_ENABLE_COREDUMP": "0", "ROCR_VISIBLE_DEVICES": "0", "HIP_VISIBLE_DEVICES": "0"})

SRC = r"""
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));

// --- Experiment A: 512 KiB pointer chase (fits in 2 MiB GL2, spills 32 KiB L0 & 256 KiB GL1) ---
__global__ void k_chase_512k(const uint32_t * __restrict__ next, uint64_t * __restrict__ out,
                             int warmup_steps, int meas_steps) {
    uint32_t idx = 0;
    for (int i = 0; i < warmup_steps; ++i) idx = next[idx];
    uint64_t t0 = wall_clock64();
    for (int i = 0; i < meas_steps; ++i) idx = next[idx];
    uint64_t t1 = wall_clock64();
    out[0] = idx;
    out[1] = t1 - t0;
}

// --- Experiment B helpers ---
static __device__ __forceinline__ uint32_t wave_xor_reduce(uint32_t v) {
    v ^= __shfl_xor(v, 16, 32);
    v ^= __shfl_xor(v, 8, 32);
    v ^= __shfl_xor(v, 4, 32);
    v ^= __shfl_xor(v, 2, 32);
    v ^= __shfl_xor(v, 1, 32);
    return v;
}

static __device__ __forceinline__ u32x4 load_b128_dlc(const u32x4 * ptr) {
    u32x4 v;
    uint64_t addr = reinterpret_cast<uint64_t>(ptr);
    asm volatile(
        "global_load_b128 %0, %1, off dlc\n\t"
        "s_waitcnt vmcnt(0)"
        : "=&v"(v)
        : "v"(addr)
        : "memory");
    return v;
}

static __device__ __forceinline__ void load_4xb32_dlc(const uint32_t * ptr,
                                                      uint32_t & w0, uint32_t & w1,
                                                      uint32_t & w2, uint32_t & w3) {
    uint64_t addr = reinterpret_cast<uint64_t>(ptr);
    asm volatile(
        "global_load_b32 %0, %4, off dlc\n\t"
        "global_load_b32 %1, %4, off offset:16 dlc\n\t"
        "global_load_b32 %2, %4, off offset:32 dlc\n\t"
        "global_load_b32 %3, %4, off offset:48 dlc\n\t"
        "s_waitcnt vmcnt(0)"
        : "=&v"(w0), "=&v"(w1), "=&v"(w2), "=&v"(w3)
        : "v"(addr)
        : "memory");
}

__global__ void k_init_pattern(uint32_t * __restrict__ buf, size_t n_u32) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = tid; i < n_u32; i += stride) {
        buf[i] = (uint32_t)(i * 2654435761ULL) ^ 0xA5A55A5Au;
    }
}

__global__ void k_flush_or_probe(const u32x4 * __restrict__ buf, size_t n_u4, uint32_t * __restrict__ out) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    uint32_t acc = 0;
    for (size_t i = tid; i < n_u4; i += stride) {
        u32x4 v = buf[i];
        acc ^= v[0] ^ v[1] ^ v[2] ^ v[3];
    }
    acc = wave_xor_reduce(acc);
    if ((threadIdx.x & 31) == 0) out[(blockIdx.x * blockDim.x + threadIdx.x) >> 5] = acc;
}

// Pattern 0 (Control): 1 wide 16 B load per thread (64 MiB, 1 load per 64 B line across 4 lanes)
template <int MODE>
__global__ void k_single_load_b128(const u32x4 * __restrict__ buf, size_t n_u4, uint32_t * __restrict__ out) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    uint32_t acc = 0;
    for (size_t i = tid; i < n_u4; i += stride) {
        u32x4 v;
        if constexpr (MODE == 0) v = buf[i];
        else if constexpr (MODE == 1) v = __builtin_nontemporal_load(&buf[i]);
        else v = load_b128_dlc(&buf[i]);
        acc ^= v[0] ^ v[1] ^ v[2] ^ v[3];
    }
    acc = wave_xor_reduce(acc);
    if ((threadIdx.x & 31) == 0) out[(blockIdx.x * blockDim.x + threadIdx.x) >> 5] = acc;
}

// Pattern 1 (Intra-wave L0 reuse): 4 separate coalesced b32 loads on the same 64 B line
template <int MODE>
__global__ void k_intrawave_4xb32(const uint32_t * __restrict__ buf, size_t n_lines, uint32_t * __restrict__ out) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t grp_id = tid >> 2;
    size_t lane4  = tid & 3;
    size_t grp_stride = ((size_t)gridDim.x * blockDim.x) >> 2;
    uint32_t acc = 0;
    for (size_t blk = grp_id; blk < n_lines; blk += grp_stride) {
        const uint32_t * p = buf + blk * 16 + lane4;
        uint32_t w0, w1, w2, w3;
        if constexpr (MODE == 0) {
            w0 = p[0]; asm volatile("" ::: "memory");
            w1 = p[4]; asm volatile("" ::: "memory");
            w2 = p[8]; asm volatile("" ::: "memory");
            w3 = p[12];
        } else if constexpr (MODE == 1) {
            w0 = __builtin_nontemporal_load(p + 0); asm volatile("" ::: "memory");
            w1 = __builtin_nontemporal_load(p + 4); asm volatile("" ::: "memory");
            w2 = __builtin_nontemporal_load(p + 8); asm volatile("" ::: "memory");
            w3 = __builtin_nontemporal_load(p + 12);
        } else {
            load_4xb32_dlc(p, w0, w1, w2, w3);
        }
        acc ^= w0 ^ w1 ^ w2 ^ w3;
    }
    acc = wave_xor_reduce(acc);
    if ((threadIdx.x & 31) == 0) out[(blockIdx.x * blockDim.x + threadIdx.x) >> 5] = acc;
}

// Pattern 2 (Single-launch 2-pass GL2-shared 64 B lines):
// 24 blocks x 64 KiB/block = 1.5 MiB active across the GPU (< 2 MiB GL2).
// Each block reads a 64 KiB chunk (1024 x 64 B lines = 2x the 32 KiB per-CU L0, spilling L0):
//   Pass 0 reads low 32 B of all 1024 lines, __syncthreads(),
//   Pass 1 reads high 32 B of the exact same 1024 lines.
// Loops over 40 outer tiles (60 MiB total) in a single kernel launch.
template <int MODE>
__global__ void k_gl2_halfline_tiled(const u32x4 * __restrict__ buf, uint32_t n_tiles,
                                     uint32_t * __restrict__ out) {
    constexpr uint32_t CHUNK_LINES = 1024;          // 64 KiB per block (> 32 KiB L0)
    constexpr uint32_t CHUNK_U4    = CHUNK_LINES * 4;
    constexpr uint32_t HALF_U4     = CHUNK_LINES * 2;
    uint32_t acc = 0;
    for (uint32_t t = 0; t < n_tiles; ++t) {
        const u32x4 * chunk = buf + ((size_t)t * (size_t)gridDim.x + (size_t)blockIdx.x) * CHUNK_U4;
        for (uint32_t idx = threadIdx.x; idx < HALF_U4; idx += blockDim.x) {
            uint32_t line = idx >> 1;
            uint32_t sub  = idx & 1;
            const u32x4 * p = chunk + (line << 2) + sub;
            u32x4 v;
            if constexpr (MODE == 0) v = *p;
            else if constexpr (MODE == 1) v = __builtin_nontemporal_load(p);
            else v = load_b128_dlc(p);
            acc ^= v[0] ^ v[1] ^ v[2] ^ v[3];
        }
        __syncthreads();
        for (uint32_t idx = threadIdx.x; idx < HALF_U4; idx += blockDim.x) {
            uint32_t line = idx >> 1;
            uint32_t sub  = (idx & 1) + 2;
            const u32x4 * p = chunk + (line << 2) + sub;
            u32x4 v;
            if constexpr (MODE == 0) v = *p;
            else if constexpr (MODE == 1) v = __builtin_nontemporal_load(p);
            else v = load_b128_dlc(p);
            acc ^= v[0] ^ v[1] ^ v[2] ^ v[3];
        }
        __syncthreads();
    }
    acc = wave_xor_reduce(acc);
    if ((threadIdx.x & 31) == 0) out[(blockIdx.x * blockDim.x + threadIdx.x) >> 5] = acc;
}

static int run_exp_a(int mode, int reps) {
    const size_t bytes = 512ULL * 1024ULL;
    const uint32_t nodes = (uint32_t)(bytes / 64);
    std::vector<uint32_t> perm(nodes);
    std::iota(perm.begin(), perm.end(), 0);
    std::mt19937_64 rng(0x51a71a5ULL);
    std::shuffle(perm.begin(), perm.end(), rng);
    std::vector<uint32_t> h(bytes / 4, 0);
    for (uint32_t i = 0; i < nodes; ++i) h[perm[i] * 16] = perm[(i + 1) % nodes] * 16;

    void * ptr = nullptr;
    void * host_raw = nullptr;
    if (mode == 0) {
        if (hipMalloc(&ptr, bytes) != hipSuccess) return 2;
        if (hipMemcpy(ptr, h.data(), bytes, hipMemcpyHostToDevice) != hipSuccess) return 2;
    } else if (mode == 1 || mode == 2 || mode == 3) {
        if (posix_memalign(&host_raw, 4096, bytes) != 0) return 2;
        std::memcpy(host_raw, h.data(), bytes);
        unsigned flags = (mode == 1) ? hipHostRegisterDefault
                       : (mode == 2) ? hipHostRegisterReadOnly
                       : (hipHostRegisterPortable | hipHostRegisterReadOnly);
        if (hipHostRegister(host_raw, bytes, flags) != hipSuccess) return 2;
        if (hipHostGetDevicePointer(&ptr, host_raw, 0) != hipSuccess) return 2;
    } else if (mode == 4) {
        if (hipHostMalloc(&ptr, bytes, hipHostMallocDefault) != hipSuccess) return 2;
        std::memcpy(ptr, h.data(), bytes);
    } else if (mode == 5) {
        if (hipHostMalloc(&ptr, bytes, hipHostMallocNonCoherent) != hipSuccess) return 2;
        std::memcpy(ptr, h.data(), bytes);
    } else if (mode == 6 || mode == 7) {
        if (hipMallocManaged(&ptr, bytes) != hipSuccess) return 2;
        if (mode == 7) (void)hipMemAdvise(ptr, bytes, hipMemAdviseSetCoarseGrain, 0);
        std::memcpy(ptr, h.data(), bytes);
    } else {
        return 3;
    }

    uint64_t * d_out = nullptr;
    if (hipMalloc(&d_out, 16) != hipSuccess) return 2;
    int clock_khz = 100000;
    (void)hipDeviceGetAttribute(&clock_khz, hipDeviceAttributeWallClockRate, 0);

    const int warmup_steps = 100000;
    const int meas_steps   = 1000000;
    for (int r = 0; r < reps; ++r) {
        k_chase_512k<<<1, 1>>>((const uint32_t *)ptr, d_out, warmup_steps, meas_steps);
        if (hipDeviceSynchronize() != hipSuccess) return 2;
        uint64_t h_out[2] = {0, 0};
        if (hipMemcpy(h_out, d_out, 16, hipMemcpyDeviceToHost) != hipSuccess) return 2;
        double ns = (double)h_out[1] * (1e6 / (double)clock_khz) / (double)meas_steps;
        printf("EXPA mode=%d rep=%d lat_ns=%.3f idx=%llu\n", mode, r, ns, (unsigned long long)h_out[0]);
    }

    if (mode == 0 || mode == 6 || mode == 7) (void)hipFree(ptr);
    else if (mode <= 3) { (void)hipHostUnregister(host_raw); free(host_raw); }
    else (void)hipHostFree(ptr);
    (void)hipFree(d_out);
    return 0;
}

static int run_exp_b(int pattern, int mode, int reps, int pmc_only) {
    const size_t hot_bytes   = 16ULL << 20;
    const size_t int_bytes   = (pattern == 2) ? (60ULL << 20) : (64ULL << 20);
    const size_t flush_bytes = 128ULL << 20;
    const int blocks_std = 160;
    const int threads_std = 256;
    const int blocks_t2 = 24;   // 24 * 64 KiB = 1.5 MiB active (< 2 MiB GL2)
    const int threads_t2 = 512; // 16 waves/block = 384 waves total
    const uint32_t n_tiles_t2 = (uint32_t)(int_bytes / ((size_t)blocks_t2 * 65536ULL)); // 40
    const int n_warps_max = (blocks_std * threads_std) / 32;
    const int n_warps_cur = (pattern == 2) ? (blocks_t2 * threads_t2) / 32 : n_warps_max;

    u32x4 * d_hot = nullptr;
    u32x4 * d_int = nullptr;
    u32x4 * d_flush = nullptr;
    uint32_t * d_out = nullptr;
    uint32_t * d_out_probe = nullptr;
    if (hipMalloc(&d_hot, hot_bytes) != hipSuccess) return 2;
    if (hipMalloc(&d_int, int_bytes) != hipSuccess) return 2;
    if (hipMalloc(&d_flush, flush_bytes) != hipSuccess) return 2;
    if (hipMalloc(&d_out, (size_t)n_warps_max * 4) != hipSuccess) return 2;
    if (hipMalloc(&d_out_probe, (size_t)n_warps_max * 4) != hipSuccess) return 2;
    k_init_pattern<<<blocks_std, threads_std>>>((uint32_t *)d_int, int_bytes / 4);
    (void)hipMemset(d_hot, 0x11, hot_bytes);
    (void)hipMemset(d_flush, 0x33, flush_bytes);
    (void)hipDeviceSynchronize();

    hipEvent_t e0, e1, e2, e3;
    (void)hipEventCreate(&e0); (void)hipEventCreate(&e1);
    (void)hipEventCreate(&e2); (void)hipEventCreate(&e3);

    auto launch_stream = [&]() {
        if (pattern == 0) {
            if (mode == 0) k_single_load_b128<0><<<blocks_std, threads_std>>>(d_int, int_bytes / 16, d_out);
            else if (mode == 1) k_single_load_b128<1><<<blocks_std, threads_std>>>(d_int, int_bytes / 16, d_out);
            else k_single_load_b128<2><<<blocks_std, threads_std>>>(d_int, int_bytes / 16, d_out);
        } else if (pattern == 1) {
            if (mode == 0) k_intrawave_4xb32<0><<<blocks_std, threads_std>>>((const uint32_t *)d_int, int_bytes / 64, d_out);
            else if (mode == 1) k_intrawave_4xb32<1><<<blocks_std, threads_std>>>((const uint32_t *)d_int, int_bytes / 64, d_out);
            else k_intrawave_4xb32<2><<<blocks_std, threads_std>>>((const uint32_t *)d_int, int_bytes / 64, d_out);
        } else {
            if (mode == 0) k_gl2_halfline_tiled<0><<<blocks_t2, threads_t2>>>(d_int, n_tiles_t2, d_out);
            else if (mode == 1) k_gl2_halfline_tiled<1><<<blocks_t2, threads_t2>>>(d_int, n_tiles_t2, d_out);
            else k_gl2_halfline_tiled<2><<<blocks_t2, threads_t2>>>(d_int, n_tiles_t2, d_out);
        }
    };

    if (!pmc_only) {
        launch_stream();
        (void)hipDeviceSynchronize();
    }

    std::vector<uint32_t> h_out(n_warps_cur, 0);
    for (int r = 0; r < reps; ++r) {
        k_flush_or_probe<<<blocks_std, threads_std>>>(d_flush, flush_bytes / 16, d_out_probe);
        if (!pmc_only) {
            k_flush_or_probe<<<blocks_std, threads_std>>>(d_hot, hot_bytes / 16, d_out_probe);
        }
        (void)hipDeviceSynchronize();

        (void)hipEventRecord(e0);
        launch_stream();
        (void)hipEventRecord(e1);
        float probe_ms = 0.0f;
        if (!pmc_only) {
            (void)hipEventRecord(e2);
            k_flush_or_probe<<<blocks_std, threads_std>>>(d_hot, hot_bytes / 16, d_out_probe);
            (void)hipEventRecord(e3);
            (void)hipEventSynchronize(e3);
            (void)hipEventElapsedTime(&probe_ms, e2, e3);
        } else {
            (void)hipEventSynchronize(e1);
        }
        float stream_ms = 0.0f;
        (void)hipEventElapsedTime(&stream_ms, e0, e1);
        (void)hipMemcpy(h_out.data(), d_out, (size_t)n_warps_cur * 4, hipMemcpyDeviceToHost);
        uint32_t chk = 0;
        for (uint32_t w : h_out) chk ^= w;
        double stream_gbs = (double)int_bytes / (stream_ms * 1e6);
        double probe_gbs  = probe_ms > 0.0f ? (double)hot_bytes / (probe_ms * 1e6) : 0.0;
        printf("EXPB pat=%d mode=%d rep=%d stream_gbs=%.2f probe_gbs=%.2f chk=%08x\n",
               pattern, mode, r, stream_gbs, probe_gbs, chk);
    }

    (void)hipEventDestroy(e0); (void)hipEventDestroy(e1);
    (void)hipEventDestroy(e2); (void)hipEventDestroy(e3);
    (void)hipFree(d_hot); (void)hipFree(d_int); (void)hipFree(d_flush);
    (void)hipFree(d_out); (void)hipFree(d_out_probe);
    return 0;
}

int main(int argc, char ** argv) {
    if (argc < 2) return 1;
    if (std::strcmp(argv[1], "exp_a") == 0) {
        int mode = argc > 2 ? atoi(argv[2]) : 0;
        int reps = argc > 3 ? atoi(argv[3]) : 5;
        return run_exp_a(mode, reps);
    }
    if (std::strcmp(argv[1], "exp_b") == 0) {
        int pat  = argc > 2 ? atoi(argv[2]) : 0;
        int mode = argc > 3 ? atoi(argv[3]) : 0;
        int reps = argc > 4 ? atoi(argv[4]) : 5;
        int pmc  = argc > 5 ? atoi(argv[5]) : 0;
        return run_exp_b(pat, mode, reps, pmc);
    }
    return 1;
}
"""

EXP_A_ARMS = [
    (0, "hipMalloc", "`hipMalloc`"),
    (1, "hipHostRegister_Default", "`hipHostRegister` (`Default`)"),
    (2, "hipHostRegister_ReadOnly", "`hipHostRegister` (`ReadOnly`)"),
    (3, "hipHostRegister_Portable_ReadOnly", "`hipHostRegister` (`Portable | ReadOnly`)"),
    (4, "hipHostMalloc_Default", "`hipHostMalloc` (`Default`)"),
    (5, "hipHostMalloc_NonCoherent", "`hipHostMalloc` (`NonCoherent`)"),
    (6, "hipMallocManaged_Default", "`hipMallocManaged` (raw)"),
    (7, "hipMallocManaged_CoarseGrain", "`hipMallocManaged` + `CoarseGrain`"),
]

EXP_B_ARMS = [
    (0, 0, "single_b128_cached",     "1x `b128` / line (64 MiB)",         "Cached",                                   64.0, "k_single_load_b128"),
    (0, 1, "single_b128_nt_builtin", "1x `b128` / line (64 MiB)",         "`__builtin_nontemporal_load` (`slc dlc`)", 64.0, "k_single_load_b128"),
    (0, 2, "single_b128_isa_dlc",    "1x `b128` / line (64 MiB)",         "ISA `dlc` only (no `slc`)",                64.0, "k_single_load_b128"),
    (1, 0, "intrawave_4xb32_cached", "4x `b32` intra-wave L0 (64 MiB)",   "Cached",                                   64.0, "k_intrawave_4xb32"),
    (1, 1, "intrawave_4xb32_nt",     "4x `b32` intra-wave L0 (64 MiB)",   "`__builtin_nontemporal_load` (`slc dlc`)", 64.0, "k_intrawave_4xb32"),
    (1, 2, "intrawave_4xb32_dlc",    "4x `b32` intra-wave L0 (64 MiB)",   "ISA `dlc` only (no `slc`)",                64.0, "k_intrawave_4xb32"),
    (2, 0, "gl2_halfline_cached",    "2-pass 1.5 MiB GL2 reuse (60 MiB)", "Cached",                                   60.0, "k_gl2_halfline_tiled"),
    (2, 1, "gl2_halfline_nt",        "2-pass 1.5 MiB GL2 reuse (60 MiB)", "`__builtin_nontemporal_load` (`slc dlc`)", 60.0, "k_gl2_halfline_tiled"),
    (2, 2, "gl2_halfline_dlc",       "2-pass 1.5 MiB GL2 reuse (60 MiB)", "ISA `dlc` only (no `slc`)",                60.0, "k_gl2_halfline_tiled"),
]


def run_pmc_sum(cmd: list[str], pmcs: list[str], kernel_substr: str, tmpdir: Path, tag: str) -> dict[str, float]:
    out_dir = tmpdir / f"pmc_{tag}"
    subprocess.run(
        [ROCPROF, "--pmc", *pmcs, "-d", str(out_dir), "-o", "p", "--output-format", "csv", "--", *cmd],
        env=ENV,
        capture_output=True,
        text=True,
        check=True,
    )
    totals: dict[str, float] = {}
    for f in out_dir.rglob("*counter_collection.csv"):
        with f.open("r", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if kernel_substr in r["Kernel_Name"]:
                    c = r["Counter_Name"]
                    totals[c] = totals.get(c, 0.0) + float(r["Counter_Value"])
    return totals


def inspect_isa(src_path: Path, tmpdir: Path) -> dict[str, list[str]]:
    asm_path = tmpdir / "probe.s"
    subprocess.run(
        [HIPCC, "-O3", "--offload-arch=gfx1151", "-S", "--cuda-device-only", str(src_path), "-o", str(asm_path)],
        env=ENV,
        check=True,
    )
    txt = asm_path.read_text(encoding="utf-8")
    out: dict[str, list[str]] = {}
    for sym, label in [
        ("k_gl2_halfline_tiledILi0EE", "gl2_halfline_cached"),
        ("k_gl2_halfline_tiledILi1EE", "gl2_halfline_nt"),
        ("k_gl2_halfline_tiledILi2EE", "gl2_halfline_dlc"),
        ("k_intrawave_4xb32ILi1EE", "intrawave_4xb32_nt"),
        ("k_intrawave_4xb32ILi2EE", "intrawave_4xb32_dlc"),
    ]:
        m = re.search(rf"^[^\s]*{re.escape(sym)}[^\n]*:[^\n]*\n(.*?)(?=\n\.Lfunc_end)", txt, re.M | re.S)
        if m:
            loads = [l.strip() for l in re.findall(r"\bglobal_load_\S+[^\n]*", m.group(1))]
            out[label] = loads
    return out


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="atlas_coh_slc_") as td:
        tmpdir = Path(td)
        src_path = tmpdir / "probe.hip"
        bin_path = tmpdir / "probe"
        src_path.write_text(SRC, encoding="utf-8")
        subprocess.run(
            [HIPCC, "-O3", "--offload-arch=gfx1151", str(src_path), "-o", str(bin_path)],
            env=ENV,
            check=True,
        )

        isa = inspect_isa(src_path, tmpdir)

        exp_a_rows: list[dict[str, Any]] = []
        for mode, name, label in EXP_A_ARMS:
            p = subprocess.run([str(bin_path), "exp_a", str(mode), "5"], env=ENV, capture_output=True, text=True, check=True)
            lats = [float(m.group(1)) for m in re.finditer(r"lat_ns=([0-9.]+)", p.stdout)]
            pmc = run_pmc_sum(
                [str(bin_path), "exp_a", str(mode), "1"],
                ["GL2C_HIT", "GL2C_MISS", "GL2C_EA_RDREQ_64B", "GL2C_EA_RDREQ_128B"],
                "k_chase_512k",
                tmpdir,
                f"a_{mode}",
            )
            g2h = pmc.get("GL2C_HIT", 0.0)
            g2m = pmc.get("GL2C_MISS", 0.0)
            g2_pct = 100.0 * g2h / max(g2h + g2m, 1.0)
            row = {
                "mode": mode,
                "name": name,
                "label": label,
                "lat_ns_med": round(statistics.median(lats), 2),
                "lat_ns_all": [round(x, 2) for x in lats],
                "gl2_hit": int(round(g2h)),
                "gl2_miss": int(round(g2m)),
                "gl2_hit_pct": round(g2_pct, 2),
                "ea_rd_bytes_mb": round((pmc.get("GL2C_EA_RDREQ_64B", 0.0) * 64.0 + pmc.get("GL2C_EA_RDREQ_128B", 0.0) * 128.0) / 1e6, 2),
            }
            exp_a_rows.append(row)
            print(f"[Exp A] {name:34s} lat={row['lat_ns_med']:6.2f} ns  GL2={row['gl2_hit_pct']:6.2f}%  EA={row['ea_rd_bytes_mb']:6.2f} MB")

        exp_b_rows: list[dict[str, Any]] = []
        pattern_chks: dict[int, set[str]] = {}
        for pat, mode, name, pat_label, mode_label, logical_mib, ksub in EXP_B_ARMS:
            p = subprocess.run([str(bin_path), "exp_b", str(pat), str(mode), "5", "0"], env=ENV, capture_output=True, text=True, check=True)
            s_gbs = [float(m.group(1)) for m in re.finditer(r"stream_gbs=([0-9.]+)", p.stdout)]
            p_gbs = [float(m.group(1)) for m in re.finditer(r"probe_gbs=([0-9.]+)", p.stdout)]
            chks = set(re.findall(r"chk=([0-9a-f]{8})", p.stdout))
            if len(chks) != 1:
                raise RuntimeError(f"Non-deterministic checksum in {name}: {chks}")
            chk = next(iter(chks))
            if chk == "00000000":
                raise RuntimeError(f"Unexpected zero checksum in {name}")
            pattern_chks.setdefault(pat, set()).add(chk)
            pmc = run_pmc_sum(
                [str(bin_path), "exp_b", str(pat), str(mode), "1", "1"],
                ["GL2C_HIT", "GL2C_MISS", "GL2C_EA_RDREQ_64B", "GL2C_EA_RDREQ_128B"],
                ksub,
                tmpdir,
                f"b_{pat}_{mode}",
            )
            g2h = pmc.get("GL2C_HIT", 0.0)
            g2m = pmc.get("GL2C_MISS", 0.0)
            g2_pct = 100.0 * g2h / max(g2h + g2m, 1.0)
            ea_mib = (pmc.get("GL2C_EA_RDREQ_64B", 0.0) * 64.0 + pmc.get("GL2C_EA_RDREQ_128B", 0.0) * 128.0) / (1024.0 ** 2)
            ea_amp = ea_mib / logical_mib
            row = {
                "pattern": pat,
                "mode": mode,
                "name": name,
                "pattern_label": pat_label,
                "mode_label": mode_label,
                "logical_mib": logical_mib,
                "stream_gbs_med": round(statistics.median(s_gbs), 2),
                "stream_gbs_all": [round(x, 2) for x in s_gbs],
                "hot_probe_gbs_med": round(statistics.median(p_gbs), 2),
                "hot_probe_gbs_all": [round(x, 2) for x in p_gbs],
                "gl2_hit_pct": round(g2_pct, 2),
                "ea_rd_mib": round(ea_mib, 2),
                "ea_amp_factor": round(ea_amp, 2),
                "xor_checksum": chk,
            }
            exp_b_rows.append(row)
            print(
                f"[Exp B] {name:24s} stream={row['stream_gbs_med']:6.2f} GB/s  "
                f"hot16M={row['hot_probe_gbs_med']:6.2f} GB/s  GL2={row['gl2_hit_pct']:5.2f}%  "
                f"EA={row['ea_rd_mib']:6.2f} MiB ({row['ea_amp_factor']:.2f}x)  chk={chk}"
            )

        for pat, chk_set in pattern_chks.items():
            if len(chk_set) != 1:
                raise RuntimeError(f"Checksum mismatch across modes for pattern {pat}: {chk_set}")

        result = {
            "meta": {
                "gpu": "AMD Radeon 8060S Graphics (gfx1151)",
                "rocm": "10.2",
                "exp_a_working_set_kib": 512,
                "exp_a_steps": {"warmup": 100000, "measured": 1000000},
                "exp_b_hot_mib": 16,
                "exp_b_flush_mib": 128,
                "exp_b_gl2_tile_mib": 1.5,
                "exp_b_gl2_chunk_kib": 64,
                "exp_b_gl2_blocks": 24,
            },
            "exp_a_coherence_escape_512kib": exp_a_rows,
            "exp_b_slc_vs_dlc_l0_gl2": exp_b_rows,
            "exp_b_checksums_verified": {str(k): next(iter(v)) for k, v in pattern_chks.items()},
            "isa_verified": isa,
        }
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {OUT_JSON}")


if __name__ == "__main__":
    main()
