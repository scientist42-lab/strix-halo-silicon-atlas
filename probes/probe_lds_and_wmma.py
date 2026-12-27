#!/usr/bin/env python3
"""Phase P2: Live-Silicon Strix Halo (gfx1151) LDS Bank-Conflict Cost Model & WMMA / SDOT4 / VOPD Roofline.

E3: LDS Bank-Conflict Cost Model (ds_read_b32 / b64 / b128 across strides 1..32 + minimal padding +4B/+8B/+16B)
    measured with bare TB/s + rocprofv3 (SQC_LDS_BANK_CONFLICT, SQC_LDS_IDX_ACTIVE, SQ_INSTS_LDS, SQ_WAIT_INST_LDS).

E4a: Peak WMMA Throughput (FP16, BF16, IU8, IU4) + SDOT4 + Dual-Issue FP32 VOPD + VGPR Occupancy Cliff.
E4b: Realistic GEMM Batch Crossover (M = 2, 4, 8, 16, 32, 64, 128 at N=3072, K=3072):
     WMMA-BF16 vs WMMA-IU8 vs SDOT4-INT8 (directly informs MTP Verify B=3..8 & Prefill).
E4c: 15-second Sustained BF16-WMMA STAPM/Power/SCLK trajectory (t = 0s .. 15s).
"""
from __future__ import annotations

import csv
import glob
import json
import os
import re
import statistics
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

OUT_JSON = Path(os.environ.get("ATLAS_OUT_DIR", "results")) / "lds_and_wmma_roofline.json"
HIPCC = "/opt/rocm/bin/hipcc"
ROCPROF = "/opt/rocm/bin/rocprofv3"

ENV = os.environ.copy()
ENV.update({"HSA_ENABLE_COREDUMP": "0", "ROCR_VISIBLE_DEVICES": "0", "HIP_VISIBLE_DEVICES": "0"})

E3_SRC = r"""
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>

// Sweeps ds_read_b32 (float), ds_read_b64 (float2), ds_read_b128 (float4)
// across element strides to measure exact 32-bank conflict penalty & padding fix on gfx1151.
template <typename T, int STRIDE_ELEM, int ITERS>
__global__ void k_lds_bw(float * __restrict__ out) {
    // 16 KiB LDS -> 4 WGs/CU max (64 KiB LDS per CU) -> 160 WGs saturates all 40 CUs
    __shared__ T smem[16384 / sizeof(T)];
    constexpr int MASK = (16384 / sizeof(T)) - 1;
    int tid = threadIdx.x;
    for (int i = tid; i <= MASK; i += blockDim.x) {
        if constexpr (sizeof(T) == 4) smem[i] = (float)(i & 255) * 0.001f;
        else if constexpr (sizeof(T) == 8) smem[i] = make_float2((float)(i & 255) * 0.001f, 1.0f);
        else smem[i] = make_float4((float)(i & 255) * 0.001f, 1.0f, 2.0f, 3.0f);
    }
    __syncthreads();

    int lane = tid & 31;
    int warp = tid >> 5;
    int base = (warp * 64 + lane * STRIDE_ELEM) & MASK;
    float acc = 0.0f;
    #pragma unroll 4
    for (int it = 0; it < ITERS; ++it) {
        int idx0 = (base + it * 1) & MASK;
        int idx1 = (base + it * 1 + 128) & MASK;
        int idx2 = (base + it * 1 + 256) & MASK;
        int idx3 = (base + it * 1 + 384) & MASK;
        T v0 = smem[idx0];
        T v1 = smem[idx1];
        T v2 = smem[idx2];
        T v3 = smem[idx3];
        if constexpr (sizeof(T) == 4) {
            acc += (v0 + v1) + (v2 + v3);
        } else if constexpr (sizeof(T) == 8) {
            acc += (v0.x + v0.y) + (v1.x + v1.y) + (v2.x + v2.y) + (v3.x + v3.y);
        } else {
            acc += (v0.x + v0.y + v0.z + v0.w) + (v1.x + v1.y + v1.z + v1.w)
                 + (v2.x + v2.y + v2.z + v2.w) + (v3.x + v3.y + v3.z + v3.w);
        }
        asm volatile("" : "+v"(acc));
    }
    if (tid == 0 && blockIdx.x == 0) out[0] = acc;
}

int main(int argc, char ** argv) {
    int sel = (argc > 1) ? atoi(argv[1]) : -1;
    float * d_out = nullptr;
    if (hipMalloc(&d_out, 64) != hipSuccess) return 2;
    hipEvent_t e0, e1;
    (void)hipEventCreate(&e0); (void)hipEventCreate(&e1);

    constexpr int GRID = 640; // 16 WGs/CU total work
    constexpr int BLK  = 256;
    constexpr int IT   = 512; // 4 loads/iter * 512 = 2048 LDS loads/thread

    // Warmup
    k_lds_bw<float, 1, 64><<<GRID, BLK>>>(d_out);
    (void)hipDeviceSynchronize();

    int id = 0;
    auto run_case = [&](const char * label, size_t elem_bytes, auto fn) {
        int cur = id++;
        if (sel >= 0 && sel != cur) return;
        double bytes = (double)GRID * BLK * IT * 4.0 * (double)elem_bytes;
        float best_ms = 1e9f;
        int reps = (sel >= 0) ? 1 : 3;
        for (int r = 0; r < reps; ++r) {
            (void)hipEventRecord(e0);
            fn();
            (void)hipEventRecord(e1);
            (void)hipEventSynchronize(e1);
            float ms = 0.0f;
            (void)hipEventElapsedTime(&ms, e0, e1);
            if (ms < best_ms) best_ms = ms;
        }
        double tbs = bytes / (best_ms * 1e9);
        std::printf("E3 %d %s elemB=%zu ms=%.4f tbs=%.3f\n", cur, label, elem_bytes, best_ms, tbs);
    };

    // b32 (4B): stride 1 (0-way), 2 (2-way), 4 (4-way), 8 (8-way), 16 (16-way), 32 (32-way!), 33 (padded +4B -> 0-way!)
    run_case("b32_s1_clean",  4, [&]{ k_lds_bw<float,  1, IT><<<GRID, BLK>>>(d_out); });
    run_case("b32_s2_2way",   4, [&]{ k_lds_bw<float,  2, IT><<<GRID, BLK>>>(d_out); });
    run_case("b32_s4_4way",   4, [&]{ k_lds_bw<float,  4, IT><<<GRID, BLK>>>(d_out); });
    run_case("b32_s8_8way",   4, [&]{ k_lds_bw<float,  8, IT><<<GRID, BLK>>>(d_out); });
    run_case("b32_s16_16way", 4, [&]{ k_lds_bw<float, 16, IT><<<GRID, BLK>>>(d_out); });
    run_case("b32_s32_32way", 4, [&]{ k_lds_bw<float, 32, IT><<<GRID, BLK>>>(d_out); });
    run_case("b32_s33_pad4B", 4, [&]{ k_lds_bw<float, 33, IT><<<GRID, BLK>>>(d_out); });

    // b64 (8B): stride 1 (clean), 2 (2-way), 4 (4-way), 8 (8-way), 16 (16-way), 17 (padded +8B -> clean!)
    run_case("b64_s1_clean",  8, [&]{ k_lds_bw<float2,  1, IT><<<GRID, BLK>>>(d_out); });
    run_case("b64_s2_2way",   8, [&]{ k_lds_bw<float2,  2, IT><<<GRID, BLK>>>(d_out); });
    run_case("b64_s4_4way",   8, [&]{ k_lds_bw<float2,  4, IT><<<GRID, BLK>>>(d_out); });
    run_case("b64_s8_8way",   8, [&]{ k_lds_bw<float2,  8, IT><<<GRID, BLK>>>(d_out); });
    run_case("b64_s16_16way", 8, [&]{ k_lds_bw<float2, 16, IT><<<GRID, BLK>>>(d_out); });
    run_case("b64_s17_pad8B", 8, [&]{ k_lds_bw<float2, 17, IT><<<GRID, BLK>>>(d_out); });

    // b128 (16B): stride 1 (clean), 2 (2-way), 4 (4-way), 8 (8-way), 9 (padded +16B -> clean!)
    run_case("b128_s1_clean",  16, [&]{ k_lds_bw<float4, 1, IT><<<GRID, BLK>>>(d_out); });
    run_case("b128_s2_2way",   16, [&]{ k_lds_bw<float4, 2, IT><<<GRID, BLK>>>(d_out); });
    run_case("b128_s4_4way",   16, [&]{ k_lds_bw<float4, 4, IT><<<GRID, BLK>>>(d_out); });
    run_case("b128_s8_8way",   16, [&]{ k_lds_bw<float4, 8, IT><<<GRID, BLK>>>(d_out); });
    run_case("b128_s9_pad16B", 16, [&]{ k_lds_bw<float4, 9, IT><<<GRID, BLK>>>(d_out); });

    (void)hipEventDestroy(e0); (void)hipEventDestroy(e1);
    (void)hipFree(d_out);
    return 0;
}
"""

E4_SRC = r"""
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>

typedef _Float16 f16x16 __attribute__((ext_vector_type(16)));
typedef short    bf16x16 __attribute__((ext_vector_type(16)));
typedef float    f32x8  __attribute__((ext_vector_type(8)));
typedef int      i32x8  __attribute__((ext_vector_type(8)));
typedef int      i32x4  __attribute__((ext_vector_type(4)));
typedef int      i32x2  __attribute__((ext_vector_type(2)));

// E4a: Peak WMMA / SDOT4 / VOPD throughput + VGPR occupancy cliff via NACC independent accumulators
template <int TYPE, int NACC, int ITERS>
__global__ void k_wmma_peak(float * __restrict__ out, int dummy) {
    if constexpr (TYPE == 0) {
        // FP16 WMMA 16x16x16 -> FP32 (8192 FLOPs per wave32 per inst)
        f16x16 a = {}, b = {};
        for (int i = 0; i < 16; ++i) { a[i] = (_Float16)(0.01f * (i + 1)); b[i] = (_Float16)(0.02f * (i + 1)); }
        f32x8 c[NACC];
        #pragma unroll
        for (int n = 0; n < NACC; ++n) c[n] = {(float)n * 0.001f, 0, 0, 0, 0, 0, 0, 0};
        for (int it = 0; it < ITERS; ++it) {
            #pragma unroll
            for (int n = 0; n < NACC; ++n) {
                c[n] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c[n]);
            }
            asm volatile("" : "+v"(c[0]));
        }
        float s = 0.0f;
        #pragma unroll
        for (int n = 0; n < NACC; ++n) s += c[n][0];
        if (threadIdx.x == 0 && blockIdx.x == 0 && dummy == 0) out[0] = s;
    } else if constexpr (TYPE == 1) {
        // BF16 WMMA 16x16x16 -> FP32
        bf16x16 a = {}, b = {};
        for (int i = 0; i < 16; ++i) { a[i] = 0x3c00 + i; b[i] = 0x3c00 + i; }
        f32x8 c[NACC];
        #pragma unroll
        for (int n = 0; n < NACC; ++n) c[n] = {(float)n * 0.001f, 0, 0, 0, 0, 0, 0, 0};
        for (int it = 0; it < ITERS; ++it) {
            #pragma unroll
            for (int n = 0; n < NACC; ++n) {
                c[n] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c[n]);
            }
            asm volatile("" : "+v"(c[0]));
        }
        float s = 0.0f;
        #pragma unroll
        for (int n = 0; n < NACC; ++n) s += c[n][0];
        if (threadIdx.x == 0 && blockIdx.x == 0 && dummy == 0) out[0] = s;
    } else if constexpr (TYPE == 2) {
        // IU8 WMMA 16x16x16 -> INT32 (8192 OPs per wave32 per inst)
        i32x4 a = {0x01020304, 0x05060708, 0x01020304, 0x05060708};
        i32x4 b = {0x02010201, 0x03010301, 0x02010201, 0x03010301};
        i32x8 c[NACC];
        #pragma unroll
        for (int n = 0; n < NACC; ++n) c[n] = {n, 0, 0, 0, 0, 0, 0, 0};
        for (int it = 0; it < ITERS; ++it) {
            #pragma unroll
            for (int n = 0; n < NACC; ++n) {
                c[n] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c[n], false);
            }
            asm volatile("" : "+v"(c[0]));
        }
        int s = 0;
        #pragma unroll
        for (int n = 0; n < NACC; ++n) s += c[n][0];
        if (threadIdx.x == 0 && blockIdx.x == 0 && dummy == 0) out[0] = (float)s;
    } else if constexpr (TYPE == 3) {
        // IU4 WMMA 16x16x16 -> INT32 (8192 OPs per wave32 per inst)
        i32x2 a = {0x12345678, 0x12345678};
        i32x2 b = {0x11223344, 0x11223344};
        i32x8 c[NACC];
        #pragma unroll
        for (int n = 0; n < NACC; ++n) c[n] = {n, 0, 0, 0, 0, 0, 0, 0};
        for (int it = 0; it < ITERS; ++it) {
            #pragma unroll
            for (int n = 0; n < NACC; ++n) {
                c[n] = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a, true, b, c[n], false);
            }
            asm volatile("" : "+v"(c[0]));
        }
        int s = 0;
        #pragma unroll
        for (int n = 0; n < NACC; ++n) s += c[n][0];
        if (threadIdx.x == 0 && blockIdx.x == 0 && dummy == 0) out[0] = (float)s;
    } else if constexpr (TYPE == 4) {
        // SDOT4 peak (8 INT8 OPs per lane = 256 OPs/wave32 per inst; 32 insts = 8192 OPs)
        int a = 0x01020304 + (threadIdx.x & 7);
        int b = 0x02010201 + (threadIdx.x & 3);
        int acc[8] = {0,1,2,3,4,5,6,7};
        for (int it = 0; it < ITERS; ++it) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                #pragma unroll
                for (int n = 0; n < 8; ++n) {
                    acc[n] = __builtin_amdgcn_sudot4(true, a, true, b, acc[n], false);
                }
            }
            asm volatile("" : "+v"(acc[0]));
        }
        int s = acc[0] + acc[1] + acc[2] + acc[3] + acc[4] + acc[5] + acc[6] + acc[7];
        if (threadIdx.x == 0 && blockIdx.x == 0 && dummy == 0) out[0] = (float)s;
    } else {
        // Dual-issue FP32 FMA (VOPD) peak: 16 independent FMAs = 32 FLOPs/lane/iter * 32 = 1024 FLOPs/wave32/iter
        float a = 1.0001f + threadIdx.x * 1e-5f;
        float b = 0.9999f;
        float c0=1,c1=2,c2=3,c3=4,c4=5,c5=6,c6=7,c7=8;
        float d0=1,d1=2,d2=3,d3=4,d4=5,d5=6,d6=7,d7=8;
        for (int it = 0; it < ITERS; ++it) {
            #pragma unroll 4
            for (int r = 0; r < 4; ++r) {
                c0=fmaf(c0,a,b); d0=fmaf(d0,b,a);
                c1=fmaf(c1,a,b); d1=fmaf(d1,b,a);
                c2=fmaf(c2,a,b); d2=fmaf(d2,b,a);
                c3=fmaf(c3,a,b); d3=fmaf(d3,b,a);
                c4=fmaf(c4,a,b); d4=fmaf(d4,b,a);
                c5=fmaf(c5,a,b); d5=fmaf(d5,b,a);
                c6=fmaf(c6,a,b); d6=fmaf(d6,b,a);
                c7=fmaf(c7,a,b); d7=fmaf(d7,b,a);
            }
            asm volatile("" : "+v"(c0), "+v"(d0));
        }
        if (threadIdx.x == 0 && blockIdx.x == 0 && dummy == 0) out[0] = c0+c1+c2+c3+c4+c5+c6+c7+d0+d1+d2+d3+d4+d5+d6+d7;
    }
}

// E4b: Real GEMM batch crossover (C[M, N] = A[M, K] * B[N, K]^T) at N=3072, K=3072!
// Compare:
//   (1) WMMA-BF16 (each warp computes 16x16 output tile over K, padded M_pad = ceil(M/16)*16)
//   (2) WMMA-IU8  (each warp computes 16x16 output tile over INT8 weights & INT8 acts)
//   (3) SDOT4-INT8 (DP4A-style: each warp computes 1 output row n across all M<=16 cols, no 16x padding waste!)
__global__ void k_gemm_wmma_bf16(const uint16_t * __restrict__ A, const uint16_t * __restrict__ B, float * __restrict__ C, int M, int N, int K) {
    // Grid: (N/16, ceil(M/16)), Block: (128 = 4 warps along N -> 64 cols/block)
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n0 = (blockIdx.x * 4 + warp) * 16;
    int m0 = blockIdx.y * 16;
    if (n0 >= N) return;
    int row_in_tile = lane & 15;
    int half_grp = lane >> 4; // 0 or 1
    f32x8 acc = {0,0,0,0,0,0,0,0};
    for (int k = 0; k < K; k += 16) {
        bf16x16 a_frag, b_frag;
        int mr = m0 + row_in_tile;
        int nr = n0 + row_in_tile;
        const uint16_t * ap = (mr < M) ? (A + (size_t)mr * K + k) : nullptr;
        const uint16_t * bp = B + (size_t)nr * K + k;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            a_frag[j] = ap ? (short)ap[j] : 0;
            b_frag[j] = (short)bp[j];
        }
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_frag, b_frag, acc);
    }
    int col_n = n0 + row_in_tile;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int m_out = m0 + i * 2 + half_grp;
        if (m_out < M && col_n < N) C[(size_t)m_out * N + col_n] = acc[i];
    }
}

__global__ void k_gemm_wmma_iu8(const int32_t * __restrict__ A4, const int32_t * __restrict__ B4, float * __restrict__ C, int M, int N, int K4) {
    // A4: [M, K/4] int32 (4x int8), B4: [N, K/4] int32
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n0 = (blockIdx.x * 4 + warp) * 16;
    int m0 = blockIdx.y * 16;
    if (n0 >= N) return;
    int row_in_tile = lane & 15;
    int half_grp = lane >> 4;
    i32x8 acc = {0,0,0,0,0,0,0,0};
    for (int k4 = 0; k4 < K4; k4 += 4) {
        i32x4 a_frag, b_frag;
        int mr = m0 + row_in_tile;
        int nr = n0 + row_in_tile;
        const int32_t * ap = (mr < M) ? (A4 + (size_t)mr * K4 + k4) : nullptr;
        const int32_t * bp = B4 + (size_t)nr * K4 + k4;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            a_frag[j] = ap ? ap[j] : 0;
            b_frag[j] = bp[j];
        }
        acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a_frag, true, b_frag, acc, false);
    }
    int col_n = n0 + row_in_tile;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int m_out = m0 + i * 2 + half_grp;
        if (m_out < M && col_n < N) C[(size_t)m_out * N + col_n] = (float)acc[i];
    }
}

// SDOT4 kernel: each warp computes 1 output row n across MC <= 8 batch rows (exact no-padding batch compute!)
template <int MC>
__global__ void k_gemm_sdot4(const int32_t * __restrict__ A4, const int32_t * __restrict__ B4, float * __restrict__ C, int M, int N, int K4) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * 4 + warp;
    int m0 = blockIdx.y * MC;
    if (n >= N) return;
    int acc[MC];
    #pragma unroll
    for (int m = 0; m < MC; ++m) acc[m] = 0;
    const int32_t * bp = B4 + (size_t)n * K4;
    for (int k4 = lane; k4 < K4; k4 += 32) {
        int b = bp[k4];
        #pragma unroll
        for (int m = 0; m < MC; ++m) {
            int mr = m0 + m;
            int a = (mr < M) ? A4[(size_t)mr * K4 + k4] : 0;
            acc[m] = __builtin_amdgcn_sudot4(true, a, true, b, acc[m], false);
        }
    }
    // Wave32 warp reduction
    #pragma unroll
    for (int m = 0; m < MC; ++m) {
        int v = acc[m];
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
        if (lane == 0 && (m0 + m) < M) C[(size_t)(m0 + m) * N + n] = (float)v;
    }
}

int main(int argc, char ** argv) {
    int mode = (argc > 1) ? atoi(argv[1]) : 0; // 0 = E4a+E4b, 1 = E4c 15s sustained BF16 WMMA soak
    float * d_out = nullptr;
    (void)hipMalloc(&d_out, 64);
    hipEvent_t e0, e1;
    (void)hipEventCreate(&e0); (void)hipEventCreate(&e1);

    if (mode == 1) {
        // 15-second sustained BF16 WMMA soak: prints instantaneous TFLOPS every ~0.5s
        constexpr int GRID = 640, BLK = 256, ITERS = 4096, NACC = 4;
        double ops_per_call = (double)GRID * (BLK / 32) * ITERS * NACC * 8192.0;
        auto t_start = std::chrono::steady_clock::now();
        // Actually use hipEventElapsedTime cumulatively
        double elapsed_s = 0.0;
        int step = 0;
        while (elapsed_s < 15.0) {
            (void)hipEventRecord(e0);
            for (int r = 0; r < 6; ++r) k_wmma_peak<1, NACC, ITERS><<<GRID, BLK>>>(d_out, 1);
            (void)hipEventRecord(e1);
            (void)hipEventSynchronize(e1);
            float ms = 0.0f;
            (void)hipEventElapsedTime(&ms, e0, e1);
            elapsed_s += ms / 1000.0;
            double tflops = (6.0 * ops_per_call) / (ms * 1e9);
            std::printf("SOAK step=%d t_s=%.2f ms=%.2f bf16_tflops=%.2f\n", step++, elapsed_s, ms, tflops);
            std::fflush(stdout);
        }
    } else {
        // ---- E4a: Peak WMMA / SDOT4 / VOPD + VGPR Occupancy Cliff ----
        constexpr int GRID = 640, BLK = 256, ITERS = 2048;
        // Warmup
        k_wmma_peak<1, 4, 256><<<GRID, BLK>>>(d_out, 1);
        (void)hipDeviceSynchronize();

        auto bench_peak = [&](const char * label, double ops_per_wave_iter, auto fn) {
            float best_ms = 1e9f;
            for (int r = 0; r < 3; ++r) {
                (void)hipEventRecord(e0);
                fn();
                (void)hipEventRecord(e1);
                (void)hipEventSynchronize(e1);
                float ms = 0.0f;
                (void)hipEventElapsedTime(&ms, e0, e1);
                if (ms < best_ms) best_ms = ms;
            }
            double total_ops = (double)GRID * (BLK / 32) * ITERS * ops_per_wave_iter;
            double tops = total_ops / (best_ms * 1e9);
            std::printf("E4A %s ms=%.4f tops=%.2f\n", label, best_ms, tops);
        };

        // Peak across types (NACC=4 -> ~64-80 VGPRs, high occupancy)
        bench_peak("WMMA_FP16_acc4",  4 * 8192.0, [&]{ k_wmma_peak<0, 4, ITERS><<<GRID, BLK>>>(d_out, 1); });
        bench_peak("WMMA_BF16_acc4",  4 * 8192.0, [&]{ k_wmma_peak<1, 4, ITERS><<<GRID, BLK>>>(d_out, 1); });
        bench_peak("WMMA_IU8_acc4",   4 * 8192.0, [&]{ k_wmma_peak<2, 4, ITERS><<<GRID, BLK>>>(d_out, 1); });
        bench_peak("WMMA_IU4_acc4",   4 * 8192.0, [&]{ k_wmma_peak<3, 4, ITERS><<<GRID, BLK>>>(d_out, 1); });
        bench_peak("SDOT4_INT8",     32 *  256.0, [&]{ k_wmma_peak<4, 1, ITERS><<<GRID, BLK>>>(d_out, 1); });
        bench_peak("VOPD_FP32_FMA",   4 * 1024.0, [&]{ k_wmma_peak<5, 1, ITERS><<<GRID, BLK>>>(d_out, 1); });

        // VGPR Occupancy Cliff sweep on BF16 WMMA (NACC = 1, 2, 4, 8, 12, 16, 20, 24 -> ~32..232 VGPRs!)
        bench_peak("BF16_VGPR_acc1",   1 * 8192.0, [&]{ k_wmma_peak<1,  1, ITERS><<<GRID, BLK>>>(d_out, 1); });
        bench_peak("BF16_VGPR_acc2",   2 * 8192.0, [&]{ k_wmma_peak<1,  2, ITERS><<<GRID, BLK>>>(d_out, 1); });
        bench_peak("BF16_VGPR_acc8",   8 * 8192.0, [&]{ k_wmma_peak<1,  8, ITERS><<<GRID, BLK>>>(d_out, 1); });
        bench_peak("BF16_VGPR_acc12", 12 * 8192.0, [&]{ k_wmma_peak<1, 12, ITERS><<<GRID, BLK>>>(d_out, 1); });
        bench_peak("BF16_VGPR_acc16", 16 * 8192.0, [&]{ k_wmma_peak<1, 16, ITERS><<<GRID, BLK>>>(d_out, 1); });
        bench_peak("BF16_VGPR_acc20", 20 * 8192.0, [&]{ k_wmma_peak<1, 20, ITERS><<<GRID, BLK>>>(d_out, 1); });
        bench_peak("BF16_VGPR_acc24", 24 * 8192.0, [&]{ k_wmma_peak<1, 24, ITERS><<<GRID, BLK>>>(d_out, 1); });

        // ---- E4b: GEMM Batch Crossover M = 2, 4, 8, 16, 32, 64, 128 at N=3072, K=3072 ----
        constexpr int N = 3072, K = 3072, K4 = K / 4, MAXM = 128;
        uint16_t * d_A16 = nullptr, * d_B16 = nullptr;
        int32_t  * d_A4  = nullptr, * d_B4  = nullptr;
        float    * d_C   = nullptr;
        (void)hipMalloc(&d_A16, (size_t)MAXM * K * 2);
        (void)hipMalloc(&d_B16, (size_t)N * K * 2);
        (void)hipMalloc(&d_A4,  (size_t)MAXM * K4 * 4);
        (void)hipMalloc(&d_B4,  (size_t)N * K4 * 4);
        (void)hipMalloc(&d_C,   (size_t)MAXM * N * 4);
        (void)hipMemset(d_A16, 0x3c, (size_t)MAXM * K * 2);
        (void)hipMemset(d_B16, 0x3c, (size_t)N * K * 2);
        (void)hipMemset(d_A4,  0x01, (size_t)MAXM * K4 * 4);
        (void)hipMemset(d_B4,  0x01, (size_t)N * K4 * 4);
        (void)hipDeviceSynchronize();

        int Ms[] = {2, 4, 8, 16, 32, 64, 128};
        for (int M : Ms) {
            auto time_k = [&](auto fn) -> float {
                fn(); // warmup
                (void)hipDeviceSynchronize();
                float best = 1e9f;
                for (int r = 0; r < 5; ++r) {
                    (void)hipEventRecord(e0);
                    fn();
                    (void)hipEventRecord(e1);
                    (void)hipEventSynchronize(e1);
                    float ms = 0.0f;
                    (void)hipEventElapsedTime(&ms, e0, e1);
                    if (ms < best) best = ms;
                }
                return best;
            };
            dim3 g_wmma(N / 64, (M + 15) / 16);
            float ms_bf16 = time_k([&]{ k_gemm_wmma_bf16<<<g_wmma, 128>>>(d_A16, d_B16, d_C, M, N, K); });
            float ms_iu8  = time_k([&]{ k_gemm_wmma_iu8<<<g_wmma, 128>>>(d_A4, d_B4, d_C, M, N, K4); });
            float ms_sdot = 0.0f;
            if (M <= 2)       ms_sdot = time_k([&]{ k_gemm_sdot4<2><<<dim3(N/4, 1), 128>>>(d_A4, d_B4, d_C, M, N, K4); });
            else if (M <= 4)  ms_sdot = time_k([&]{ k_gemm_sdot4<4><<<dim3(N/4, 1), 128>>>(d_A4, d_B4, d_C, M, N, K4); });
            else              ms_sdot = time_k([&]{ k_gemm_sdot4<8><<<dim3(N/4, (M+7)/8), 128>>>(d_A4, d_B4, d_C, M, N, K4); });

            double flops = 2.0 * (double)M * N * K;
            std::printf("E4B M=%3d bf16_ms=%.4f bf16_tflops=%.2f iu8_ms=%.4f iu8_tops=%.2f sdot4_ms=%.4f sdot4_tops=%.2f\n",
                        M, ms_bf16, flops/(ms_bf16*1e9), ms_iu8, flops/(ms_iu8*1e9), ms_sdot, flops/(ms_sdot*1e9));
        }
        (void)hipFree(d_A16); (void)hipFree(d_B16); (void)hipFree(d_A4); (void)hipFree(d_B4); (void)hipFree(d_C);
    }

    (void)hipEventDestroy(e0); (void)hipEventDestroy(e1);
    (void)hipFree(d_out);
    return 0;
}
"""


def run_pmc_all(exe: Path, args: list[str], pmcs: list[str], kfilter: str, timeout: int = 90) -> list[dict[str, Any]]:
    with tempfile.TemporaryDirectory(prefix="p2_pmc_", dir="/tmp") as d:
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
                        "did": did, "kernel": kn,
                        "vgpr": int(r.get("VGPR_Count", 0) or 0),
                        "lds": int(r.get("LDS_Block_Size", 0) or 0),
                        "scratch": int(r.get("Scratch_Size", 0) or 0),
                        "c": {},
                    }
                by_did[did]["c"][r["Counter_Name"]] = float(r["Counter_Value"])
        return [by_did[k] for k in sorted(by_did)]


def poll_telemetry_during(proc: subprocess.Popen) -> list[dict[str, Any]]:
    samples = []
    t0 = time.monotonic()
    hwmon_p = None
    for p in Path("/sys/class/drm").glob("card*/device/hwmon/hwmon*/power1_average"):
        hwmon_p = p
        break
    sclk_p = None
    for p in Path("/sys/class/drm").glob("card*/device/pp_dpm_sclk"):
        sclk_p = p
        break
    temp_p = hwmon_p.parent / "temp1_input" if hwmon_p else None
    while proc.poll() is None:
        dt = time.monotonic() - t0
        rec: dict[str, Any] = {"t_s": round(dt, 2)}
        try:
            if hwmon_p:
                rec["ppt_w"] = round(int(hwmon_p.read_text().strip()) / 1e6, 2)
            if temp_p and temp_p.exists():
                rec["temp_c"] = round(int(temp_p.read_text().strip()) / 1e3, 1)
            if sclk_p:
                for ln in sclk_p.read_text().splitlines():
                    if "*" in ln:
                        rec["sclk"] = ln.strip()
        except OSError:
            pass
        samples.append(rec)
        time.sleep(0.5)
    return samples


def main() -> None:
    report: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="p2_bin_", dir="/tmp") as bdir:
        # ---- Build & Run E3 (LDS Bank-Conflict Cost Model) ----
        e3_src = Path(bdir) / "e3_lds.hip.cpp"
        e3_bin = Path(bdir) / "e3_lds"
        e3_src.write_text(E3_SRC)
        cp3 = subprocess.run([HIPCC, "-O3", "--offload-arch=gfx1151", str(e3_src), "-o", str(e3_bin)], capture_output=True, text=True, timeout=60)
        assert cp3.returncode == 0, f"E3 hipcc failed:\n{cp3.stderr}"
        print("[BUILD] E3 LDS probe OK", flush=True)

        p3 = subprocess.run([str(e3_bin), "-1"], env=ENV, capture_output=True, text=True, timeout=60)
        assert p3.returncode == 0, f"E3 run failed: {p3.stderr}"
        e3_bare = []
        for ln in p3.stdout.splitlines():
            m = re.match(r"E3\s+(\d+)\s+(\S+)\s+elemB=(\d+)\s+ms=([0-9.]+)\s+tbs=([0-9.]+)", ln)
            if m:
                e3_bare.append({
                    "id": int(m.group(1)), "label": m.group(2), "elem_bytes": int(m.group(3)),
                    "ms": float(m.group(4)), "tbs": float(m.group(5)),
                })

        # Collect LDS PMCs for all 18 cases in ONE single rocprofv3 pass! (sel=-1 -> skip warmup dispatch 0!)
        # Wait: pass sel=id or run with -1 and take last 18 dispatches (each runs 1 rep if we pass mode) -> pass 1..18 cleanly via -1? In -1 each runs 3 reps = 54 dispatches, take every 3rd!
        e3_pmcs = run_pmc_all(
            e3_bin, ["-1"],
            ["SQC_LDS_BANK_CONFLICT", "SQC_LDS_IDX_ACTIVE", "SQ_INSTS_LDS", "SQ_WAIT_INST_LDS", "SQ_WAVE_CYCLES", "GRBM_COUNT"],
            "k_lds_bw", timeout=90,
        )
        # Skip warmup (dispatch 0), then every 3 dispatches belong to case i (take last of each 3)
        e3_pmcs_cases = e3_pmcs[1:]
        print("\n=== E3: LDS Bank-Conflict Cost Model (ds_read_b32 / b64 / b128) ===", flush=True)
        print(f"  {'Case':16s} | {'TB/s':>6s} | {'BC/Idx%':>8s} | {'BC/LDS_Inst':>11s} | {'LDS_Wait%':>9s} | {'VGPR':>4s}", flush=True)
        print("  " + "-" * 72, flush=True)
        e3_rows = []
        for i, b in enumerate(e3_bare):
            pm = e3_pmcs_cases[i * 3 + 2] if (i * 3 + 2) < len(e3_pmcs_cases) else None
            c = pm["c"] if pm else {}
            bc = c.get("SQC_LDS_BANK_CONFLICT", 0.0)
            idx_act = max(1.0, c.get("SQC_LDS_IDX_ACTIVE", 0.0))
            lds_inst = max(1.0, c.get("SQ_INSTS_LDS", 0.0))
            # Verified live on gfx1151: SQ_WAIT_INST_LDS is in 1-cycle units (4x exceeds 100% -> 263%)!
            lds_wait_pct = 100.0 * c.get("SQ_WAIT_INST_LDS", 0.0) / max(1.0, c.get("SQ_WAVE_CYCLES", 1.0))
            row = {
                **b,
                "bc_pct_idx": round(100.0 * bc / idx_act, 1),
                "bc_per_lds_inst": round(bc / lds_inst, 2),
                "lds_wait_pct": round(lds_wait_pct, 1),
                "vgpr": pm["vgpr"] if pm else 0,
                "raw_bc": round(bc, 0),
            }
            e3_rows.append(row)
            print(f"  {row['label']:16s} | {row['tbs']:6.3f} | {row['bc_pct_idx']:7.1f}% | {row['bc_per_lds_inst']:11.2f} | {row['lds_wait_pct']:8.1f}% | {row['vgpr']:4d}", flush=True)
        report["e3_lds_bank_conflicts"] = e3_rows

        # ---- Build & Run E4 (WMMA / SDOT4 / VOPD + Batch Crossover + 15s STAPM) ----
        e4_src = Path(bdir) / "e4_wmma.hip.cpp"
        e4_bin = Path(bdir) / "e4_wmma"
        # Fix missing <chrono> include cleanly
        e4_src.write_text("#include <chrono>\n" + E4_SRC)
        cp4 = subprocess.run([HIPCC, "-O3", "--offload-arch=gfx1151", str(e4_src), "-o", str(e4_bin)], capture_output=True, text=True, timeout=90)
        assert cp4.returncode == 0, f"E4 hipcc failed:\n{cp4.stderr}"
        print("\n[BUILD] E4 WMMA/SDOT4 probe OK", flush=True)

        p4 = subprocess.run([str(e4_bin), "0"], env=ENV, capture_output=True, text=True, timeout=90)
        assert p4.returncode == 0, f"E4a/b failed: {p4.stderr}"
        # Also get exact VGPR/Scratch/Occupancy for every E4a kernel via 1 quick --pmc pass!
        e4a_pmcs = run_pmc_all(e4_bin, ["0"], ["SQ_WAVES", "SQ_WAVE_CYCLES", "SQ_INSTS_VALU", "SQ_INSTS_DUAL_VALU_WAVE32", "GRBM_GUI_ACTIVE"], "k_wmma_peak", timeout=90)
        # Skip warmup (dispatch 0), every 3 dispatches = 1 case
        e4a_cases_pmc = e4a_pmcs[1:]

        print("\n=== E4a: Peak WMMA / SDOT4 / VOPD Throughput & VGPR Occupancy Cliff ===", flush=True)
        print(f"  {'Kernel':18s} | {'TOPS/TFLOPS':>11s} | {'VGPR':>4s} | {'Scr':>4s} | {'Waves/CU':>8s} | {'DualVALU%':>9s}", flush=True)
        print("  " + "-" * 72, flush=True)
        e4a_rows = []
        e4b_rows = []
        idx4 = 0
        for ln in p4.stdout.splitlines():
            m = re.match(r"E4A\s+(\S+)\s+ms=([0-9.]+)\s+tops=([0-9.]+)", ln)
            if m:
                pm = e4a_cases_pmc[idx4 * 3 + 2] if (idx4 * 3 + 2) < len(e4a_cases_pmc) else None
                idx4 += 1
                c = pm["c"] if pm else {}
                w_cu = c.get("SQ_WAVE_CYCLES", 0.0) / max(1.0, c.get("GRBM_GUI_ACTIVE", 1.0)) / 40.0
                dual_v = 100.0 * c.get("SQ_INSTS_DUAL_VALU_WAVE32", 0.0) / max(1.0, c.get("SQ_INSTS_VALU", 1.0))
                row = {
                    "label": m.group(1), "ms": float(m.group(2)), "tops": float(m.group(3)),
                    "vgpr": pm["vgpr"] if pm else 0, "scratch": pm["scratch"] if pm else 0,
                    "waves_per_cu": round(w_cu, 2), "dual_valu_pct": round(dual_v, 1),
                }
                e4a_rows.append(row)
                print(f"  {row['label']:18s} | {row['tops']:11.2f} | {row['vgpr']:4d} | {row['scratch']:4d} | {row['waves_per_cu']:8.2f} | {row['dual_valu_pct']:8.1f}%", flush=True)
            m2 = re.match(r"E4B\s+M=\s*(\d+)\s+bf16_ms=([0-9.]+)\s+bf16_tflops=([0-9.]+)\s+iu8_ms=([0-9.]+)\s+iu8_tops=([0-9.]+)\s+sdot4_ms=([0-9.]+)\s+sdot4_tops=([0-9.]+)", ln)
            if m2:
                e4b_rows.append({
                    "M": int(m2.group(1)),
                    "bf16_ms": float(m2.group(2)), "bf16_tflops": float(m2.group(3)),
                    "iu8_ms": float(m2.group(4)), "iu8_tops": float(m2.group(5)),
                    "sdot4_ms": float(m2.group(6)), "sdot4_tops": float(m2.group(7)),
                })

        print("\n=== E4b: GEMM Batch Crossover (N=3072, K=3072: WMMA-BF16 vs WMMA-IU8 vs SDOT4-INT8) ===", flush=True)
        print(f"  {'M':>4s} | {'WMMA-BF16 ms (TF/s)':>21s} | {'WMMA-IU8 ms (TOPS)':>21s} | {'SDOT4 ms (TOPS)':>19s} | {'Winner':>10s}", flush=True)
        print("  " + "-" * 86, flush=True)
        for r in e4b_rows:
            best_k = min([("WMMA-BF16", r["bf16_ms"]), ("WMMA-IU8", r["iu8_ms"]), ("SDOT4", r["sdot4_ms"])], key=lambda x: x[1])[0]
            print(f"  {r['M']:4d} | {r['bf16_ms']:8.3f} ms ({r['bf16_tflops']:6.2f}) | {r['iu8_ms']:8.3f} ms ({r['iu8_tops']:6.2f}) | {r['sdot4_ms']:6.3f} ms ({r['sdot4_tops']:6.2f}) | {best_k:>10s}", flush=True)

        # ---- E4c: 15-second Sustained BF16-WMMA STAPM Curve ----
        print("\n=== E4c: 15-second Sustained BF16-WMMA STAPM / Power / SCLK Curve ===", flush=True)
        proc = subprocess.Popen([str(e4_bin), "1"], env=ENV, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        telem = poll_telemetry_during(proc)
        soak_out, _ = proc.communicate(timeout=30)
        soak_rows = []
        for ln in soak_out.splitlines():
            ms = re.match(r"SOAK\s+step=(\d+)\s+t_s=([0-9.]+)\s+ms=([0-9.]+)\s+bf16_tflops=([0-9.]+)", ln)
            if ms:
                soak_rows.append({"step": int(ms.group(1)), "t_s": float(ms.group(2)), "ms": float(ms.group(3)), "bf16_tflops": float(ms.group(4))})
        if soak_rows:
            early = statistics.median([x["bf16_tflops"] for x in soak_rows[:5]])
            late = statistics.median([x["bf16_tflops"] for x in soak_rows[-5:]])
            peak = max(x["bf16_tflops"] for x in soak_rows)
            ppts = [t["ppt_w"] for t in telem if "ppt_w" in t]
            temps = [t["temp_c"] for t in telem if "temp_c" in t]
            print(f"  BF16 WMMA 15s soak: peak={peak:.2f} TF/s | early(0-2s)={early:.2f} TF/s | late(13-15s)={late:.2f} TF/s | PPT_max={max(ppts) if ppts else '?'} W | Temp_max={max(temps) if temps else '?'} C", flush=True)
            for s in soak_rows[::max(1, len(soak_rows)//8)]:
                print(f"    t={s['t_s']:5.2f}s: {s['bf16_tflops']:6.2f} TF/s", flush=True)
        report["e4a_wmma_peak_vgpr"] = e4a_rows
        report["e4b_gemm_crossover"] = e4b_rows
        report["e4c_wmma_stapm_15s"] = {"soak": soak_rows, "telemetry": telem}

    OUT_JSON.write_text(json.dumps(report, indent=2))
    print(f"\n[SAVED] {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
