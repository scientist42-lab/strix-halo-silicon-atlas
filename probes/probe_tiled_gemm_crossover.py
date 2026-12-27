#!/usr/bin/env python3
"""Open #3 Probe: Tiled WMMA-IU8 vs. Tiled SUDOT4 vs. rocBLAS (BF16/FP16/INT8) & hipBLASLt on gfx1151.

Sweeps M in {1, 2, 4, 8, 16, 32, 64, 128, 256} at N = K = 3072 on identical device buffers.
Computes C[M, N] = A[M, K] * B^T[N, K] (row-major A[M, K], row-major B[N, K], row-major C[M, N]).
Includes exact CPU verification (INT8->INT32 max_abs_err = 0; BF16/FP16 relative error check)
plus a deliberate 1-element weight-corruption negative control that must fail verification.
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

OUT_JSON = Path(os.environ.get("ATLAS_OUT_DIR", "results")) / "tiled_gemm_crossover.json"
HIPCC = "/opt/rocm/bin/hipcc"

ENV = os.environ.copy()
ENV.update({"HSA_ENABLE_COREDUMP": "0", "ROCR_VISIBLE_DEVICES": "0", "HIP_VISIBLE_DEVICES": "0"})

SRC = r"""
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <rocblas/rocblas.h>
#include <hipblaslt/hipblaslt.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

typedef int32_t i32x8 __attribute__((ext_vector_type(8)));
typedef int32_t i32x4 __attribute__((ext_vector_type(4)));

// LDS-tiled WMMA-IU8 (16x16x16): each WG computes a 32x64 tile of C[M, N] using 4 Wave32 warps
// (2 warps along M -> 32 rows, 2 warps along N -> 32 cols each = 2 WMMA N-tiles/warp = 64 cols).
// K_TILE = 64 (4x 16-wide WMMA K-steps per LDS load), padded +16 B per row for 0% bank conflicts.
__global__ void k_tiled_wmma_iu8(const int8_t * __restrict__ A,
                                 const int8_t * __restrict__ B,
                                 int32_t * __restrict__ C,
                                 int M, int N, int K) {
    constexpr int BM = 32;
    constexpr int BN = 64;
    constexpr int BK = 64;
    constexpr int STRIDE_I32 = (BK / 4) + 4; // 16 + 4 = 20 int32 = 80 B/row (+16 B pad)

    __shared__ int32_t sA[BM * STRIDE_I32];
    __shared__ int32_t sB[BN * STRIDE_I32];

    const int tid = threadIdx.x;       // 0..127 (4 waves)
    const int warp = tid >> 5;         // 0..3
    const int lane = tid & 31;         // 0..31
    const int wm = warp >> 1;          // 0..1 (16 rows each)
    const int wn = warp & 1;           // 0..1 (32 cols each = 2x 16-col WMMA tiles)

    const int block_m = blockIdx.y * BM;
    const int block_n = blockIdx.x * BN;

    i32x8 acc0 = {0, 0, 0, 0, 0, 0, 0, 0};
    i32x8 acc1 = {0, 0, 0, 0, 0, 0, 0, 0};

    const int32_t * A32 = reinterpret_cast<const int32_t *>(A);
    const int32_t * B32 = reinterpret_cast<const int32_t *>(B);
    const int K4 = K >> 2;

    for (int k0 = 0; k0 < K; k0 += BK) {
        const int k4 = k0 >> 2;
        // Cooperative load of sA (32 x 16 int32 = 512 int32 -> 4 int32/thread)
        for (int idx = tid; idx < BM * (BK / 4); idx += 128) {
            int r = idx >> 4;
            int c = idx & 15;
            int gm = block_m + r;
            sA[r * STRIDE_I32 + c] = (gm < M) ? A32[(size_t)gm * K4 + k4 + c] : 0;
        }
        // Cooperative load of sB (64 x 16 int32 = 1024 int32 -> 8 int32/thread)
        for (int idx = tid; idx < BN * (BK / 4); idx += 128) {
            int r = idx >> 4;
            int c = idx & 15;
            int gn = block_n + r;
            sB[r * STRIDE_I32 + c] = (gn < N) ? B32[(size_t)gn * K4 + k4 + c] : 0;
        }
        __syncthreads();

        const int row_a = wm * 16 + (lane & 15);
        const int row_b0 = wn * 32 + (lane & 15);
        const int row_b1 = row_b0 + 16;

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int base_c = ks * 4;
            i32x4 a_frag = {
                sA[row_a * STRIDE_I32 + base_c + 0],
                sA[row_a * STRIDE_I32 + base_c + 1],
                sA[row_a * STRIDE_I32 + base_c + 2],
                sA[row_a * STRIDE_I32 + base_c + 3]
            };
            i32x4 b0_frag = {
                sB[row_b0 * STRIDE_I32 + base_c + 0],
                sB[row_b0 * STRIDE_I32 + base_c + 1],
                sB[row_b0 * STRIDE_I32 + base_c + 2],
                sB[row_b0 * STRIDE_I32 + base_c + 3]
            };
            i32x4 b1_frag = {
                sB[row_b1 * STRIDE_I32 + base_c + 0],
                sB[row_b1 * STRIDE_I32 + base_c + 1],
                sB[row_b1 * STRIDE_I32 + base_c + 2],
                sB[row_b1 * STRIDE_I32 + base_c + 3]
            };
            acc0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a_frag, true, b0_frag, acc0, false);
            acc1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a_frag, true, b1_frag, acc1, false);
        }
        __syncthreads();
    }

    // Store WMMA Wave32 C layout: lane l holds col (l & 15), rows (2*i + (l >> 4)) for i = 0..7
    const int col0 = block_n + wn * 32 + (lane & 15);
    const int col1 = col0 + 16;
    const int r_off = (lane >> 4);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int gm = block_m + wm * 16 + i * 2 + r_off;
        if (gm < M) {
            if (col0 < N) C[(size_t)gm * N + col0] = acc0[i];
            if (col1 < N) C[(size_t)gm * N + col1] = acc1[i];
        }
    }
}

// LDS-tiled SUDOT4 (v_dot4_i32_iu8): tailored for small/medium M without 16-row WMMA waste.
// Each WG (128 threads = 4 waves) computes min(M, BM) rows x 64 cols (BM = 8 if M <= 8 else 16).
// For M <= 8: 16 threads along N (each handles 4 cols) x 8 threads along M -> coalesced LDS staging!
template <int BM>
__global__ void k_tiled_sdot4(const int8_t * __restrict__ A,
                              const int8_t * __restrict__ B,
                              int32_t * __restrict__ C,
                              int M, int N, int K) {
    constexpr int BN = 64;
    constexpr int BK = 64;
    constexpr int STRIDE_I32 = (BK / 4) + 2; // 18 int32 = 72 B/row (+8 B pad)

    __shared__ int32_t sA[BM * STRIDE_I32];
    __shared__ int32_t sB[BN * STRIDE_I32];

    const int tid = threadIdx.x; // 0..127
    const int block_m = blockIdx.y * BM;
    const int block_n = blockIdx.x * BN;

    // Thread mapping: 16 cols/group x 8 rows (if BM=8: 1 row/thr, 4 cols/thr; if BM=16: 2 rows/thr, 4 cols/thr)
    const int tn = tid & 15;       // 0..15 -> handles cols tn, tn+16, tn+32, tn+48
    const int tm = tid >> 4;       // 0..7
    constexpr int RPT = BM / 8;    // 1 or 2 rows per thread

    int32_t acc[RPT][4];
    #pragma unroll
    for (int r = 0; r < RPT; ++r)
        for (int c = 0; c < 4; ++c)
            acc[r][c] = 0;

    const int32_t * A32 = reinterpret_cast<const int32_t *>(A);
    const int32_t * B32 = reinterpret_cast<const int32_t *>(B);
    const int K4 = K >> 2;

    for (int k0 = 0; k0 < K; k0 += BK) {
        const int k4 = k0 >> 2;
        for (int idx = tid; idx < BM * (BK / 4); idx += 128) {
            int r = idx >> 4;
            int c = idx & 15;
            int gm = block_m + r;
            sA[r * STRIDE_I32 + c] = (gm < M) ? A32[(size_t)gm * K4 + k4 + c] : 0;
        }
        for (int idx = tid; idx < BN * (BK / 4); idx += 128) {
            int r = idx >> 4;
            int c = idx & 15;
            int gn = block_n + r;
            sB[r * STRIDE_I32 + c] = (gn < N) ? B32[(size_t)gn * K4 + k4 + c] : 0;
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < BK / 4; ++kk) {
            int32_t b0 = sB[(tn + 0) * STRIDE_I32 + kk];
            int32_t b1 = sB[(tn + 16) * STRIDE_I32 + kk];
            int32_t b2 = sB[(tn + 32) * STRIDE_I32 + kk];
            int32_t b3 = sB[(tn + 48) * STRIDE_I32 + kk];
            #pragma unroll
            for (int r = 0; r < RPT; ++r) {
                int32_t av = sA[(tm + r * 8) * STRIDE_I32 + kk];
                acc[r][0] = __builtin_amdgcn_sudot4(true, av, true, b0, acc[r][0], false);
                acc[r][1] = __builtin_amdgcn_sudot4(true, av, true, b1, acc[r][1], false);
                acc[r][2] = __builtin_amdgcn_sudot4(true, av, true, b2, acc[r][2], false);
                acc[r][3] = __builtin_amdgcn_sudot4(true, av, true, b3, acc[r][3], false);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < RPT; ++r) {
        int gm = block_m + tm + r * 8;
        if (gm < M) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                int gn = block_n + tn + c * 16;
                if (gn < N) C[(size_t)gm * N + gn] = acc[r][c];
            }
        }
    }
}

static float time_median_ms(int warmup, int reps, auto && fn) {
    for (int i = 0; i < warmup; ++i) fn();
    (void)hipDeviceSynchronize();
    hipEvent_t e0, e1;
    (void)hipEventCreate(&e0);
    (void)hipEventCreate(&e1);
    std::vector<float> times;
    times.reserve(reps);
    for (int i = 0; i < reps; ++i) {
        (void)hipEventRecord(e0);
        fn();
        (void)hipEventRecord(e1);
        (void)hipEventSynchronize(e1);
        float ms = 0.0f;
        (void)hipEventElapsedTime(&ms, e0, e1);
        times.push_back(ms);
    }
    (void)hipEventDestroy(e0);
    (void)hipEventDestroy(e1);
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

int main() {
    const int N = 3072, K = 3072, M_MAX = 256;
    const int Ms[] = {1, 2, 4, 8, 16, 32, 64, 128, 256};

    std::vector<int8_t> hA_i8(M_MAX * K), hB_i8(N * K);
    std::vector<hip_bfloat16> hA_bf16(M_MAX * K), hB_bf16(N * K);
    std::vector<__half> hA_fp16(M_MAX * K), hB_fp16(N * K);
    for (size_t i = 0; i < hA_i8.size(); ++i) {
        int v = (int)((i * 37 + 13) % 7) - 3;
        hA_i8[i] = (int8_t)v;
        hA_bf16[i] = hip_bfloat16((float)v * 0.25f);
        hA_fp16[i] = __float2half((float)v * 0.25f);
    }
    for (size_t i = 0; i < hB_i8.size(); ++i) {
        int v = (int)((i * 53 + 7) % 7) - 3;
        hB_i8[i] = (int8_t)v;
        hB_bf16[i] = hip_bfloat16((float)v * 0.25f);
        hB_fp16[i] = __float2half((float)v * 0.25f);
    }

    int8_t *dA_i8, *dB_i8;
    int32_t *dC_i32;
    hip_bfloat16 *dA_bf16, *dB_bf16;
    __half *dA_fp16, *dB_fp16;
    float *dC_f32;
    if (hipMalloc(&dA_i8, hA_i8.size()) || hipMalloc(&dB_i8, hB_i8.size()) ||
        hipMalloc(&dC_i32, M_MAX * N * sizeof(int32_t)) ||
        hipMalloc(&dA_bf16, hA_bf16.size() * 2) || hipMalloc(&dB_bf16, hB_bf16.size() * 2) ||
        hipMalloc(&dA_fp16, hA_fp16.size() * 2) || hipMalloc(&dB_fp16, hB_fp16.size() * 2) ||
        hipMalloc(&dC_f32, M_MAX * N * sizeof(float))) return 2;

    (void)hipMemcpy(dA_i8, hA_i8.data(), hA_i8.size(), hipMemcpyHostToDevice);
    (void)hipMemcpy(dB_i8, hB_i8.data(), hB_i8.size(), hipMemcpyHostToDevice);
    (void)hipMemcpy(dA_bf16, hA_bf16.data(), hA_bf16.size() * 2, hipMemcpyHostToDevice);
    (void)hipMemcpy(dB_bf16, hB_bf16.data(), hB_bf16.size() * 2, hipMemcpyHostToDevice);
    (void)hipMemcpy(dA_fp16, hA_fp16.data(), hA_fp16.size() * 2, hipMemcpyHostToDevice);
    (void)hipMemcpy(dB_fp16, hB_fp16.data(), hB_fp16.size() * 2, hipMemcpyHostToDevice);

    rocblas_handle rb;
    if (rocblas_create_handle(&rb) != rocblas_status_success) return 3;

    // Exact CPU reference at M = 64 for positive + negative control
    const int M_CHK = 64;
    std::vector<int32_t> ref_i32(M_CHK * N, 0);
    for (int m = 0; m < M_CHK; ++m) {
        for (int n = 0; n < N; ++n) {
            int32_t s = 0;
            for (int k = 0; k < K; ++k) s += (int32_t)hA_i8[m * K + k] * (int32_t)hB_i8[n * K + k];
            ref_i32[m * N + n] = s;
        }
    }

    auto verify_i32 = [&](const char * name, int M_v) -> int64_t {
        std::vector<int32_t> got(M_v * N);
        (void)hipMemcpy(got.data(), dC_i32, got.size() * 4, hipMemcpyDeviceToHost);
        int64_t max_err = 0;
        for (int i = 0; i < M_v * N; ++i) {
            int64_t e = std::llabs((int64_t)got[i] - (int64_t)ref_i32[i]);
            if (e > max_err) max_err = e;
        }
        std::printf("VERIFY name=%s M=%d max_abs_err=%lld\n", name, M_v, (long long)max_err);
        return max_err;
    };

    // Row-major C[M,N] = A[M,K] * B[N,K]^T  <==>  Col-major C_cm[N,M] = B_cm[K,N]^T * A_cm[K,M]
    int32_t alpha_i = 1, beta_i = 0;
    float alpha_f = 1.0f, beta_f = 0.0f;

    // Check tiled WMMA-IU8, tiled SUDOT4, rocBLAS INT8, rocBLAS BF16, rocBLAS FP16 at M=64
    (void)hipMemset(dC_i32, 0, M_CHK * N * 4);
    k_tiled_wmma_iu8<<<dim3((N + 63) / 64, (M_CHK + 31) / 32), 128>>>(dA_i8, dB_i8, dC_i32, M_CHK, N, K);
    (void)hipDeviceSynchronize();
    if (verify_i32("tiled_wmma_iu8", M_CHK) != 0) return 10;

    (void)hipMemset(dC_i32, 0, M_CHK * N * 4);
    k_tiled_sdot4<16><<<dim3((N + 63) / 64, (M_CHK + 15) / 16), 128>>>(dA_i8, dB_i8, dC_i32, M_CHK, N, K);
    (void)hipDeviceSynchronize();
    if (verify_i32("tiled_sdot4", M_CHK) != 0) return 11;

    (void)hipMemset(dC_i32, 0, M_CHK * N * 4);
    rocblas_status st_i8 = rocblas_gemm_ex(
        rb, rocblas_operation_transpose, rocblas_operation_none,
        N, M_CHK, K, &alpha_i,
        dB_i8, rocblas_datatype_i8_r, K,
        dA_i8, rocblas_datatype_i8_r, K,
        &beta_i,
        dC_i32, rocblas_datatype_i32_r, N,
        dC_i32, rocblas_datatype_i32_r, N,
        rocblas_datatype_i32_r, rocblas_gemm_algo_standard, 0, 0);
    (void)hipDeviceSynchronize();
    bool rb_i8_ok = (st_i8 == rocblas_status_success && verify_i32("rocblas_i8", M_CHK) == 0);

    // Negative control: corrupt 1 weight entry in B and verify checker detects nonzero error
    int8_t orig_b0 = hB_i8[0];
    int8_t bad_b0 = (int8_t)(orig_b0 + 1);
    (void)hipMemcpy(dB_i8, &bad_b0, 1, hipMemcpyHostToDevice);
    k_tiled_wmma_iu8<<<dim3((N + 63) / 64, (M_CHK + 31) / 32), 128>>>(dA_i8, dB_i8, dC_i32, M_CHK, N, K);
    (void)hipDeviceSynchronize();
    int64_t neg_err = verify_i32("neg_control_corrupt_1_weight", M_CHK);
    (void)hipMemcpy(dB_i8, &orig_b0, 1, hipMemcpyHostToDevice);
    if (neg_err == 0) return 12;

    // Verify rocBLAS BF16 and FP16 against scaled CPU reference (factor 0.25 * 0.25 = 0.0625)
    auto verify_f32 = [&](const char * name, int M_v) -> double {
        std::vector<float> got(M_v * N);
        (void)hipMemcpy(got.data(), dC_f32, got.size() * 4, hipMemcpyDeviceToHost);
        double max_abs = 0.0;
        for (int i = 0; i < M_v * N; ++i) {
            double e = std::fabs((double)got[i] - (double)ref_i32[i] * 0.0625);
            if (e > max_abs) max_abs = e;
        }
        std::printf("VERIFY name=%s M=%d max_abs_err=%.6f\n", name, M_v, max_abs);
        return max_abs;
    };

    rocblas_status st_bf16 = rocblas_gemm_ex(
        rb, rocblas_operation_transpose, rocblas_operation_none,
        N, M_CHK, K, &alpha_f,
        dB_bf16, rocblas_datatype_bf16_r, K,
        dA_bf16, rocblas_datatype_bf16_r, K,
        &beta_f,
        dC_f32, rocblas_datatype_f32_r, N,
        dC_f32, rocblas_datatype_f32_r, N,
        rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
    (void)hipDeviceSynchronize();
    bool rb_bf16_ok = (st_bf16 == rocblas_status_success && verify_f32("rocblas_bf16", M_CHK) < 1e-3);

    rocblas_status st_fp16 = rocblas_gemm_ex(
        rb, rocblas_operation_transpose, rocblas_operation_none,
        N, M_CHK, K, &alpha_f,
        dB_fp16, rocblas_datatype_f16_r, K,
        dA_fp16, rocblas_datatype_f16_r, K,
        &beta_f,
        dC_f32, rocblas_datatype_f32_r, N,
        dC_f32, rocblas_datatype_f32_r, N,
        rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
    (void)hipDeviceSynchronize();
    bool rb_fp16_ok = (st_fp16 == rocblas_status_success && verify_f32("rocblas_fp16", M_CHK) < 1e-3);

    // Probe hipBLASLt BF16 availability on gfx1151
    hipblasLtHandle_t hlt = nullptr;
    void * d_ws = nullptr;
    size_t ws_size = 32ULL << 20;
    (void)hipMalloc(&d_ws, ws_size);
    bool hlt_ok = (hipblasLtCreate(&hlt) == HIPBLAS_STATUS_SUCCESS);

    auto run_hlt_bf16 = [&](int M) -> float {
        if (!hlt_ok) return -1.0f;
        hipblasLtMatmulDesc_t opDesc;
        hipblasLtMatrixLayout_t layoutB, layoutA, layoutC;
        hipblasLtMatmulPreference_t pref;
        if (hipblasLtMatmulDescCreate(&opDesc, HIPBLAS_COMPUTE_32F, HIP_R_32F) != HIPBLAS_STATUS_SUCCESS) return -1.0f;
        hipblasOperation_t opT = HIPBLAS_OP_T, opN = HIPBLAS_OP_N;
        (void)hipblasLtMatmulDescSetAttribute(opDesc, HIPBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
        (void)hipblasLtMatmulDescSetAttribute(opDesc, HIPBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
        (void)hipblasLtMatrixLayoutCreate(&layoutB, HIP_R_16BF, K, N, K);
        (void)hipblasLtMatrixLayoutCreate(&layoutA, HIP_R_16BF, K, M, K);
        (void)hipblasLtMatrixLayoutCreate(&layoutC, HIP_R_32F, N, M, N);
        (void)hipblasLtMatmulPreferenceCreate(&pref);
        (void)hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_size, sizeof(ws_size));
        hipblasLtMatmulHeuristicResult_t heur[4];
        int returned = 0;
        auto st = hipblasLtMatmulAlgoGetHeuristic(hlt, opDesc, layoutB, layoutA, layoutC, layoutC, pref, 4, heur, &returned);
        float ms = -1.0f;
        if (st == HIPBLAS_STATUS_SUCCESS && returned > 0) {
            auto call = [&]() {
                (void)hipblasLtMatmul(hlt, opDesc, &alpha_f, dB_bf16, layoutB, dA_bf16, layoutA,
                                      &beta_f, dC_f32, layoutC, dC_f32, layoutC,
                                      &heur[0].algo, d_ws, ws_size, 0);
            };
            call();
            (void)hipDeviceSynchronize();
            if (M == M_CHK) (void)verify_f32("hipblaslt_bf16", M_CHK);
            ms = time_median_ms(5, 15, call);
        }
        (void)hipblasLtMatmulPreferenceDestroy(pref);
        (void)hipblasLtMatrixLayoutDestroy(layoutB);
        (void)hipblasLtMatrixLayoutDestroy(layoutA);
        (void)hipblasLtMatrixLayoutDestroy(layoutC);
        (void)hipblasLtMatmulDescDestroy(opDesc);
        return ms;
    };

    std::printf("STATUS rb_i8=%d rb_bf16=%d rb_fp16=%d hlt_handle=%d\n",
                (int)rb_i8_ok, (int)rb_bf16_ok, (int)rb_fp16_ok, (int)hlt_ok);

    for (int M : Ms) {
        double flops = 2.0 * (double)M * (double)N * (double)K;
        float ms_wmma = time_median_ms(5, 15, [&]() {
            k_tiled_wmma_iu8<<<dim3((N + 63) / 64, (M + 31) / 32), 128>>>(dA_i8, dB_i8, dC_i32, M, N, K);
        });
        float ms_sdot = time_median_ms(5, 15, [&]() {
            if (M <= 8) k_tiled_sdot4<8><<<dim3((N + 63) / 64, (M + 7) / 8), 128>>>(dA_i8, dB_i8, dC_i32, M, N, K);
            else k_tiled_sdot4<16><<<dim3((N + 63) / 64, (M + 15) / 16), 128>>>(dA_i8, dB_i8, dC_i32, M, N, K);
        });
        float ms_rb_i8 = rb_i8_ok ? time_median_ms(5, 15, [&]() {
            (void)rocblas_gemm_ex(rb, rocblas_operation_transpose, rocblas_operation_none,
                                  N, M, K, &alpha_i,
                                  dB_i8, rocblas_datatype_i8_r, K,
                                  dA_i8, rocblas_datatype_i8_r, K,
                                  &beta_i,
                                  dC_i32, rocblas_datatype_i32_r, N,
                                  dC_i32, rocblas_datatype_i32_r, N,
                                  rocblas_datatype_i32_r, rocblas_gemm_algo_standard, 0, 0);
        }) : -1.0f;
        float ms_rb_bf16 = rb_bf16_ok ? time_median_ms(5, 15, [&]() {
            (void)rocblas_gemm_ex(rb, rocblas_operation_transpose, rocblas_operation_none,
                                  N, M, K, &alpha_f,
                                  dB_bf16, rocblas_datatype_bf16_r, K,
                                  dA_bf16, rocblas_datatype_bf16_r, K,
                                  &beta_f,
                                  dC_f32, rocblas_datatype_f32_r, N,
                                  dC_f32, rocblas_datatype_f32_r, N,
                                  rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
        }) : -1.0f;
        float ms_rb_fp16 = rb_fp16_ok ? time_median_ms(5, 15, [&]() {
            (void)rocblas_gemm_ex(rb, rocblas_operation_transpose, rocblas_operation_none,
                                  N, M, K, &alpha_f,
                                  dB_fp16, rocblas_datatype_f16_r, K,
                                  dA_fp16, rocblas_datatype_f16_r, K,
                                  &beta_f,
                                  dC_f32, rocblas_datatype_f32_r, N,
                                  dC_f32, rocblas_datatype_f32_r, N,
                                  rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
        }) : -1.0f;
        float ms_hlt_bf16 = run_hlt_bf16(M);
        std::printf("ROW M=%d wmma_ms=%.4f wmma_tops=%.2f sdot_ms=%.4f sdot_tops=%.2f "
                    "rb_i8_ms=%.4f rb_bf16_ms=%.4f rb_fp16_ms=%.4f hlt_bf16_ms=%.4f\n",
                    M, ms_wmma, flops / (ms_wmma * 1e9),
                    ms_sdot, flops / (ms_sdot * 1e9),
                    ms_rb_i8, ms_rb_bf16, ms_rb_fp16, ms_hlt_bf16);
    }

    if (hlt) (void)hipblasLtDestroy(hlt);
    (void)rocblas_destroy_handle(rb);
    (void)hipFree(d_ws);
    (void)hipFree(dA_i8); (void)hipFree(dB_i8); (void)hipFree(dC_i32);
    (void)hipFree(dA_bf16); (void)hipFree(dB_bf16);
    (void)hipFree(dA_fp16); (void)hipFree(dB_fp16); (void)hipFree(dC_f32);
    return 0;
}
"""


def main() -> None:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "tiled_gemm.hip"
        exe = Path(td) / "tiled_gemm"
        src.write_text(SRC, encoding="utf-8")
        subprocess.run(
            [HIPCC, "-O3", "-std=c++20", "--offload-arch=gfx1151", str(src),
             "-lrocblas", "-lhipblaslt", "-o", str(exe)],
            check=True, env=ENV,
        )
        out = subprocess.run([str(exe)], check=True, capture_output=True, text=True, env=ENV).stdout
        print(out)

    verify: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    status: dict[str, int] = {}
    for line in out.splitlines():
        parts = line.split()
        if not parts:
            continue
        kv = dict(p.split("=", 1) for p in parts[1:] if "=" in p)
        if parts[0] == "VERIFY":
            verify.append({
                "name": kv["name"],
                "M": int(kv["M"]),
                "max_abs_err": float(kv["max_abs_err"]),
            })
        elif parts[0] == "STATUS":
            status = {k: int(v) for k, v in kv.items()}
        elif parts[0] == "ROW":
            m = int(kv["M"])
            flops = 2.0 * m * 3072 * 3072
            def _opt(k: str) -> float | None:
                v = float(kv[k])
                return round(v, 4) if v > 0 else None
            row = {
                "M": m,
                "tiled_wmma_iu8_ms": round(float(kv["wmma_ms"]), 4),
                "tiled_wmma_iu8_tops": round(float(kv["wmma_tops"]), 2),
                "tiled_sdot4_ms": round(float(kv["sdot_ms"]), 4),
                "tiled_sdot4_tops": round(float(kv["sdot_tops"]), 2),
                "rocblas_i8_ms": _opt("rb_i8_ms"),
                "rocblas_bf16_ms": _opt("rb_bf16_ms"),
                "rocblas_fp16_ms": _opt("rb_fp16_ms"),
                "hipblaslt_bf16_ms": _opt("hlt_bf16_ms"),
            }
            for k_ms, k_t in [
                ("rocblas_i8_ms", "rocblas_i8_tops"),
                ("rocblas_bf16_ms", "rocblas_bf16_tflops"),
                ("rocblas_fp16_ms", "rocblas_fp16_tflops"),
                ("hipblaslt_bf16_ms", "hipblaslt_bf16_tflops"),
            ]:
                row[k_t] = round(flops / (row[k_ms] * 1e9), 2) if row[k_ms] else None
            rows.append(row)

    payload = {
        "N": 3072,
        "K": 3072,
        "warmup": 5,
        "reps": 15,
        "status": status,
        "verification": verify,
        "rows": rows,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_JSON}")


if __name__ == "__main__":
    main()
