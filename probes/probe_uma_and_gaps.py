#!/usr/bin/env python3
"""Fine-Grain UMA Coherence, Zen 5 AVX-512 vs. GPU Crossover, Special PMUs & NPU/RADV Probe.

E5a: Fine-grain coherent CPU<->GPU atomic ping-pong (zero hipDeviceSynchronize!) + GCEA_PRB_REQ live check.
E5b: Zen 5 AVX-512 (L1/L2/L3) vs Radeon 8060S GPU dispatch latency crossover (1 KiB .. 4 MiB RMSNorm+Dot).
E6a: Excite previously-zero special HW counters (FP64 VALU_DP, VALU_TRANS, GL2C_ATOMIC, GCEA_WDRAM_* write beats).
E6b: Test rocprofv3 --replay-mode kernel --kernel-replay-beta-enabled & SPM support on gfx1151.
E6c: Identify the exact RDNA 3.5 ISA instruction decoded as `v_illegal` by librocprof-trace-decoder in gated_delta_net_cuda_hh3.
E6d: XDNA 2 NPU (/dev/accel, amdxdna, lspci) & Vulkan RADV VK_KHR_performance_query check.
"""
from __future__ import annotations

import csv
import glob
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

OUT_JSON = Path(os.environ.get("ATLAS_OUT_DIR", "results")) / "uma_coherence_and_special_pmus.json"
HIPCC = "/opt/rocm/bin/hipcc"
ROCPROF = "/opt/rocm/bin/rocprofv3"
OBJDUMP = "/opt/rocm/llvm/bin/llvm-objdump"

ENV = os.environ.copy()
ENV.update({"HSA_ENABLE_COREDUMP": "0", "ROCR_VISIBLE_DEVICES": "0", "HIP_VISIBLE_DEVICES": "0"})

E5_SRC = r"""
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cmath>
#include <chrono>
#include <thread>
#include <vector>
#include <atomic>

// E5a: Persistent 1-thread GPU kernel doing fine-grain coherent atomic ping-pong with CPU!
__global__ void k_pingpong(volatile uint32_t * flag, volatile float * payload, int rounds) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    for (int r = 1; r <= rounds; ++r) {
        // Wait for CPU to write odd value (2*r - 1)
        uint32_t target = (uint32_t)(2 * r - 1);
        while (__hip_atomic_load((uint32_t *)flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != target) {
            __builtin_amdgcn_s_sleep(1);
        }
        float v = payload[0];
        payload[16] = v + 1.0f; // separate 64B cache line
        __hip_atomic_store((uint32_t *)flag, (uint32_t)(2 * r), __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

// E5b: GPU RMSNorm + full scalar reduction kernel across N floats (1 KiB .. 4 MiB)
// Uses atomicAdd into a single scalar output slot so CPU and GPU perform the exact same complete reduction.
__global__ void k_rmsnorm_dot(const float * __restrict__ x, float * __restrict__ y, int N) {
    __shared__ float ssum[8];
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + tid;
    int stride = gridDim.x * blockDim.x;
    float acc = 0.0f;
    for (int i = gid; i < N; i += stride) {
        float v = x[i];
        acc += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32);
    if ((tid & 31) == 0) ssum[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < (blockDim.x >> 5); ++w) tot += ssum[w];
        if (gridDim.x == 1) y[0] = rsqrtf(tot / (float)N + 1e-6f);
        else atomicAdd(y, tot);
    }
}

// E6a: Special-counter excitation kernels:
//   - FP64 (SQ_INSTS_VALU_DP)
//   - Transcendentals (SQ_INSTS_VALU_TRANS)
//   - Global Atomics (GL2C_ATOMIC)
//   - Pure 64 MiB Write (GCEA_WDRAM_SIZE_REQ, GCEA_WRET_VLD, GCEA_WDRAM_*)
__global__ void k_excite_special(double * __restrict__ d_fp64, float * __restrict__ d_trans, uint32_t * __restrict__ d_atom, int N) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= N) return;
    double x = (double)(tid & 255) * 0.01 + 1.0;
    double y = 1.00001;
    for (int i = 0; i < 64; ++i) x = fma(x, y, 0.5);
    d_fp64[tid] = x;

    float f = (float)(tid & 255) * 0.01f + 0.5f;
    for (int i = 0; i < 32; ++i) f = __expf(__sinf(f) * 0.5f) + __logf(fabsf(f) + 1.0f);
    d_trans[tid] = f;

    atomicAdd(&d_atom[tid & 1023], 1u);
}

__global__ void k_write_64m(float4 * __restrict__ dst, size_t n4) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    float4 v = make_float4(1.0f, 2.0f, 3.0f, 4.0f);
    for (size_t i = tid; i < n4; i += stride) dst[i] = v;
}

int main(int argc, char ** argv) {
    int mode = (argc > 1) ? atoi(argv[1]) : 0; // 0=E5a pingpong, 1=E5b GPU crossover, 2=E6a special+write64m

    if (mode == 0) {
        // E5a: Fine-grain coherent CPU<->GPU ping-pong!
        uint32_t * flag = nullptr;
        float * payload = nullptr;
        if (hipHostMalloc(&flag, 4096, hipHostMallocCoherent) != hipSuccess) {
            std::printf("ERR hipHostMallocCoherent failed\n");
            return 2;
        }
        if (hipHostMalloc(&payload, 4096, hipHostMallocCoherent) != hipSuccess) return 2;
        *flag = 0;
        payload[0] = 1.0f;
        payload[16] = 0.0f;

        const int rounds = 2000;
        const int warm = 200;
        hipStream_t s;
        (void)hipStreamCreate(&s);
        k_pingpong<<<1, 32, 0, s>>>(flag, payload, warm + rounds);

        // CPU side ping-pong loop
        auto t0 = std::chrono::steady_clock::now();
        for (int r = 1; r <= warm + rounds; ++r) {
            if (r == warm + 1) t0 = std::chrono::steady_clock::now();
            payload[0] = (float)r;
            __atomic_store_n(flag, (uint32_t)(2 * r - 1), __ATOMIC_RELEASE);
            uint32_t expect = (uint32_t)(2 * r);
            while (__atomic_load_n(flag, __ATOMIC_ACQUIRE) != expect) {
                #if defined(__x86_64__)
                __builtin_ia32_pause();
                #endif
            }
        }
        auto t1 = std::chrono::steady_clock::now();
        (void)hipStreamSynchronize(s);
        double total_ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
        double rtt_ns = total_ns / (double)rounds;
        std::printf("E5A rounds=%d rtt_ns=%.1f one_way_ns=%.1f final_payload=%.1f\n",
                    rounds, rtt_ns, rtt_ns * 0.5, payload[16]);
        (void)hipStreamDestroy(s);
        (void)hipHostFree(flag); (void)hipHostFree(payload);
    } else if (mode == 1) {
        // E5b: GPU dispatch latency across tensor sizes 1 KiB .. 4 MiB (sync vs async stream)
        const int maxN = 1048576; // 4 MiB
        float * d_x = nullptr, * d_y = nullptr;
        (void)hipMalloc(&d_x, maxN * sizeof(float));
        (void)hipMalloc(&d_y, 4096 * sizeof(float));
        (void)hipMemset(d_x, 0x3f, maxN * sizeof(float));
        (void)hipDeviceSynchronize();
        // Warmup
        k_rmsnorm_dot<<<160, 256>>>(d_x, d_y, maxN);
        (void)hipDeviceSynchronize();

        int sizes[] = {256, 1024, 4096, 16384, 65536, 262144, 1048576}; // 1K, 4K, 16K, 64K, 256K, 1M, 4M bytes
        for (int N : sizes) {
            int grid = std::max(1, std::min(160, (N + 255) / 256));
            // 1) Sync per op (host waits for result — e.g. sampling/router boundary)
            const int reps = 200;
            auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < reps; ++r) {
                k_rmsnorm_dot<<<grid, 256>>>(d_x, d_y, N);
                (void)hipDeviceSynchronize();
            }
            auto t1 = std::chrono::steady_clock::now();
            double gpu_sync_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / reps;

            // 2) Batched async on stream (kernel + AQL dispatch, amortized host sync)
            hipEvent_t e0, e1;
            (void)hipEventCreate(&e0); (void)hipEventCreate(&e1);
            (void)hipEventRecord(e0);
            for (int r = 0; r < reps; ++r) k_rmsnorm_dot<<<grid, 256>>>(d_x, d_y, N);
            (void)hipEventRecord(e1);
            (void)hipEventSynchronize(e1);
            float ms = 0.0f;
            (void)hipEventElapsedTime(&ms, e0, e1);
            double gpu_async_us = (ms * 1000.0) / reps;
            (void)hipEventDestroy(e0); (void)hipEventDestroy(e1);
            std::printf("E5B_GPU N=%7d bytes=%7zu gpu_sync_us=%.2f gpu_async_us=%.2f\n",
                        N, (size_t)N * 4, gpu_sync_us, gpu_async_us);
        }
        (void)hipFree(d_x); (void)hipFree(d_y);
    } else {
        // E6a: Special counters + pure 64 MiB write beat calibration
        const int N = 65536;
        const size_t n4_64m = (64ULL * 1024 * 1024) / sizeof(float4);
        double * d_fp64 = nullptr;
        float  * d_trans = nullptr;
        uint32_t * d_atom = nullptr;
        float4 * d_w64 = nullptr;
        (void)hipMalloc(&d_fp64, N * sizeof(double));
        (void)hipMalloc(&d_trans, N * sizeof(float));
        (void)hipMalloc(&d_atom, 1024 * sizeof(uint32_t));
        (void)hipMalloc(&d_w64, n4_64m * sizeof(float4));
        (void)hipMemset(d_atom, 0, 1024 * sizeof(uint32_t));
        (void)hipDeviceSynchronize();

        k_excite_special<<<N / 256, 256>>>(d_fp64, d_trans, d_atom, N);
        k_write_64m<<<320, 256>>>(d_w64, n4_64m);
        (void)hipDeviceSynchronize();

        (void)hipFree(d_fp64); (void)hipFree(d_trans); (void)hipFree(d_atom); (void)hipFree(d_w64);
    }
    return 0;
}
"""

CPU_E5B_SRC = r"""
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <chrono>
#include <thread>
#include <atomic>

__attribute__((noinline))
static float rmsnorm_dot_1t(const float * __restrict__ x, int N) {
    float acc = 0.0f;
    for (int i = 0; i < N; ++i) acc += x[i] * x[i];
    return 1.0f / std::sqrt(acc / (float)N + 1e-6f);
}

int main() {
    const int maxN = 1048576; // 4 MiB
    // 192 MiB rotating pool (> 64 MiB L3 + 32 MiB MALL) for cold-DRAM arm
    const size_t cold_floats = (192ULL * 1024 * 1024) / sizeof(float);
    std::vector<float> x(maxN, 0.5f);
    std::vector<float> cold(cold_floats, 0.5f);
    int sizes[] = {256, 1024, 4096, 16384, 65536, 262144, 1048576};
    volatile float sink = 0.0f;
    for (int N : sizes) {
        // Warmup into CPU L1/L2/L3
        for (int w = 0; w < 20; ++w) sink = rmsnorm_dot_1t(x.data(), N);
        int reps = (N <= 16384) ? 5000 : 500;
        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps; ++r) {
            // Defeat cross-iteration hoisting/pipelining on small N (1 KiB .. 16 KiB)
            asm volatile("" : "+m"(x[0]) :: "memory");
            sink = rmsnorm_dot_1t(x.data(), N);
        }
        auto t1 = std::chrono::steady_clock::now();
        double warm_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / reps;

        // Cold-DRAM arm: step across non-overlapping slices of the 192 MiB buffer
        size_t slices = std::max<size_t>(1, cold_floats / (size_t)N);
        int cold_reps = (int)std::min<size_t>(slices, (N <= 16384) ? 1000 : 48);
        auto c0 = std::chrono::steady_clock::now();
        for (int r = 0; r < cold_reps; ++r) {
            const float * p = cold.data() + ((size_t)r * (size_t)N) % (cold_floats - N + 1);
            asm volatile("" : "+r"(p) :: "memory");
            sink = rmsnorm_dot_1t(p, N);
        }
        auto c1 = std::chrono::steady_clock::now();
        double cold_us = std::chrono::duration<double, std::micro>(c1 - c0).count() / cold_reps;
        std::printf("E5B_CPU N=%7d bytes=%7zu cpu_avx512_1t_us=%.3f cpu_cold_1t_us=%.3f\n", N, (size_t)N * 4, warm_us, cold_us);
    }
    (void)sink;
    return 0;
}
"""


def run_pmc_k(exe: Path, args: list[str], pmcs: list[str], kfilter: str, extra_flags: list[str] | None = None, timeout: int = 60) -> tuple[int, list[dict[str, Any]], str]:
    with tempfile.TemporaryDirectory(prefix="p3_pmc_", dir="/tmp") as d:
        cmd = [ROCPROF, "--pmc", *pmcs, *(extra_flags or []), "--output-format", "csv", "-d", d, "-o", "out", "--", str(exe), *args]
        p = subprocess.run(cmd, env=ENV, capture_output=True, text=True, timeout=timeout)
        if p.returncode != 0:
            return p.returncode, [], (p.stderr + "\n" + p.stdout)[-400:]
        csvs = glob.glob(os.path.join(d, "**", "*counter_collection*.csv"), recursive=True)
        if not csvs:
            return 0, [], "no csv"
        by_did: dict[int, dict[str, Any]] = {}
        with open(csvs[0]) as f:
            for r in csv.DictReader(f):
                kn = r["Kernel_Name"]
                if kfilter and kfilter not in kn:
                    continue
                did = int(r["Dispatch_Id"])
                if did not in by_did:
                    by_did[did] = {"did": did, "kernel": kn, "c": {}}
                by_did[did]["c"][r["Counter_Name"]] = float(r["Counter_Value"])
        return 0, [by_did[k] for k in sorted(by_did)], ""


def main() -> None:
    report: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="p3_bin_", dir="/tmp") as bdir:
        e5_src = Path(bdir) / "e5_p3.hip.cpp"
        e5_bin = Path(bdir) / "e5_p3"
        e5_src.write_text(E5_SRC)
        cp = subprocess.run([HIPCC, "-O3", "--offload-arch=gfx1151", str(e5_src), "-o", str(e5_bin)], capture_output=True, text=True, timeout=60)
        assert cp.returncode == 0, f"E5 hipcc failed:\n{cp.stderr}"

        cpu_src = Path(bdir) / "e5_cpu.cpp"
        cpu_bin = Path(bdir) / "e5_cpu"
        cpu_src.write_text(CPU_E5B_SRC)
        cp2 = subprocess.run(["g++", "-O3", "-march=native", "-ffast-math", str(cpu_src), "-o", str(cpu_bin)], capture_output=True, text=True, timeout=30)
        assert cp2.returncode == 0, f"CPU g++ failed:\n{cp2.stderr}"
        print("[BUILD] E5/E6 binaries OK", flush=True)

        # ---- E5a: Fine-Grain Coherent Ping-Pong + GCEA_PRB_REQ ----
        print("\n=== E5a: Fine-Grain Coherent CPU<->GPU Atomic Ping-Pong + GCEA_PRB_REQ ===", flush=True)
        p_pp = subprocess.run([str(e5_bin), "0"], env=ENV, capture_output=True, text=True, timeout=30)
        print("  Bare:", p_pp.stdout.strip(), flush=True)
        rc_prb, d_prb, err_prb = run_pmc_k(e5_bin, ["0"], ["GCEA_PRB_REQ", "GCEA_SARB_BUSY", "GL2C_HIT", "GL2C_MISS"], "k_pingpong")
        print(f"  GCEA_PRB_REQ PMC (rc={rc_prb}): {d_prb[-1]['c'] if d_prb else err_prb}", flush=True)
        report["e5a_coherent_pingpong"] = {
            "bare_stdout": p_pp.stdout.strip(),
            "pmc_rc": rc_prb,
            "pmc": d_prb[-1]["c"] if d_prb else {"err": err_prb},
        }

        # ---- E5b: Zen 5 AVX-512 vs Radeon 8060S Crossover ----
        print("\n=== E5b: Zen 5 AVX-512 (L1/L2/L3) vs Radeon 8060S GPU Crossover (1 KiB .. 4 MiB) ===", flush=True)
        pc = subprocess.run([str(cpu_bin)], capture_output=True, text=True, timeout=30)
        pg = subprocess.run([str(e5_bin), "1"], env=ENV, capture_output=True, text=True, timeout=30)
        cpu_map, cpu_cold_map, gpu_map = {}, {}, {}
        for ln in pc.stdout.splitlines():
            m = re.match(r"E5B_CPU\s+N=\s*(\d+)\s+bytes=\s*(\d+)\s+cpu_avx512_1t_us=([0-9.]+)(?:\s+cpu_cold_1t_us=([0-9.]+))?", ln)
            if m:
                cpu_map[int(m.group(2))] = float(m.group(3))
                if m.group(4):
                    cpu_cold_map[int(m.group(2))] = float(m.group(4))
        for ln in pg.stdout.splitlines():
            m = re.match(r"E5B_GPU\s+N=\s*(\d+)\s+bytes=\s*(\d+)\s+gpu_sync_us=([0-9.]+)\s+gpu_async_us=([0-9.]+)", ln)
            if m:
                gpu_map[int(m.group(2))] = (float(m.group(3)), float(m.group(4)))
        e5b_rows = []
        print(f"  {'Bytes':>9s} | {'CPU Warm 1T':>11s} | {'CPU Cold 1T':>11s} | {'GPU Sync':>10s} | {'GPU Async':>10s} | {'Faster (Sync)':>13s} | {'Faster (Async)':>14s}", flush=True)
        print("  " + "-" * 96, flush=True)
        for b in sorted(cpu_map):
            cus = cpu_map[b]
            ccus = cpu_cold_map.get(b, 0.0)
            gs, ga = gpu_map.get(b, (0.0, 0.0))
            ws = "CPU" if cus < gs else "GPU"
            wa = "CPU" if cus < ga else "GPU"
            e5b_rows.append({"bytes": b, "cpu_avx512_1t_us": cus, "cpu_cold_1t_us": ccus, "gpu_sync_us": gs, "gpu_async_us": ga, "winner_vs_sync": ws, "winner_vs_async": wa})
            print(f"  {b:9d} | {cus:8.3f} us | {ccus:8.3f} us | {gs:7.2f} us | {ga:7.2f} us | {ws:>13s} | {wa:>14s}", flush=True)
        report["e5b_cpu_gpu_crossover"] = e5b_rows

        # ---- E6a: Special Counter Excitation (FP64, TRANS, ATOMIC, GCEA_WDRAM_*) ----
        print("\n=== E6a: Special Counter Excitation (FP64 / TRANS / ATOMIC / GCEA_WDRAM_* 64 MiB Write) ===", flush=True)
        rc1, d1, _ = run_pmc_k(e5_bin, ["2"], ["SQ_INSTS_VALU_DP", "SQ_INSTS_VALU_TRANS", "GL2C_ATOMIC", "GL2C_EA_WRREQ_64B", "GL2C_MC_WRREQ", "GCEA_WDRAM_SIZE_REQ", "GCEA_WRET_VLD"], "")
        rc2, d2, _ = run_pmc_k(e5_bin, ["2"], ["GCEA_WDRAM_REQ_PER_CLIGRP", "GCEA_WDRAM_NUM_BANKS_VLD", "GL2C_EA_WRREQ_DRAM"], "")
        rc3, d3, _ = run_pmc_k(e5_bin, ["2"], ["GCEA_WDRAM_CHAINED_REQ_PER_CLIGRP", "GCEA_SARB_BUSY"], "")
        e6a_res: dict[str, Any] = {}
        for ktag in ["k_excite_special", "k_write_64m"]:
            merged = {}
            for dl in (d1, d2, d3):
                for item in dl:
                    if ktag in item["kernel"]:
                        merged.update(item["c"])
            e6a_res[ktag] = merged
            print(f"  [{ktag}]: {merged}", flush=True)
        report["e6a_special_counters"] = e6a_res

        # ---- E6b: rocprofv3 --replay-mode kernel & SPM check ----
        print("\n=== E6b: rocprofv3 --replay-mode kernel (beta) & SPM Support on gfx1151 ===", flush=True)
        # Request 6 GL2C counters (exceeds 4-slot limit!) with --replay-mode kernel --kernel-replay-beta-enabled!
        rc_kr, d_kr, err_kr = run_pmc_k(
            e5_bin, ["2"],
            ["GL2C_HIT", "GL2C_MISS", "GL2C_EA_RDREQ_128B", "GL2C_EA_WRREQ_64B", "GL2C_MC_WRREQ", "GL2C_EA_RDREQ_DRAM"],
            "k_write_64m",
            extra_flags=["--replay-mode", "kernel", "--kernel-replay-beta-enabled"],
        )
        print(f"  kernel-replay (6 GL2C ctrs in 1 app run): rc={rc_kr} | got={list(d_kr[-1]['c'].keys()) if d_kr else err_kr[:180]}", flush=True)
        # Check SPM options in rocprofv3 --help
        spm_help = subprocess.run([ROCPROF, "--help"], env=ENV, capture_output=True, text=True, timeout=15)
        spm_lines = [ln.strip() for ln in spm_help.stdout.splitlines() if "spm" in ln.lower() or "sampling" in ln.lower()]
        print(f"  rocprofv3 SPM/sampling flags: {spm_lines[:8]}", flush=True)
        report["e6b_replay_and_spm"] = {
            "kernel_replay_rc": rc_kr,
            "kernel_replay_counters": d_kr[-1]["c"] if d_kr else {},
            "kernel_replay_err": err_kr if rc_kr != 0 else "",
            "spm_help_lines": spm_lines,
        }

        # ---- E6c: Decode ATT `v_illegal` in gated_delta_net_cuda_hh3 via llvm-objdump (optional external binary) ----
        print("\n=== E6c: Identify Real RDNA 3.5 Opcode Behind ATT `v_illegal` in gated_delta_net_cuda_hh3 ===", flush=True)
        ggml_env = os.environ.get("ATLAS_GGML_HIP_SO", "")
        gdn_obj = Path(ggml_env) if ggml_env else Path("libggml-hip.so")
        e6c_res: dict[str, Any] = {"obj_exists": gdn_obj.exists()}
        if gdn_obj.exists():
            # Extract gfx1151 bundle via clang-offload-bundler
            bundler = "/opt/rocm/llvm/bin/clang-offload-bundler"
            co_out = Path(bdir) / "gdn_gfx1151.co"
            bcp = subprocess.run(
                [bundler, "-unbundle", "-type=o", "-targets=hipv4-amdgcn-amd-amdhsa--gfx1151", f"-input={gdn_obj}", f"-output={co_out}"],
                capture_output=True, text=True, timeout=30,
            )
            if bcp.returncode != 0:
                # Try hip-amdgcn target string
                bcp = subprocess.run(
                    [bundler, "-unbundle", "-type=o", "-targets=hip-amdgcn-amd-amdhsa--gfx1151", f"-input={gdn_obj}", f"-output={co_out}"],
                    capture_output=True, text=True, timeout=30,
                )
            if co_out.exists() and co_out.stat().st_size > 0:
                od = subprocess.run([OBJDUMP, "-d", "--mcpu=gfx1151", str(co_out)], capture_output=True, text=True, timeout=30)
                # Find gated_delta_net_cuda_hh3<128, 4, true, false> and check rare/RDNA3.5 opcodes (v_dual_*, v_permlane*, s_delay_alu, v_fmac*, etc.)
                in_fn = False
                fn_ops: dict[str, int] = {}
                dual_ops: list[str] = []
                for ln in od.stdout.splitlines():
                    if ">:" in ln:
                        in_fn = ("gated_delta_net_cuda_hh3ILi128ELi4ELb1ELb0E" in ln)
                    elif in_fn:
                        m = re.search(r":\s+([a-z0-9_]+)\s", ln)
                        if m:
                            op = m.group(1)
                            fn_ops[op] = fn_ops.get(op, 0) + 1
                            if "dual" in op or "permlane" in op or "swizzle" in op or "dpp" in op or "delay" in op or "sleep" in op or "wait" in op:
                                if len(dual_ops) < 20:
                                    dual_ops.append(ln.strip())
                e6c_res["unique_opcodes"] = sorted(fn_ops.keys())
                e6c_res["v_dual_count"] = sum(v for k, v in fn_ops.items() if k.startswith("v_dual_"))
                e6c_res["v_dual_ops"] = {k: v for k, v in fn_ops.items() if k.startswith("v_dual_")}
                e6c_res["sample_special_lines"] = dual_ops[:12]
                print(f"  Disassembled gated_delta_net_cuda_hh3: {len(fn_ops)} unique opcodes | v_dual_*={e6c_res['v_dual_ops']}", flush=True)
            else:
                e6c_res["bundler_err"] = bcp.stderr[:300]
                print(f"  bundler err: {bcp.stderr[:200]}", flush=True)
        # Also run ATT on one dispatch of gated_delta_net_cuda_hh3? We already know it hit `v_illegal` 3 times! Let's check which instructions occur ~3 times or are VOPD/special!
        report["e6c_att_v_illegal_decode"] = e6c_res

        # ---- E6d: XDNA 2 NPU & Vulkan RADV Check ----
        print("\n=== E6d: XDNA 2 NPU & Vulkan RADV Hardware Telemetry Check ===", flush=True)
        npu_info: dict[str, Any] = {}
        npu_info["dev_accel"] = sorted(str(p) for p in Path("/dev").glob("accel/*"))
        lsmod = subprocess.check_output(["lsmod"], text=True)
        npu_info["amdxdna_loaded"] = [ln.split()[0] for ln in lsmod.splitlines() if "xdna" in ln.lower() or "accel" in ln.lower()]
        lspci = subprocess.run(["lspci"], capture_output=True, text=True)
        npu_info["lspci_npu_gpu"] = [ln for ln in lspci.stdout.splitlines() if any(k in ln.lower() for k in ["signal processing", "neural", "npu", "ipu", "strix", "radeon", "display", "vga"])]
        mod_xdna = subprocess.run(["modinfo", "amdxdna"], capture_output=True, text=True)
        npu_info["modinfo_amdxdna"] = mod_xdna.stdout.splitlines()[:6] if mod_xdna.returncode == 0 else f"rc={mod_xdna.returncode}"
        # Check THP setting (explaining E2b anon_huge_mb=0.0!)
        thp_p = Path("/sys/kernel/mm/transparent_hugepage/enabled")
        npu_info["thp_enabled"] = thp_p.read_text().strip() if thp_p.exists() else "missing"
        # Check Vulkan performance query support via vulkaninfo
        vi = subprocess.run(["vulkaninfo", "--summary"], capture_output=True, text=True, timeout=15)
        npu_info["vulkaninfo_summary_rc"] = vi.returncode
        npu_info["vulkan_devices"] = [ln.strip() for ln in vi.stdout.splitlines() if any(k in ln for k in ["deviceName", "driverVersion", "driverInfo"])][:8]
        print(f"  /dev/accel: {npu_info['dev_accel']} | amdxdna_loaded: {npu_info['amdxdna_loaded']} | THP: {npu_info['thp_enabled']}", flush=True)
        for ln in npu_info["lspci_npu_gpu"]:
            print(f"  lspci: {ln}", flush=True)
        report["e6d_npu_radv_thp"] = npu_info

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2))
    print(f"\n[SAVED] {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
