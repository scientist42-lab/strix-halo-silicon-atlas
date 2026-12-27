#!/usr/bin/env python3
"""Open #1 Probe: Settled interleaved AB/BA (auto, high, high, auto) DPM sweep on gfx1151.

Controls for SMU rolling-average lag (~1-2 s in gpu_metrics_v3_0) and post-load heat:
  1) Before every arm (A1, B1, B2, A2), waits >=5 s until gfx_act_pct <= 3% continuously,
     then averages 3.0 s (60 samples at 20 Hz) of true settled idle telemetry.
  2) Runs standalone HIP microbenchmarks (16 MiB MALL, 128 MiB DRAM, BF16 WMMA) for ~4.5 s
     continuous steady-state load, trims the first 1.5 s of active samples, and averages
     only steady active samples (gfx_act_pct >= 50%).
  3) Optional multi-rep llama-bench workloads via ATLAS_LLAMA_BENCH and ATLAS_DPM_MODELS
     (format: "label:path:pp:pp_reps:tg:tg_reps;..."), recording avg_ts, stddev_ts, and
     trimmed steady-state telemetry. Always restores DPM to its initial setting in finally.
"""
from __future__ import annotations

import glob
import json
import os
import statistics
import struct
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

OUT_JSON = Path(os.environ.get("ATLAS_OUT_DIR", "results")) / "dpm_abba_sweep.json"
HIPCC = "/opt/rocm/bin/hipcc"
GPU_METRICS_V3_0 = struct.Struct("<HBB49H2xQIH2x4I45H2x8I4x")
assert GPU_METRICS_V3_0.size == 264

ENV = os.environ.copy()
ENV.update({"HSA_ENABLE_COREDUMP": "0", "ROCR_VISIBLE_DEVICES": "0", "HIP_VISIBLE_DEVICES": "0"})

MICRO_SRC = r"""
#include <hip/hip_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <vector>

typedef short s16x16 __attribute__((ext_vector_type(16)));
typedef float f32x8 __attribute__((ext_vector_type(8)));

static __device__ __forceinline__ float wave_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off);
    return v;
}

__global__ void k_read(const float4 * __restrict__ src, float * __restrict__ out, size_t n4, int loops) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    float acc = 0.0f;
    for (int l = 0; l < loops; ++l) {
        for (size_t i = tid; i < n4; i += stride) {
            float4 v = src[i];
            acc += (v.x + v.y) + (v.z + v.w);
        }
        asm volatile("" : "+v"(acc));
    }
    acc = wave_reduce_sum(acc);
    if ((threadIdx.x & 31) == 0) out[(blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5)] = acc;
}

__global__ void k_wmma_bf16(float * __restrict__ out, int iters) {
    s16x16 a = {}, b = {};
    for (int i = 0; i < 16; ++i) { a[i] = 0x3f80; b[i] = 0x3f80; }
    f32x8 c0 = {}, c1 = {}, c2 = {}, c3 = {};
    for (int i = 0; i < iters; ++i) {
        c0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c0);
        c1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c1);
        c2 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c2);
        c3 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c3);
    }
    if ((threadIdx.x & 31) == 0) {
        out[(blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5)] = c0[0] + c1[0] + c2[0] + c3[0];
    }
}

int main(int argc, char ** argv) {
    int mode = (argc > 1) ? atoi(argv[1]) : 0;      // 0=16M_MALL, 1=128M_DRAM, 2=WMMA_BF16
    double target_s = (argc > 2) ? atof(argv[2]) : 4.5;
    float4 * d_buf = nullptr;
    float * d_out = nullptr;
    size_t bytes = (mode == 0) ? (16ULL << 20) : (128ULL << 20);
    if (mode < 2 && hipMalloc(&d_buf, bytes) != hipSuccess) return 2;
    if (hipMalloc(&d_out, 640 * 8 * sizeof(float)) != hipSuccess) return 2;
    if (mode < 2) (void)hipMemset(d_buf, 0x3f, bytes);
    (void)hipDeviceSynchronize();

    hipEvent_t e0, e1;
    (void)hipEventCreate(&e0);
    (void)hipEventCreate(&e1);

    auto launch_one = [&]() {
        if (mode == 0) k_read<<<320, 256>>>(d_buf, d_out, bytes / 16, 120);        // ~1.92 GiB/call (~2 ms)
        else if (mode == 1) k_read<<<320, 256>>>(d_buf, d_out, bytes / 16, 16);   // ~2.0 GiB/call (~9 ms)
        else k_wmma_bf16<<<640, 256>>>(d_out, 4096);                              // ~12.5 ms/call
    };

    auto t_start = std::chrono::steady_clock::now();
    // 0.5 s warmup before collecting steady-state throughput samples (sync each call so queue does not back up)
    while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count() < 0.5) {
        launch_one();
        (void)hipDeviceSynchronize();
    }

    std::vector<double> vals;
    auto t_meas = std::chrono::steady_clock::now();
    while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t_meas).count() < target_s) {
        (void)hipEventRecord(e0);
        launch_one();
        (void)hipEventRecord(e1);
        (void)hipEventSynchronize(e1);
        float ms = 0.0f;
        (void)hipEventElapsedTime(&ms, e0, e1);
        if (mode == 0) vals.push_back((double)(bytes * 120ULL) / (ms * 1e6));
        else if (mode == 1) vals.push_back((double)(bytes * 16ULL) / (ms * 1e6));
        else {
            double flops = 640.0 * 8.0 * 4.0 * 4096.0 * 8192.0;
            vals.push_back(flops / (ms * 1e9));
        }
    }
    std::sort(vals.begin(), vals.end());
    std::printf("MICRO mode=%d n_iters=%zu median=%.2f min=%.2f max=%.2f\n",
                mode, vals.size(), vals[vals.size() / 2], vals.front(), vals.back());
    (void)hipEventDestroy(e0); (void)hipEventDestroy(e1);
    if (d_buf) (void)hipFree(d_buf);
    (void)hipFree(d_out);
    return 0;
}
"""


def find_drm_device() -> Path:
    for p in sorted(glob.glob("/sys/class/drm/card*/device/gpu_metrics")):
        dev = Path(p).parent
        if (dev / "power_dpm_force_performance_level").exists():
            return dev
    raise FileNotFoundError("No DRM device with gpu_metrics and power_dpm_force_performance_level found")


def read_gpu_metrics_v3_0(dev: Path) -> dict[str, float]:
    raw = (dev / "gpu_metrics").read_bytes()
    u = GPU_METRICS_V3_0.unpack_from(raw, 0)
    return {
        "temp_gfx_c": round(u[3] / 100.0, 2) if u[3] != 0xFFFF else 0.0,
        "gfx_act_pct": float(u[22]) if u[22] != 0xFFFF else 0.0,
        "socket_power_w": round(u[53] / 1000.0, 3) if u[53] != 0xFFFFFFFF else 0.0,
        "gfx_power_w": round(u[56] / 1000.0, 3) if u[56] != 0xFFFFFFFF else 0.0,
        "gfxclk_mhz": float(u[78]) if u[78] != 0xFFFF else 0.0,
        "fclk_mhz": float(u[82]) if u[82] != 0xFFFF else 0.0,
        "uclk_mhz": float(u[84]) if u[84] != 0xFFFF else 0.0,
    }


def summarize_samples(samples: list[dict[str, float]], trim_head: int = 0, trim_tail: int = 0) -> dict[str, Any]:
    if not samples:
        return {}
    if len(samples) > trim_head + trim_tail + 3:
        used = samples[trim_head : len(samples) - trim_tail if trim_tail else len(samples)]
    else:
        used = samples
    return {
        "n_used_samples": len(used),
        "gfx_act_pct": round(statistics.mean(s["gfx_act_pct"] for s in used), 1),
        "gfxclk_mhz": round(statistics.mean(s["gfxclk_mhz"] for s in used), 1),
        "fclk_mhz": round(statistics.mean(s["fclk_mhz"] for s in used), 1),
        "uclk_mhz": round(statistics.mean(s["uclk_mhz"] for s in used), 1),
        "socket_power_w": round(statistics.mean(s["socket_power_w"] for s in used), 2),
        "gfx_power_w": round(statistics.mean(s["gfx_power_w"] for s in used), 2),
        "temp_gfx_c": round(statistics.mean(s["temp_gfx_c"] for s in used), 1),
    }


def measure_settled_idle(dev: Path, min_wait_s: float = 5.0, max_wait_s: float = 16.0) -> dict[str, Any]:
    """Wait until SMU rolling gfx_act_pct <= 3% continuously, then sample 3.0 s (60 samples at 20 Hz)."""
    t0 = time.monotonic()
    calm_streak = 0
    while True:
        elapsed = time.monotonic() - t0
        m = read_gpu_metrics_v3_0(dev)
        if m["gfx_act_pct"] <= 3.0:
            calm_streak += 1
        else:
            calm_streak = 0
        if elapsed >= min_wait_s and calm_streak >= 10:
            break
        if elapsed >= max_wait_s:
            break
        time.sleep(0.1)

    samples: list[dict[str, float]] = []
    for _ in range(60):
        samples.append(read_gpu_metrics_v3_0(dev))
        time.sleep(0.05)
    summary = summarize_samples(samples)
    summary["settle_wait_s"] = round(time.monotonic() - t0, 1)
    return summary


def sample_while(
    dev: Path, fn, active_thresh_pct: float = 50.0, trim_head_active: int = 30, trim_tail_active: int = 2
) -> tuple[Any, dict[str, Any]]:
    samples: list[dict[str, float]] = []
    stop = threading.Event()

    def worker() -> None:
        while not stop.is_set():
            try:
                samples.append(read_gpu_metrics_v3_0(dev))
            except OSError:
                pass
            stop.wait(0.05)

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    try:
        res = fn()
    finally:
        stop.set()
        t.join(timeout=2.0)

    active = [s for s in samples if s["gfx_act_pct"] >= active_thresh_pct]
    if len(active) < 5:
        active = [s for s in samples if s["gfx_act_pct"] >= 20.0]
    summary = summarize_samples(active, trim_head=trim_head_active, trim_tail=trim_tail_active) if active else summarize_samples(samples)
    summary["n_total_samples"] = len(samples)
    summary["n_active_samples"] = len(active)
    return res, summary


def set_dpm(dev: Path, level: str) -> str:
    p = dev / "power_dpm_force_performance_level"
    p.write_text(level + "\n", encoding="utf-8")
    time.sleep(0.25)
    return p.read_text(encoding="utf-8").strip()


def run_llama_bench_phase(llama_bench: str, model_path: str, pp: int, tg: int, reps: int) -> dict[str, float]:
    cmd = [
        llama_bench, "-m", model_path,
        "-ngl", "99", "-fa", "1",
        "-p", str(pp), "-n", str(tg), "-r", str(reps),
        "-o", "json",
    ]
    out = subprocess.check_output(cmd, text=True, env=ENV, stderr=subprocess.DEVNULL)
    data = json.loads(out)
    res: dict[str, float] = {}
    for row in data:
        if row.get("n_prompt", 0) > 0 and row.get("n_gen", 0) == 0:
            res["pp_tps"] = round(float(row["avg_ts"]), 2)
            res["pp_std"] = round(float(row.get("stddev_ts", 0.0)), 2)
        elif row.get("n_gen", 0) > 0 and row.get("n_prompt", 0) == 0:
            res["tg_tps"] = round(float(row["avg_ts"]), 2)
            res["tg_std"] = round(float(row.get("stddev_ts", 0.0)), 2)
    return res


def main() -> None:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    dev = find_drm_device()
    orig_dpm = (dev / "power_dpm_force_performance_level").read_text(encoding="utf-8").strip()
    arms = [("A1", "auto"), ("B1", "high"), ("B2", "high"), ("A2", "auto")]

    # Format: label:path:pp:pp_reps:tg:tg_reps;...
    llama_bench = os.environ.get("ATLAS_LLAMA_BENCH", "").strip()
    models_spec = os.environ.get("ATLAS_DPM_MODELS", "").strip()
    llm_jobs: list[tuple[str, str, int, int, int, int]] = []
    if llama_bench and models_spec and Path(llama_bench).is_file():
        for item in models_spec.split(";"):
            item = item.strip()
            if not item:
                continue
            lbl, mpath, pp_s, ppr_s, tg_s, tgr_s = item.split(":")
            if Path(mpath).is_file():
                llm_jobs.append((lbl, mpath, int(pp_s), int(ppr_s), int(tg_s), int(tgr_s)))

    micro_rows: list[dict[str, Any]] = []
    llm_rows: list[dict[str, Any]] = []
    idle_rows: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "dpm_micro.hip"
        exe = Path(td) / "dpm_micro"
        src.write_text(MICRO_SRC, encoding="utf-8")
        subprocess.run([HIPCC, "-O3", "--offload-arch=gfx1151", str(src), "-o", str(exe)], check=True, env=ENV)

        try:
            for arm_id, dpm_level in arms:
                applied = set_dpm(dev, dpm_level)
                assert applied == dpm_level, f"Failed to set DPM={dpm_level}, read back '{applied}'"
                idle_m = measure_settled_idle(dev)
                idle_rows.append({"arm": arm_id, "dpm": dpm_level, **idle_m})
                print(
                    f"\n=== ARM {arm_id} (DPM={applied}) settled idle ({idle_m['settle_wait_s']}s wait, "
                    f"act={idle_m['gfx_act_pct']}%): gfx={idle_m['gfxclk_mhz']:.0f}MHz "
                    f"fclk={idle_m['fclk_mhz']:.0f}MHz sock={idle_m['socket_power_w']:.2f}W "
                    f"gfxP={idle_m['gfx_power_w']:.2f}W T={idle_m['temp_gfx_c']:.1f}C ===",
                    flush=True,
                )

                for mode, mname, unit in [
                    (0, "read_16m_mall", "GB/s"),
                    (1, "read_128m_dram", "GB/s"),
                    (2, "wmma_bf16", "TFLOPS"),
                ]:
                    out_s, telem = sample_while(
                        dev,
                        lambda m=mode: subprocess.check_output([str(exe), str(m), "4.5"], text=True, env=ENV),
                        active_thresh_pct=60.0,
                        trim_head_active=30,
                        trim_tail_active=2,
                    )
                    kv = dict(p.split("=", 1) for p in out_s.strip().split()[1:] if "=" in p)
                    med = float(kv["median"])
                    row = {
                        "arm": arm_id,
                        "dpm": dpm_level,
                        "workload": mname,
                        "unit": unit,
                        "n_iters": int(kv["n_iters"]),
                        "median": med,
                        "min": float(kv["min"]),
                        "max": float(kv["max"]),
                        **telem,
                    }
                    micro_rows.append(row)
                    print(
                        f"  {mname:15s}: {med:7.2f} {unit:6s} | n={telem.get('n_used_samples',0):2d}/{telem.get('n_active_samples',0):2d} "
                        f"gfx={telem.get('gfxclk_mhz',0):6.1f}MHz fclk={telem.get('fclk_mhz',0):6.1f}MHz "
                        f"sock={telem.get('socket_power_w',0):5.2f}W gfxP={telem.get('gfx_power_w',0):5.2f}W T={telem.get('temp_gfx_c',0):4.1f}C",
                        flush=True,
                    )

                for lbl, mpath, pp, ppr, tg, tgr in llm_jobs:
                    pp_res, pp_tel = sample_while(
                        dev,
                        lambda p=mpath, n=pp, r=ppr: run_llama_bench_phase(llama_bench, p, n, 0, r),
                        active_thresh_pct=50.0,
                        trim_head_active=25,
                        trim_tail_active=2,
                    )
                    tg_res, tg_tel = sample_while(
                        dev,
                        lambda p=mpath, n=tg, r=tgr: run_llama_bench_phase(llama_bench, p, 0, n, r),
                        active_thresh_pct=50.0,
                        trim_head_active=30,
                        trim_tail_active=2,
                    )
                    pp_tps = pp_res.get("pp_tps", 0.0)
                    tg_tps = tg_res.get("tg_tps", 0.0)
                    pp_w = pp_tel.get("socket_power_w", 0.0)
                    tg_w = tg_tel.get("socket_power_w", 0.0)
                    row = {
                        "arm": arm_id,
                        "dpm": dpm_level,
                        "model": lbl,
                        "pp_tokens": pp,
                        "pp_reps": ppr,
                        "tg_tokens": tg,
                        "tg_reps": tgr,
                        "pp_tps": pp_tps,
                        "pp_std": pp_res.get("pp_std", 0.0),
                        "pp_tok_per_j": round(pp_tps / pp_w, 3) if pp_w > 0 else 0.0,
                        "pp_telem": pp_tel,
                        "tg_tps": tg_tps,
                        "tg_std": tg_res.get("tg_std", 0.0),
                        "tg_tok_per_j": round(tg_tps / tg_w, 3) if tg_w > 0 else 0.0,
                        "tg_telem": tg_tel,
                    }
                    llm_rows.append(row)
                    print(
                        f"  LLM {lbl:28s}: pp{pp}x{ppr}={pp_tps:7.2f}+-{row['pp_std']:4.1f} t/s "
                        f"({pp_w:5.1f}W, {pp_tel.get('gfxclk_mhz',0):5.0f}MHz, n={pp_tel.get('n_used_samples',0)}/{pp_tel.get('n_active_samples',0)}) | "
                        f"tg{tg}x{tgr}={tg_tps:6.2f}+-{row['tg_std']:4.2f} t/s "
                        f"({tg_w:5.1f}W, {tg_tel.get('gfxclk_mhz',0):5.0f}MHz, n={tg_tel.get('n_used_samples',0)}/{tg_tel.get('n_active_samples',0)})",
                        flush=True,
                    )
        finally:
            restored = set_dpm(dev, orig_dpm or "auto")
            print(f"\nRestored power_dpm_force_performance_level={restored}", flush=True)

    payload = {
        "order": [a[0] for a in arms],
        "initial_dpm": orig_dpm,
        "methodology": "Settled idle (>=5 s wait until gfx_act<=3%, 60x 20 Hz samples); 4.5 s steady-state microbenchmarks + multi-rep LLM bursts with 1.5 s active SMU head-trim.",
        "idle_samples": idle_rows,
        "microbenchmarks": micro_rows,
        "llm_workloads": llm_rows,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
