#!/usr/bin/env python3
"""Open #1 Probe: Interleaved AB/BA (auto, high, high, auto) DPM power-vs-throughput sweep on gfx1151.

Always restores /sys/class/drm/card*/device/power_dpm_force_performance_level to 'auto' in a finally block.
Samples 264-byte binary gpu_metrics_v3_0 at 20 Hz (zero sudo) alongside:
  1) Standalone HIP microbenchmarks (16 MiB MALL read, 128 MiB DRAM read, BF16 WMMA compute)
  2) Optional llama-bench workloads when ATLAS_LLAMA_BENCH and ATLAS_DPM_MODELS are set
     (format: ATLAS_DPM_MODELS="label:path:pp:tg:reps;...").
"""
from __future__ import annotations

import glob
import json
import os
import re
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
#include <cstdint>
#include <cstdio>
#include <vector>

typedef short s16x16 __attribute__((ext_vector_type(16)));
typedef float f32x8 __attribute__((ext_vector_type(8)));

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
    if (tid == 0) out[0] = acc;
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
    if (threadIdx.x == 0 && blockIdx.x == 0) out[0] = c0[0] + c1[0] + c2[0] + c3[0];
}

int main(int argc, char ** argv) {
    int mode = (argc > 1) ? atoi(argv[1]) : 0; // 0=16M_MALL, 1=128M_DRAM, 2=WMMA_BF16
    float4 * d_buf = nullptr;
    float * d_out = nullptr;
    size_t bytes = (mode == 0) ? (16ULL << 20) : (128ULL << 20);
    if (mode < 2 && hipMalloc(&d_buf, bytes) != hipSuccess) return 2;
    if (hipMalloc(&d_out, 64) != hipSuccess) return 2;
    if (mode < 2) (void)hipMemset(d_buf, 0x3f, bytes);
    (void)hipDeviceSynchronize();

    hipEvent_t e0, e1;
    (void)hipEventCreate(&e0);
    (void)hipEventCreate(&e1);

    // Run ~1.2 s steady-state bursts so 20 Hz gpu_metrics captures steady-state clocks and power
    const int reps = (mode == 1) ? 40 : 25;
    std::vector<double> vals;
    for (int r = 0; r < reps + 4; ++r) {
        (void)hipEventRecord(e0);
        if (mode == 0) {
            k_read<<<320, 256>>>(d_buf, d_out, bytes / 16, 40);
        } else if (mode == 1) {
            k_read<<<320, 256>>>(d_buf, d_out, bytes / 16, 4);
        } else {
            k_wmma_bf16<<<640, 256>>>(d_out, 2048);
        }
        (void)hipEventRecord(e1);
        (void)hipEventSynchronize(e1);
        float ms = 0.0f;
        (void)hipEventElapsedTime(&ms, e0, e1);
        if (r >= 4) {
            if (mode == 0) vals.push_back((double)(bytes * 40ULL) / (ms * 1e6));
            else if (mode == 1) vals.push_back((double)(bytes * 4ULL) / (ms * 1e6));
            else {
                double flops = 640.0 * 8.0 * 4.0 * 2048.0 * 8192.0;
                vals.push_back(flops / (ms * 1e9));
            }
        }
    }
    std::sort(vals.begin(), vals.end());
    std::printf("MICRO mode=%d median=%.2f min=%.2f max=%.2f\n",
                mode, vals[vals.size() / 2], vals.front(), vals.back());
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


def sample_while(dev: Path, fn) -> tuple[Any, dict[str, float]]:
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

    # Filter to active GPU samples when available (ignores model-load idle time in llama-bench)
    active = [s for s in samples if s["gfx_act_pct"] >= 20.0]
    used = active if len(active) >= 3 else samples
    if not used:
        return res, {}
    return res, {
        "n_samples": len(samples),
        "n_active_samples": len(active),
        "gfxclk_mhz": round(statistics.mean(s["gfxclk_mhz"] for s in used), 1),
        "fclk_mhz": round(statistics.mean(s["fclk_mhz"] for s in used), 1),
        "uclk_mhz": round(statistics.mean(s["uclk_mhz"] for s in used), 1),
        "socket_power_w": round(statistics.mean(s["socket_power_w"] for s in used), 2),
        "gfx_power_w": round(statistics.mean(s["gfx_power_w"] for s in used), 2),
        "temp_gfx_c": round(statistics.mean(s["temp_gfx_c"] for s in used), 1),
    }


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
        elif row.get("n_gen", 0) > 0 and row.get("n_prompt", 0) == 0:
            res["tg_tps"] = round(float(row["avg_ts"]), 2)
    return res


def main() -> None:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    dev = find_drm_device()
    orig_dpm = (dev / "power_dpm_force_performance_level").read_text(encoding="utf-8").strip()
    arms = [("A1", "auto"), ("B1", "high"), ("B2", "high"), ("A2", "auto")]

    # Parse optional LLM workloads: label:path:pp:tg:reps
    llama_bench = os.environ.get("ATLAS_LLAMA_BENCH", "").strip()
    models_spec = os.environ.get("ATLAS_DPM_MODELS", "").strip()
    llm_jobs: list[tuple[str, str, int, int, int]] = []
    if llama_bench and models_spec and Path(llama_bench).is_file():
        for item in models_spec.split(";"):
            item = item.strip()
            if not item:
                continue
            lbl, mpath, pp_s, tg_s, rep_s = item.split(":")
            if Path(mpath).is_file():
                llm_jobs.append((lbl, mpath, int(pp_s), int(tg_s), int(rep_s)))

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
                time.sleep(0.5)
                idle_m = read_gpu_metrics_v3_0(dev)
                idle_rows.append({"arm": arm_id, "dpm": dpm_level, **idle_m})
                print(f"\n=== ARM {arm_id} (DPM={applied}) idle: gfx={idle_m['gfxclk_mhz']:.0f}MHz "
                      f"fclk={idle_m['fclk_mhz']:.0f}MHz sock={idle_m['socket_power_w']:.1f}W ===")

                for mode, mname, unit in [
                    (0, "read_16m_mall", "GB/s"),
                    (1, "read_128m_dram", "GB/s"),
                    (2, "wmma_bf16", "TFLOPS"),
                ]:
                    out_s, telem = sample_while(
                        dev,
                        lambda m=mode: subprocess.check_output([str(exe), str(m)], text=True, env=ENV),
                    )
                    kv = dict(p.split("=", 1) for p in out_s.strip().split()[1:] if "=" in p)
                    med = float(kv["median"])
                    row = {
                        "arm": arm_id,
                        "dpm": dpm_level,
                        "workload": mname,
                        "unit": unit,
                        "median": med,
                        "min": float(kv["min"]),
                        "max": float(kv["max"]),
                        **telem,
                    }
                    micro_rows.append(row)
                    print(f"  {mname:15s}: {med:7.2f} {unit:6s} | gfx={telem.get('gfxclk_mhz',0):6.1f}MHz "
                          f"fclk={telem.get('fclk_mhz',0):6.1f}MHz sock={telem.get('socket_power_w',0):5.1f}W "
                          f"gfxP={telem.get('gfx_power_w',0):5.1f}W T={telem.get('temp_gfx_c',0):4.1f}C")

                for lbl, mpath, pp, tg, reps in llm_jobs:
                    # Run pp and tg as separate llama-bench invocations so active telemetry matches each phase cleanly
                    pp_res, pp_tel = sample_while(
                        dev, lambda p=mpath, n=pp, r=reps: run_llama_bench_phase(llama_bench, p, n, 0, r)
                    )
                    tg_res, tg_tel = sample_while(
                        dev, lambda p=mpath, n=tg, r=reps: run_llama_bench_phase(llama_bench, p, 0, n, r)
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
                        "tg_tokens": tg,
                        "reps": reps,
                        "pp_tps": pp_tps,
                        "pp_tok_per_j": round(pp_tps / pp_w, 3) if pp_w > 0 else 0.0,
                        "pp_telem": pp_tel,
                        "tg_tps": tg_tps,
                        "tg_tok_per_j": round(tg_tps / tg_w, 3) if tg_w > 0 else 0.0,
                        "tg_telem": tg_tel,
                    }
                    llm_rows.append(row)
                    print(f"  LLM {lbl:20s}: pp{pp}={pp_tps:7.2f} t/s ({pp_w:5.1f}W, {pp_tel.get('gfxclk_mhz',0):6.0f}MHz) | "
                          f"tg{tg}={tg_tps:6.2f} t/s ({tg_w:5.1f}W, {tg_tel.get('gfxclk_mhz',0):6.0f}MHz)")
        finally:
            restored = set_dpm(dev, orig_dpm or "auto")
            print(f"\nRestored power_dpm_force_performance_level={restored}")

    payload = {
        "order": [a[0] for a in arms],
        "initial_dpm": orig_dpm,
        "idle_samples": idle_rows,
        "microbenchmarks": micro_rows,
        "llm_workloads": llm_rows,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_JSON}")


if __name__ == "__main__":
    main()
