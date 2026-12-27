# Status table

This register records the verification status of every claim in the repository,
what it depends on, which controls were run, and its weakest link.

## Rules

- **Established:** direct hardware counter calibration, compiled ISA output,
  kernel sysfs/struct verification, or arithmetic identity checked by
  `tools/check_project.py`, with both a positive and a negative control.
- **Observed:** timing, bandwidth, or counter measurement recorded on one
  retail Strix Halo workstation (BIOS 1.07, Linux 7.3.9, ROCm 10.2, `DPM=auto`).
  Observations do not automatically transfer across boards, AGESA versions, or
  DPM policies.
- **Open:** unmeasured, partially isolated, or awaiting replication on a second
  machine.

A claim carries the status of its weakest step. If an underlying probe, counter
definition, or control fails on recheck, every row that depends on it is
downgraded in the same commit.

## Claims

| ID | Claim | Status | Depends on | Controls | Weakest link / scope limit |
| --- | --- | --- | --- | --- | --- |
| C01 | `amd_df` `0x005+k*0x40` separates pre-MALL CS reads (`um=0x20`) from LPDDR5X misses (`um=0x08`) at `rr=1.00`. | Established | `probe_df_mall_counters.py`, `df_mall_direct_counters.json` | 8..32 MiB cached (98.8% hit) vs. 16 MiB NT (0.49% hit) | DF 4.5 specific; not re-checked on other BIOS revisions. |
| C02 | 32 MiB MALL replacement is thrash-resistant at 40..64 MiB (68.7..86.9% hit) and collapses by 128 MiB (0.65%). | Observed | C01, `df_mall_direct_counters.json` | 32 MiB (98.8%) vs. 128 MiB (0.65%) | Sequential scan pattern only; random-access residency differs. |
| C03 | `amd_df` 8-PMC `0x01F:0xFFF` measures LPDDR5X writes (211.85 GB/s) and `GCM0..7`/`CCM0..1` match CS totals within 0.2..0.6%. | Established | `probe_df_mall_counters.py`, `df_mall_direct_counters.json` | Read-only (0.00 GB/s `GCM_W`) vs. write-only (0.06 GB/s `GCM_R`) | Two consecutive 8-PMC passes assume symmetric 16-CS address striping. |
| C04 | `hipcc` (ROCm 10.2, `gfx1151`) compiles `__builtin_nontemporal_load` to `slc dlc` and `_store` to `glc slc dlc`. | Established | `probe_mall_and_tlb.py`, `mall_bypass_and_gpu_tlb.json` | Cached load (`off`, no modifiers) vs. NT load (`off slc dlc`) | Tied to ROCm 10.2 LLVM backend; future compilers may change modifiers. |
| C05 | On `gfx1151`, `dlc` is hit-on-hit and no-allocate-on-miss (636.5 GB/s on hot 16 MiB, 235.6 GB/s on clean-flushed 64 MiB, 93..107% hot retention); cached writes dirty MALL (95.4 GB/s next read); CPU streams evict GPU MALL (211.4 GB/s). | Observed | C04, `mall_bypass_and_gpu_tlb.json` | Control (732.6 GB/s) vs. cached (216.7 GB/s); separate 128 MiB flush drops NT interferer 281.8 -> 235.6 GB/s | Original 15-arm run flushed with `d_int` (explained by control table); ARM14 PMC pass did not re-run CPU interferer. |
| C06 | `UTCL2` has 1024 entries (2 GiB reach at 2 MiB pages), adding +27..31 ns pure page-walk latency at 4 GiB (`GL1 = GL2 = 0%` coherent control); on cached `hipMalloc`, 2 MiB-stride aliasing also drops `GL1` at 512 MiB and `GL2` (`99% -> 48%`) at 4 GiB. | Established (2 GiB UTCL2) / Observed (ns) | `probe_mall_and_tlb.py`, `probe_gtt_coherence_gap.py`, `gtt_coherence_gap.json` | Coherent `0% GL1/GL2` arms isolate pure `UTCL2` step (`0.6% -> 18.8%` busy) | Single-thread serial chase; multi-CU contention adds queuing delay. |
| C07 | Verified 2048 MiB 2 MiB THP cuts `hipHostRegister` `UTCL2` busy 24.7x (98.8% to 4.0%), cuts IOMMU misses 33x, and lifts coalesced scatter +26%; the remaining 57.5 ns 2 GiB chase gap vs. `hipMalloc` is coherent `MTYPE` cache bypass (`0.0%` GL1/GL2), eliminated by `hipHostMallocNonCoherent` (`99.0%` GL2, 77.4 ns). | Established (THP & MTYPE) / Observed (BW) | `probe_mall_and_tlb.py`, `probe_gtt_coherence_gap.py`, `gtt_coherence_gap.json` | `/proc/self/smaps` 2048/4096 MiB vs. 0 MiB; `hipHostMallocDefault` (`0%` GL2) vs. `NonCoherent` (`99%` GL2) | `hipHostRegister` lacks a public non-coherent flag in standard HIP API; userptr mappings stay GPU-uncached. |
| C08 | On 32-bank LDS, `ds_read_b64` peaks at 8.258 TB/s (> `b128` 7.471 > `b32` 4.380) and `+4/+8/+16 B` padding drives conflicts to 0.0%. | Observed (BW) / Established (0% BC) | `probe_lds_and_wmma.py`, `lds_and_wmma_roofline.json` | Stride-1 & padded (0.0% BC) vs. stride 2..32 (49.8..96.9% BC) | Read-only 16 KiB/WG microkernel. |
| C09 | At 2.90 GHz (zero 15 s STAPM droop at 131 W, 75 C), WMMA hits 91.8..95.1% of peak and stays flat through 176 VGPRs before spilling 228 B (-50.5%) at 192 VGPRs. | Observed | `probe_lds_and_wmma.py`, `lds_and_wmma_roofline.json` | `VOPD` 100% vs. `SUDOT4` 0% dual-issue; 0 B vs. 228 B scratch | Thermal and STAPM stability depend on board PPT limit and cooling. |
| C10 | At `N = K = 3072`, LDS-tiled `WMMA-IU8` beats tiled `SUDOT4` from `M = 16` (`2.24x` at `M = 128`, no `M >= 64` collapse), `rocBLAS` INT8 leads all INT8 kernels (`M = 1..256`, up to 40.1 TOPS), and `hipBLASLt` BF16 beats `rocBLAS` BF16 by `1.63x..1.86x` across `M = 2..64` (where `rocBLAS` hits a 3.9x cliff). | Established (correctness) / Observed (ms) | `probe_tiled_gemm_crossover.py`, `tiled_gemm_crossover.json` | Exact CPU ref (`max_abs_err = 0`) + 1-weight corruption negative control (`err = 3`) | `3072x3072` weights fit in 32 MiB MALL; cold multi-layer DRAM-bound sweeps shift absolute times. |
| C11 | Coherent UMA atomic ping-pong takes 423.2 ns one-way; one Zen 5 AVX-512 core beats full GPU `atomicAdd` reduction up to 256 KiB cold from DRAM and 1 MiB warm (async). | Observed | `probe_uma_and_gaps.py`, `uma_coherence_and_special_pmus.json` | Verified payload 2201.0; warm vs. 192 MiB cold-DRAM pool with barrier | Fused GPU reductions without cross-block `atomicAdd` or launch cost shift crossover down. |
| C12 | ROCm 10.2 exposes 255 raw `gfx1151` counters (185 live, 70 zero classified), fixes #2352 (`GL2C_EA_RDREQ_128B` 100.00% exact), and counts `SQ_WAIT_*` in 1-cycle units. | Established | `probe_pmu_rocm102.py`, `pmu_rocm102_audit.json`, `pmu_255_catalog.json` | Exact 64/128/256 MiB byte controls; 4x scaling exceeds 100% (263%) | 52 of 77 blank-YAML counters rely on AMD naming inference (tagged in catalog). |
| C13 | In ROCm 10.2 `config.yaml`, `LdsLatency` is live (517.48 cyc via `accumulate`), `SIMD_UTILIZATION` is a 0..1 fraction (0.996), and `ALUStalledByLDS` has a `(4/B)` batch-count bug. | Established | `uma_coherence_and_special_pmus.json`, `pmu_255_catalog.json` | Individual `rocprofv3` passes against raw `SQ_WAIT_INST_LDS / SQ_WAVE_CYCLES` | Verified on ROCm 10.2 `config.yaml`; check after ROCm upgrades. |
| C14 | All 14 `SPI_*_CSN` counters read 0 because `aqlprofile` does not program `SPI_DEBUG_CNTL.DEBUG_PIPE_SEL`; `--pc-sampling`, `--replay-mode kernel`, and `--spm` fail on `gfx1151`. | Established | `pmu_rocm102_audit.json`, `uma_coherence_and_special_pmus.json` | `SPI_BUSY` live vs. all 14 `CSN` = 0; `--att` `rc=0` vs. kernel replay `rc=-6` | Specific to ROCm 10.2 and `librocprof-trace-decoder.so.0.2.2`. |
| C15 | `gpu_metrics_v3_0` (264 B, zero sudo), `amd_l3`, `amd_iommu_0`, `ibs_*`, and RAPL `power` work on Linux 7.3.9; `amd_umc_0..15` read 0 and XDNA 2 NPU lacks `/lib/firmware/amdnpu`. | Established | `probe_pmu_rocm102.py`, `pmu_rocm102_audit.json` | Struct size 264 B matches `rocm-smi`; RAPL matches `hwmon` within 1.4% | `amd_umc` gating and NPU firmware vary by BIOS and Linux distribution. |
| C16 | On `NemoChonk-95B` (`llama.cpp`, ROCm 10.2), `tg16` has 9.3% `<10 us` dispatch gaps, `MTP` has 20.1% eager gaps, `pp512` has 2.00B LDS conflict cycles, and ATT stalls concentrate 98.8..99.4% on `s_waitcnt vmcnt(2)`. | Observed | `nemochonk_95b_forensics.json` | Separate unperturbed `--kernel-trace` vs. `GGML_CUDA_DISABLE_GRAPHS=1` `--pmc` | Single model, single `llama.cpp` revision; heavy PMC pass required disabling HIP graphs. |
| C17 | In an AB/BA sweep (`auto, high, high, auto`), `DPM=high` adds +17.9..22.9 W idle power, gives 0% gain on sustained microbenchmarks, slows LLM prefill (-2.7% on 30B at +10.7 W), and stabilizes short decode bursts (+4.2% mean on 30B `tg64`, +11.7% mean on 95B `tg16`). | Observed | `probe_dpm_abba.py`, `dpm_abba_sweep.json` | Interleaved `A1/B1/B2/A2` with sustained microbenchmark controls; `DPM=auto` restored | `gpu_metrics_v3_0` has a ~1..2 s SMU smoothing lag; 95B used `r = 1` with high variance. |
| C18 | Independent second-machine replication across a different Strix Halo board / BIOS. | Open | none | Same `probes/` suite + `tools/check_project.py` | Single retail workstation measured so far. |
