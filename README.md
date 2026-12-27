# AMD Strix Halo (`gfx1151`) Live-Silicon Microarchitecture & PMU Atlas

![Target](https://img.shields.io/badge/silicon-gfx1151%20%2B%20Zen%205-1e3a5f)
![Stack](https://img.shields.io/badge/ROCm-10.2%20%7C%20Linux%207.3.9-0f766e)
![Counters](https://img.shields.io/badge/GPU%20PMU-173%2F255%20live%20(13%20blocks)-2b6cb0)
![License](https://img.shields.io/badge/license-MIT-334155)

Direct live-silicon characterization of **AMD Strix Halo** (Ryzen AI Max+ 395, 16 Zen 5 cores, Radeon 8060S `gfx1151` 20 WGP / 40 CU, 2 MiB GL2, 32 MiB MALL, 128 GiB LPDDR5X-8000 unified memory) paired with a complete **ROCm 10.2 (`rocprofv3`) + Linux 7.3.9 Data Fabric (`amd_df`)** performance counter reference.

Every number in this repository comes from reproducible standalone HIP, C++, and Python microbenchmarks stored in [`probes/`](probes/) with raw JSON outputs in [`results/`](results/).

---

## Headline Findings

1. **Direct hardware 32 MiB MALL hit/miss counters discovered in `amd_df`:** Across the 16 Data Fabric Coherent Slaves (`CS 0..15`, 2 MiB MALL slice per CS), `event = 0x005 + k * 0x40` separates total CS 64-byte read beats (`umask = 0x20`) from true LPDDR5X DRAM misses (`umask = 0x08`) at `running_ratio = 1.00`. Cached `8` to `32 MiB` streams hit `98.7%` to `98.9%` in MALL (`818` to `930 GB/s`), `40` to `64 MiB` retain `68.7%` to `86.9%` hits (proving thrash-resistant replacement rather than LRU), and `16 MiB` non-temporal reads drop to `0.49%` MALL hit (`215.7 GB/s` DRAM).
2. **`dlc` (not `slc`) is the hardware MALL-bypass switch on `gfx1151`:** Streaming `64 MiB` with `global_load_b128 off dlc` or `__builtin_nontemporal_load` preserves `93.1%` to `103.2%` of a `16 MiB` hot buffer in MALL (`697` to `749 GB/s`), whereas `slc` without `dlc` evicts `100%` (`208 GB/s`). Normal `64 MiB` cached stores leave `32 MiB` of dirty lines in MALL and crush the next read to `95.4 GB/s`, while `__builtin_nontemporal_store` preserves `770.4 GB/s`. A 16-thread Zen 5 CPU stream evicts the GPU's MALL (`211.4 GB/s`), proving the 32 MiB MALL is physically shared between CPU and GPU.
3. **Exact GPU TLB geometry and 2 MiB PTE proof:** `hipMalloc` on Linux `7.3.9` maps true `2 MiB` GPU PTEs with **`UTCL1 = 128` entries (`256 MiB` reach, `35` to `49 ns`)** and **`UTCL2 = 1024` entries (`2 GiB` reach, `71` to `87 ns`; `149.3 ns` walk at `4 GiB`)**. `hipHostMalloc` and `hipHostRegister` miss `UTCL2` at `2 GiB` (`142` to `159 ns`). Contiguous 40-CU streaming hides `UTCL2` latency (`232.4 GB/s`), whereas `720 KiB` scattered writes collapse by `33.7x` to `6.9 GB/s`.
4. **True `2.90 GHz` WMMA peaks, `176`-VGPR flat plateau, and `8.26 TB/s` LDS model:** `WMMA FP16/BF16/IU8` peaks at `54.5` to `56.5 TFLOPS/TOPS` (`95.1%` of `59.4` architectural peak), `WMMA IU4` reaches `109.0 TOPS` (`91.8%` of `118.8`), `SUDOT4` reaches `29.2 TOPS`, and `VOPD` dual-issue FP32 reaches `22.8 TFLOPS`. `BF16 WMMA` holds `>= 97.5%` peak through `176 VGPRs` with zero 15 s STAPM droop (`131 W`, `75 C`) before a `228 B` spill at `192 VGPRs` halves throughput (`-50.5%`). `ds_read_b64` peaks at `8.258 TB/s` (beating `b128` at `7.471 TB/s`); `+8 B` padding restores `0.0%` conflicts.
5. **Fine-grain coherent UMA and Zen 5 AVX-512 crossover:** Coherent CPU-GPU atomic ping-pong achieves `846.3 ns` RTT (`423.2 ns` one-way, `19x` faster than `hipDeviceSynchronize`). One Zen 5 AVX-512 core beats GPU async launch up to `256 KiB` (`1.08` vs `3.74 us`) and beats GPU sync launch up to `1 MiB` (`4.84` vs `9.92 us`).
6. **Complete ROCm 10.2 13-block PMU & ATT/SQTT map:** All `255` raw hardware counters swept with `0` failures (`173/255` live), exact per-block slot limits measured, `77` undocumented `GCEA`/`GL1C`/`GL2C` counters decoded, ROCm Issue `#2352` confirmed fixed (`100.00%` exact `GL2C_EA_RDREQ_128B`), `SPI_*_CSN` zero-read root-caused to missing `SPI_DEBUG_CNTL.DEBUG_PIPE_SEL`, `SQ_WAIT_*` verified as 1-cycle (not 4-cycle) on `gfx1151`, and live `--att` (SQTT) verified on production `95B` LLM kernels.

---

## Visual Summary

### 1. Direct 32 MiB MALL Cliff (`amd_df`) & Selective `dlc` Bypass

![Figure 1: Strix Halo 32 MiB MALL Direct Data Fabric Cliff and Selective Cache-Policy Retention](assets/fig1_memory_mall_hierarchy.svg)

### 2. GPU TLB (`UTCL1` / `UTCL2`) Reach & 2 GiB GTT Allocators

![Figure 2: Radeon 8060S GPU TLB Reach and 2 GiB GTT Allocators](assets/fig2_gpu_tlb_architecture.svg)

### 3. Compute Roofline (`WMMA` / `SUDOT4` / `VOPD`), VGPR Cliff & LDS Bank Conflicts

![Figure 3: Compute Roofline, VGPR Spill Cliff, and LDS Bank-Conflict Cost Model](assets/fig3_compute_lds_roofline.svg)

### 4. Full-Stack Telemetry Blueprint (`ROCm 10.2` 13 GPU Blocks + `amd_df` + Zen 5 Host)

![Figure 4: Strix Halo Full-Stack Telemetry Architecture](assets/fig4_rocm102_pmu_map.svg)

---

## Repository Map

| Path | Contents |
|---|---|
| [`docs/SILICON_ATLAS.md`](docs/SILICON_ATLAS.md) | Logical microarchitecture reference (MALL, TLB, LDS, WMMA, UMA, 95B MoE LLM case study) |
| [`docs/PMU_REFERENCE_ROCM102.md`](docs/PMU_REFERENCE_ROCM102.md) | All 13 GPU blocks, exact slot limits, 77 decoded counters, `amd_df` MALL pair, ATT vs. PC sampling |
| [`docs/UPSTREAM_ISSUES_DRAFT.md`](docs/UPSTREAM_ISSUES_DRAFT.md) | Ready-to-file upstream documentation/bug reports for `ROCm/rocm-systems` and community wikis |
| [`REPRODUCE.md`](REPRODUCE.md) | Prerequisites and single-command execution guide for all probes and figure regeneration |
| [`probes/`](probes/) | Five standalone HIP/C++/Python microbenchmark suites (`probe_*.py`) |
| [`results/`](results/) | Six sanitized raw JSON datasets backing every table and figure |
| [`scripts/`](scripts/) | Deterministic SVG generator (`generate_figures.py`) and CI linter (`verify_repo.py`) |

---

## Quick Reproduction

```bash
export HSA_ENABLE_COREDUMP=0
sudo sysctl -w kernel.perf_event_paranoid=-1
sudo modprobe amd-uncore

python3 probes/probe_df_mall_counters.py
python3 probes/probe_mall_and_tlb.py
python3 probes/probe_lds_and_wmma.py
python3 probes/probe_uma_and_gaps.py
python3 probes/probe_pmu_rocm102.py

python3 scripts/generate_figures.py
python3 scripts/verify_repo.py
```

---

## Scope, Boundaries, and Provenance

- **Measured hardware:** Single retail Strix Halo workstation (AMD Ryzen AI Max+ 395, BIOS `1.07`, 128 GiB LPDDR5X-8000, Linux `7.3.9-1-MANJARO`, ROCm `10.2`, `power_dpm_force_performance_level=auto`). Board-specific PPT limits and BIOS AGESA versions may shift sustained clocks or `amd_umc` gating.
- **Not yet measured:** Controlled `DPM=high` vs. `DPM=auto` end-to-end LLM `AB/BA` power-vs-throughput delta, and XDNA 2 NPU bandwidth/latency (device `c7:00.1` is unbound on stock Manjaro due to missing `/lib/firmware/amdnpu`).
- **Disclosure:** Microbenchmark code, data parsing, figure generation, and documentation were authored with AI coding-agent assistance; every hardware claim was executed directly on physical silicon and checked against raw JSON outputs in `results/`.

---

## Citation

```bibtex
@misc{strix_halo_silicon_atlas_2026,
  title  = {AMD Strix Halo (gfx1151) Live-Silicon Microarchitecture and ROCm 10.2 PMU Atlas},
  author = {scientist42-lab},
  year   = {2026},
  url    = {https://github.com/scientist42-lab/strix-halo-silicon-atlas}
}
```
