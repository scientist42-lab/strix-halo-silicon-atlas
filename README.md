# AMD Strix Halo (`gfx1151`) Live-Silicon Microarchitecture & PMU Atlas

![Target](https://img.shields.io/badge/silicon-gfx1151%20%2B%20Zen%205-1e3a5f)
![Stack](https://img.shields.io/badge/ROCm-10.2%20%7C%20Linux%207.3.9-0f766e)
![Counters](https://img.shields.io/badge/GPU%20PMU-185%2F255%20live%20(13%20blocks)-2b6cb0)
![License](https://img.shields.io/badge/license-MIT-334155)

Direct live-silicon characterization of **AMD Strix Halo** (Ryzen AI Max+ 395, 16 Zen 5 cores, Radeon 8060S `gfx1151` 20 WGP / 40 CU, 2 MiB GL2, 32 MiB MALL, 128 GiB LPDDR5X-8000 unified memory) paired with an exhaustive **ROCm 10.2 (`rocprofv3`) + Linux 7.3.9 Data Fabric (`amd_df`)** performance counter reference.

Every metric in this repository comes from standalone HIP, C++, and Python microbenchmarks in [`probes/`](probes/) backed by raw JSON datasets in [`results/`](results/).

---

## Hardware At-a-Glance (Measured on Live Silicon)

| Subsystem | Verified Hardware Law (`gfx1151` + Zen 5) | Measured Result | Evidence |
|---|---|---:|---|
| **32 MiB MALL (`amd_df`)** | Direct R/W + MALL counters across 16 CS (`0x005:0x20/0x08`, `0x01F:0xFFF`) + `GCM`/`CCM` (8 PMCs, `rr=1.00`) | `98.8%` hit (`818` to `930 GB/s`) up to `32 MiB`; `68.7%` at `64 MiB` | [`df_mall_direct_counters.json`](results/df_mall_direct_counters.json) |
| **MALL Bypass & Sharing** | `dlc` (not `slc`) bypasses MALL; cached writes dirty MALL; Zen 5 CPU shares the same 32 MiB MALL | `dlc`/NT retains `93` to `107%` (`697` to `770 GB/s`); cached write drops next read to `95.4 GB/s` | [`mall_bypass_and_gpu_tlb.json`](results/mall_bypass_and_gpu_tlb.json) |
| **GPU TLB (`hipMalloc` & THP)** | `hipMalloc` gets true `2 MiB` GPU PTEs; aligned `2 MiB` THP + `hipHostRegister` cuts `UTCL2` `24.7x` (`99% -> 4%`) and IOMMU misses `33x` | `UTCL1 = 128` (`256 MiB`), `UTCL2 = 1024` (`2 GiB`, `83 ns` vs. `141` to `146 ns`); coalesced scatter `70.1` vs. `54.6 GB/s` | [`mall_bypass_and_gpu_tlb.json`](results/mall_bypass_and_gpu_tlb.json) |
| **LDS (`32` banks x `4 B`)** | `ds_read_b64` beats `b128` and `b32`; stride padding (`+4/+8/+16 B`) restores `0.0%` conflict | `8.26 TB/s` (`b64`) > `7.47 TB/s` (`b128`) > `4.38 TB/s` (`b32`) | [`lds_and_wmma_roofline.json`](results/lds_and_wmma_roofline.json) |
| **Compute Roofline (`2.90 GHz`)** | Sustained `2899 MHz` with zero 15 s STAPM droop (`131 W`, `75 C`); flat occupancy through `176 VGPRs` | `109.0 TOPS` IU4, `56.5 TF/s` BF16 (`95.1%`), `29.2 TOPS` SUDOT4, `22.8 TF/s` VOPD; `192 VGPRs` `-50.5%` | [`lds_and_wmma_roofline.json`](results/lds_and_wmma_roofline.json) |
| **Small-Batch GEMM** | `WMMA-IU8` beats `SUDOT4` starting at `M = 8` (`N = K = 3072`) | `1.05x` at `M = 8`, `1.65x` at `M = 16`, `2.13x` at `M = 32` | [`lds_and_wmma_roofline.json`](results/lds_and_wmma_roofline.json) |
| **Coherent UMA & AVX-512** | System-scope atomic ping-pong beats `hipDeviceSynchronize` by `19x`; Zen 5 1T beats GPU full reduction (both warm and cold DRAM) | `423.2 ns` one-way handoff; CPU wins `<= 256 KiB` cold DRAM / `<= 1 MiB` warm (async) | [`uma_coherence_and_special_pmus.json`](results/uma_coherence_and_special_pmus.json) |
| **ROCm 10.2 GPU PMUs** | 13 blocks swept (`0` errors); `77` blank YAML counters resolved; `24` derived metrics live-tested (`ALUStalledByLDS` `4/B` bug, `LdsLatency` live) | `185 / 255` verified live (`182` base + `3` targeted); ATT/SQTT live; PC sampling unsupported | [`pmu_255_catalog.json`](results/pmu_255_catalog.json) |
| **95B MoE LLM Forensics** | 13-block PMU + live ATT on `NemoChonk-95B` (`54 GB` GGUF, `llama.cpp`) | `tg16`: `9.3%` `<10 us` gaps; `MTP`: `20.1%` eager gaps; `pp512`: `2.00B` LDS conflicts; ATT: `99.4%` `vmcnt(2)` | [`nemochonk_95b_forensics.json`](results/nemochonk_95b_forensics.json) |

---

## Five Kernel Engineering Laws for Strix Halo (`gfx1151`)

1. **Protect the 32 MiB MALL with `dlc` and non-temporal stores:** Mark cold streaming weight reads with `__builtin_nontemporal_load` (`dlc` bit, not `slc`) and large temporary write-only buffers with `__builtin_nontemporal_store`. Doing so preserves `697` to `770 GB/s` hot-buffer throughput instead of evicting MALL (`208 GB/s`) or stalling the next read behind `32 MiB` of dirty writebacks (`95.4 GB/s`). Avoid large concurrent CPU memory streams during GPU decode because CPU and GPU share the same 32 MiB MALL.
2. **Allocate multi-GB GPU buffers with `hipMalloc` (or 2 MiB-aligned THP for `hipHostRegister`) and coalesce writes:** `hipMalloc` obtains true `2 MiB` GPU PTEs (`2 GiB` `UTCL2` reach at `83.2 ns`, `1.0%` `UTCL2` busy). Aligning `mmap` to `2 MiB` with `MADV_HUGEPAGE` cuts `hipHostRegister` `UTCL2` busy `24.7x` (`98.8%` to `4.0%`), cuts IOMMU misses `33x`, and lifts coalesced `720 KiB` scatter `+26%` (`54.6` to `68.7 GB/s`; `70.1 GB/s` on `hipMalloc`), whereas uncoalesced `16 B/thread` scatter drops to `19.9 GB/s`.
3. **Use `ds_read_b64` with `+8 B` stride padding for LDS-heavy kernels:** `ds_read_b64` reaches `8.26 TB/s` (beating `b128` at `7.47 TB/s`), and minimal stride padding (`+4 B` / `+8 B` / `+16 B`) drives bank conflicts to `0.0%`. On `NemoChonk-95B` `pp512`, unpadded `mul_mat_q<MXFP4>` and `<Q8_0>` tiles alone account for `99.8%` of `2.00 billion` LDS bank-conflict cycles.
4. **Stay at or below `176` VGPRs on WMMA kernels and switch from `SUDOT4` at `M = 8`:** `BF16 WMMA` throughput stays flat (`55.1` to `56.5 TFLOPS`) through `176` VGPRs (`0 B` scratch) before spilling `228 B` at `192` VGPRs (`-50.5%`). For untiled INT8 GEMMs, keep `SUDOT4` at `M <= 4` and switch to `WMMA-IU8` from `M = 8` upward.
5. **Keep small reductions on Zen 5 AVX-512 and use coherent atomics for tight handoffs:** Against a full GPU scalar reduction (`atomicAdd`), one Zen 5 AVX-512 core wins up to `256 KiB` even **cold from DRAM** (`6.45` vs. `19.66 us` async) and up to `1 MiB` warm (`4.72` vs. `20.07 us` async). When CPU and GPU must synchronize per step, coherent UMA atomics take `423 ns` one-way (`19x` faster than `hipDeviceSynchronize`).

---

## Visual Atlas

### 1. Direct 32 MiB MALL Cliff (`amd_df`) & Selective `dlc` Bypass

Across the 16 Data Fabric Coherent Slaves, `event = 0x005 + k * 0x40` separates total CS 64-byte read beats (`umask = 0x20`) from LPDDR5X DRAM misses (`umask = 0x08`) with zero multiplexing (`rr = 1.00`). Sequential scans at `40` to `64 MiB` retain `68.7%` to `86.9%` hits (proving thrash-resistant replacement rather than LRU), while `dlc` and non-temporal loads/stores preserve `93%` to `107%` of a hot `16 MiB` working set.

![Figure 1: Strix Halo 32 MiB MALL Direct Data Fabric Cliff and Selective Cache-Policy Retention](assets/fig1_memory_mall_hierarchy.svg)

<details>
<summary>Copyable recipe: Measure live 32 MiB MALL hit rate via Linux <code>amd_df</code></summary>

```bash
sudo sysctl -w kernel.perf_event_paranoid=-1
sudo modprobe amd-uncore

# Sample CS 0..15 in 8-PMC passes (zero multiplexing, rr=1.00 on DF 4.5):
#   Pre-MALL Total CS 64B reads : amd_df/event=0x005+k*0x40,umask=0x20/
#   Post-MALL LPDDR5X reads     : amd_df/event=0x005+k*0x40,umask=0x08/
#   LPDDR5X DRAM 64B writes     : amd_df/event=0x01F+k*0x40,umask=0xFFF/
#   Per-master GPU (GCM0..7)    : amd_df/event=0x41F+k*0x40,umask=0xFFE(R)/0xFFF(W)/
#   Per-master CPU (CCD0/CCD1)  : amd_df/event=0x61E / 0x65E,umask=0xFFE(R)/0xFFF(W)/
#   Hardware MALL Hit Rate      : 1 - sum(um=0x08) / sum(um=0x20)
python3 probes/probe_df_mall_counters.py
```

</details>

### 2. GPU TLB (`UTCL1` / `UTCL2`) Reach & 2 GiB GTT Allocators

A randomized `2 MiB`-stride pointer chase touches at most `256 KiB` of data (100% GL2-resident) across a `4 GiB` virtual address span, isolating pure `UTCL1` (`128` entries = `256 MiB`, `35` to `49 ns`), `UTCL2` (`1024` entries = `2 GiB`, `71` to `87 ns`), and GPU page-table walk (`4 GiB`, `149.3 ns`) cliffs on `hipMalloc`.

![Figure 2: Radeon 8060S GPU TLB Reach and 2 GiB GTT Allocators](assets/fig2_gpu_tlb_architecture.svg)

### 3. Compute Roofline (`WMMA` / `SUDOT4` / `VOPD`), VGPR Cliff & LDS Bank Conflicts

At sustained `2.90 GHz` (`131.1 W`, `75.0 C`, zero 15 s STAPM droop), `WMMA` reaches `91.8%` to `95.1%` of silicon peak (`109.0 TOPS` IU4, `56.5 TFLOPS` BF16) with a flat register plateau through `176 VGPRs`. On the `32`-bank LDS, `ds_read_b64` peaks at `8.26 TB/s` and `+8 B` padding removes bank conflicts completely.

![Figure 3: Compute Roofline, VGPR Spill Cliff, and LDS Bank-Conflict Cost Model](assets/fig3_compute_lds_roofline.svg)

### 4. Full-Stack Telemetry Blueprint (`ROCm 10.2` 13 GPU Blocks + `amd_df` + Zen 5 Host)

All `255` raw GPU counters across `13` blocks were swept with `0` errors (`182 / 255` live on base workloads, `185 / 255` with targeted write/atomic/DP/transcendental kernels), exact per-block PMC slot limits were mapped, `77` undocumented `config.yaml` counters were decoded, `SQ_WAIT_*` units were corrected from 4-cycle to 1-cycle, and ROCm Issue `#2352` was verified fixed (`100.00%` exact `GL2C_EA_RDREQ_128B`).

![Figure 4: Strix Halo Full-Stack Telemetry Architecture](assets/fig4_rocm102_pmu_map.svg)

<details>
<summary>Copyable recipe: Safe <code>rocprofv3</code> PMU and ATT (SQTT) commands on <code>gfx1151</code></summary>

```bash
export HSA_ENABLE_COREDUMP=0

# 1. Exact kernel timings, VGPR/LDS/Scratch, and inter-kernel dispatch gaps (zero perturbation):
rocprofv3 --kernel-trace --hip-graph-trace --output-format csv json -- <cmd>

# 2. Heavy multi-block PMC pass (disable HIP graphs to prevent KFD rc=-6 hang on gfx1151):
GGML_CUDA_DISABLE_GRAPHS=1 rocprofv3 --pmc GRBM_COUNT GRBM_GUI_ACTIVE GRBM_UTCL2_BUSY \
  GL2C_HIT GL2C_MISS GL2C_EA_RDREQ_128B GCEA_SARB_BUSY GCEA_SARB_STALLED \
  SQ_WAVE_CYCLES SQ_WAIT_ANY SQ_WAIT_CNT_VMVS SQC_LDS_BANK_CONFLICT -- <cmd>

# 3. Live per-instruction stall profiling via ATT/SQTT (replacement for unsupported PC sampling):
rocprofv3 --att --att-target-cu 0 --kernel-include-regex "mul_mat_vec_q" \
  --kernel-iteration-range "[2-2]" -- <cmd>
```

</details>

### 5. Fine-Grain UMA / Zen 5 AVX-512 Crossover & `NemoChonk-95B` Forensics

Coherent CPU-GPU atomics complete a round trip in `846.3 ns` (`423.2 ns` one-way), while single-core Zen 5 AVX-512 beats full GPU scalar reduction up to `256 KiB` cold from DRAM and up to `1 MiB` warm (async). Applying the full telemetry stack to `NemoChonk-95B` (`54 GB` GGUF) isolates `9.3%` `<10 us` AQL gaps in `tg16`, `20.1%` eager gaps in `MTP`, `2.00B` LDS bank-conflict cycles in `pp512`, and `98.8%` to `99.4%` ATT stall concentration on single `s_waitcnt vmcnt(2)` instructions.

![Figure 5: Fine-Grain UMA / Zen 5 AVX-512 Crossover and 95B MoE LLM Hardware Forensics](assets/fig5_uma_and_llm_forensics.svg)

---

## Repository Map

| Path | Contents |
|---|---|
| [`docs/SILICON_ATLAS.md`](docs/SILICON_ATLAS.md) | Logical microarchitecture reference (MALL, TLB, LDS, WMMA, UMA, 95B MoE LLM case study) |
| [`docs/PMU_REFERENCE_ROCM102.md`](docs/PMU_REFERENCE_ROCM102.md) | All 13 GPU blocks, slot limits, 77 decoded counters, `amd_df` MALL pair, ATT vs. PC sampling |
| [`docs/ALL_255_COUNTERS.md`](docs/ALL_255_COUNTERS.md) | Complete catalog of all 255 raw `gfx1151` counters (with zero taxonomy) + 24 audited derived metrics |
| [`docs/UPSTREAM_ISSUES_DRAFT.md`](docs/UPSTREAM_ISSUES_DRAFT.md) | Ready-to-file upstream PR and bug report drafts for `ROCm/rocm-systems` and community wikis |
| [`REPRODUCE.md`](REPRODUCE.md) | Prerequisites and single-command execution guide for all probes and artifact regeneration |
| [`probes/`](probes/) | Five standalone HIP/C++/Python microbenchmark suites (`probe_*.py`) |
| [`results/`](results/) | Seven sanitized raw JSON datasets backing every table, catalog, and figure |
| [`scripts/`](scripts/) | Deterministic figure (`generate_figures.py`), catalog (`generate_counter_catalog.py`), and CI (`verify_repo.py`) scripts |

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
python3 scripts/generate_counter_catalog.py
python3 scripts/verify_repo.py
```

---

## Scope, Boundaries, and Provenance

- **Measured hardware:** Single retail Strix Halo workstation (AMD Ryzen AI Max+ 395, BIOS `1.07`, 128 GiB LPDDR5X-8000, Linux `7.3.9-1-MANJARO`, ROCm `10.2`, `power_dpm_force_performance_level=auto`). Board-specific PPT limits and BIOS AGESA versions may shift sustained clocks or `amd_umc` gating.
- **Not yet measured:** Controlled `DPM=high` vs. `DPM=auto` end-to-end LLM `AB/BA` power-vs-throughput delta, and XDNA 2 NPU bandwidth/latency (PCI device `c7:00.1` is unbound on stock Manjaro due to missing `/lib/firmware/amdnpu`).
- **Methodological notes:** Audit resolutions (2 MiB-aligned THP verification, coalesced vs. uncoalesced TLB separation, warm + cold CPU barrier & full GPU reduction) and remaining scope boundaries (`E4b` untiled GEMM, `DPM=auto` clock scaling) are documented in [`docs/SILICON_ATLAS.md`](docs/SILICON_ATLAS.md#7-methodological-notes-and-audit-resolutions).
- **Disclosure:** Microbenchmark harnesses, parsing scripts, vector figures, and documentation were authored with AI coding-agent assistance; every hardware claim was executed directly on physical silicon and checked against raw JSON outputs in `results/`.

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
