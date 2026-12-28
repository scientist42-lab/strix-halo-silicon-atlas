# strix-halo-silicon-atlas · AMD Strix Halo (`gfx1151`) measurements and PMUs

[![Verify](https://github.com/scientist42-lab/strix-halo-silicon-atlas/actions/workflows/verify.yml/badge.svg)](https://github.com/scientist42-lab/strix-halo-silicon-atlas/actions/workflows/verify.yml)
![Silicon: Strix Halo gfx1151](assets/badges/silicon.svg)
![Stack: ROCm 10.2 | Linux 7.3.9](assets/badges/stack.svg)
![PMUs: 185/255 live](assets/badges/pmus.svg)
[![License: MIT](assets/badges/license.svg)](LICENSE)

**Work in progress.** Measurements and probes are actively updated as follow-up
controls and second-machine checks land. For the current scope and verification
status of every claim see the [status table](docs/status.md), which separates
exact hardware counter and ISA checks from single-machine timings and open
questions.

How does data actually move across AMD Strix Halo's shared memory hierarchy,
and which hardware counters measure it accurately? This repository contains
standalone HIP, C++, and Python probes, archived JSON runs, and counter audits
for the AMD Ryzen AI Max+ 395 (16 Zen 5 cores, Radeon 8060S `gfx1151` GPU with
40 Compute Units, 2 MiB GPU L2, 32 MiB MALL, and 128 GiB LPDDR5X-8000 unified
memory) on Linux 7.3.9 and ROCm 10.2.

On a discrete GPU, L2 misses go straight to private VRAM. On Strix Halo, GPU L2
misses cross the package Data Fabric into a **32 MiB MALL** (Memory-Attached
Last-Level) cache shared with the Zen 5 CPU before reaching LPDDR5X. A normal
cached read of a 16 MiB buffer runs at 986.8 GB/s with a 98.8% MALL hit rate;
reading the exact same buffer with `__builtin_nontemporal_load` drops the
hardware MALL hit rate to 0.5% and sends 215.7 GB/s to LPDDR5X. GPU cache
counters (`GL2C_EA_RDREQ_DRAM`) sit upstream of MALL and cannot tell those two
regimes apart; the Linux Data Fabric PMU (`amd_df`) can.

[Read the background](docs/background.md) · [Browse findings](docs/findings.md) · [Choose an open question](docs/next.md) · [Contribute](CONTRIBUTING.md)

## Run a first check

From the repository root, with Git and Python 3.10+ (standard library only, no
GPU required), run the offline integrity check:

```bash
python3 -I tools/check_project.py
```

This checks relative file links across all tracked guides, rebuilds all fifteen
published measurement tables in [docs/findings.md](docs/findings.md) verbatim
from `results/*.json`, verifies the 255-counter catalog against the raw audit,
runs positive and negative unit tests in `tests/`, and checks GFM tables, SVGs,
and Python syntax. A successful exit confirms that the tables and figures match
the archived runs; it does not reproduce timings on another machine.

To re-run the live-silicon probes on a Strix Halo host (ROCm 10.2 and
`amd-uncore`), follow [REPRODUCE.md](REPRODUCE.md).

## What the evidence says

| Question | Current answer | Evidence |
| --- | --- | --- |
| Can Linux `amd_df` measure the 32 MiB MALL directly? | Yes. Across 16 Coherent Slaves (`0x005+k*0x40`, `rr = 1.00`), `um=0x20` counts total reads and `um=0x08` counts LPDDR5X misses (`98.8%` hit up to 32 MiB; `68.7%` at 64 MiB; `0.5%` on non-temporal). Eight PMCs/pass also capture DRAM writes (`0x01F:0xFFF`) and per-master GPU `GCM` / CPU `CCM` traffic. | [Findings §1](docs/findings.md#1-can-linux-data-fabric-counters-measure-the-32-mib-mall-directly) · [JSON](results/df_mall_direct_counters.json) |
| Which cache bit keeps streaming traffic out of MALL? | `dlc`, not `slc`. `hipcc` emits `slc dlc` for `__builtin_nontemporal_load` and `glc slc dlc` for `_store`. On `gfx1151`, `dlc` is hit-on-hit and no-allocate-on-miss (636.5 GB/s on hot 16 MiB, 93% to 107% hot retention). Because `slc` also bypasses GL2 (`1.87x` EA, `6.47%` GL2 on 1.5 MiB 2-pass reuse, though L0 still hits at `1.00x` EA), ISA `dlc` alone is required to keep GL2 reuse (`42.9%` GL2, `1.08x` EA) alongside MALL protection (`729.5 GB/s`). Cached writes drop the next read to 95.4 GB/s; a 128 MiB CPU stream evicts GPU MALL to 211.4 GB/s. | [Findings §2](docs/findings.md#2-which-cache-modifier-keeps-streaming-traffic-out-of-mall) · [JSON](results/coherence_escape_and_slc_refetch.json) |
| How large are the GPU TLBs, and why did `hipHostRegister` trail `hipMalloc`? | Coherent `0% GL1/GL2` controls isolate a pure +27..31 ns `UTCL2` 1024-entry (2 GiB) page-walk step at 4 GiB. Verified 2 MiB THP cuts `hipHostRegister` `UTCL2` busy 24.7x (98.8% to 4.0%), cuts IOMMU misses 33x, and lifts coalesced scatter +26%. The remaining 57.5 ns chase gap is coherent `MTYPE` disabling GPU `GL1`/`GL2` caching (`0.0%` hits); on ROCm 10.2, `hipHostMallocNonCoherent` (`98.9..99.0%` GL2), `hipHostRegisterReadOnly` (`94.5..95.3%` GL2), and `hipMallocManaged` + `hipMemAdviseSetCoarseGrain` (`97.3%` GL2) all restore full GL2 caching and match `hipMalloc`. | [Findings §3](docs/findings.md#3-how-large-are-utcl1-and-utcl2-and-how-do-gtt-allocators-differ) · [JSON](results/coherence_escape_and_slc_refetch.json) |
| What do LDS bank conflicts cost across `b32`, `b64`, and `b128`? | `ds_read_b64` peaks at 8.258 TB/s, ahead of `b128` (7.471) and `b32` (4.380). Minimal stride padding (`+4`, `+8`, `+16 B`) drives conflicts to 0.0%. Read-only 16 KiB/WG microkernel. | [Findings §4](docs/findings.md#4-what-do-lds-bank-conflicts-cost-across-b32-b64-and-b128) · [JSON](results/lds_and_wmma_roofline.json) |
| Where are the WMMA peaks, VGPR cliff, and tiled GEMM crossovers? | At 2.90 GHz (zero 15 s STAPM droop at 131 W, 75 C on this board), WMMA hits 91.8% to 95.1% of peak (109.0 TOPS IU4, 56.5 TFLOPS BF16) and stays flat through 176 VGPRs before spilling 228 B (-50.5%) at 192 VGPRs. At `N = K = 3072`, LDS-tiled `WMMA-IU8` beats tiled `SUDOT4` from `M = 16` (2.24x at `M = 128`), `rocBLAS` INT8 leads INT8 (`M = 1..256`, 40.1 TOPS), and `hipBLASLt` BF16 beats `rocBLAS` BF16 by 1.63x to 1.86x across `M = 2..64`. | [Findings §5](docs/findings.md#5-what-are-the-compute-peaks-vgpr-cliff-and-untiled-small-gemm-crossover) · [JSON](results/tiled_gemm_crossover.json) |
| When is one Zen 5 core faster than a full GPU reduction? | Against a complete GPU `atomicAdd` reduction, one Zen 5 AVX-512 core wins up to 256 KiB even cold from DRAM (6.45 vs. 19.66 us async) and up to 1 MiB warm (4.72 vs. 20.07 us async). Coherent UMA atomic ping-pong takes 423.2 ns one-way. Fused GPU kernels shift the crossover down. | [Findings §6](docs/findings.md#6-when-is-one-zen-5-core-faster-than-a-full-gpu-reduction-and-what-does-coherent-uma-handoff-cost) · [JSON](results/uma_coherence_and_special_pmus.json) |
| Which ROCm 10.2 GPU PMUs work, and which formulas mislead? | 185 / 255 raw counters across 13 blocks are verified live (70 zeros classified). Issue #2352 is fixed (`GL2C_EA_RDREQ_128B` 100.00% exact); `SQ_WAIT_*` uses 1-cycle units; `LdsLatency` is live (517.48 cyc via `accumulate`); `ALUStalledByLDS` has a `(4/B)` workgroup-batch bug; all 14 `SPI_*_CSN` counters read 0. | [Findings §7](docs/findings.md#7-which-rocm-102-gpu-counters-work-and-which-built-in-formulas-are-wrong) · [PMU reference](docs/pmu-reference.md) · [Catalog](docs/counter-catalog.md) |
| Which host, SMU, and uncore PMUs work on Linux 7.3.9? | `amd_df`, `amd_l3`, `cpu` (5 of 6 GP PMCs with `nmi_watchdog=1`), `ibs_*`, `amd_iommu_0`, RAPL `power`, and zero-sudo `gpu_metrics_v3_0` (264 B) work live. `amd_umc_0..15` read 0 on this BIOS; XDNA 2 NPU lacks `/lib/firmware/amdnpu`. | [Findings §8](docs/findings.md#8-what-host-iommu-smu-and-npu-telemetry-is-available-on-linux-739) · [PMU reference](docs/pmu-reference.md) |
| What bottlenecks appear on a 54 GB MoE LLM (`NemoChonk-95B`)? | On `llama.cpp` (ROCm 10.2): `tg16` spends 9.3% of active GPU time in `<10 us` dispatch gaps, `MTP` spends 20.1% in eager gaps, `pp512` logs 2.00 billion LDS bank-conflict cycles (99.8% in two kernels), and live ATT traces put 98.8% to 99.4% of `mmvq<Q8_0>` stalls on one `s_waitcnt vmcnt(2)`. | [Findings §9](docs/findings.md#9-what-does-the-telemetry-stack-find-on-a-54-gb-moe-llm-nemochonk-95b) · [JSON](results/nemochonk_95b_forensics.json) |
| Does pinning `DPM=high` help throughput, and what does it cost in power? | In a settled AB/BA sweep (`auto, high, high, auto`, 1.5 s SMU head-trim), steady-state microbenchmarks and LLM decode (`NemoChonk-95B tg64`: 33.76 vs. 33.85 t/s) are within 0.3%, long prefill gains +1.5% on 30B (`pp2048`) at equal ~147 W socket power, and true idle (`act <= 0.2%`) clock-gates cleanly (20.6 W / 1.58 W GFX) unless light GPU wakeups hit 2900 MHz (37.8 W at `act = 2%`). | [Findings §10](docs/findings.md#10-does-pinning-dpmhigh-improve-throughput-and-at-what-power-cost) · [JSON](results/dpm_abba_sweep.json) |

## Figures

All six figures are generated deterministically from `results/*.json` by
[`scripts/generate_figures.py`](scripts/generate_figures.py).

**Figure 1.** Direct 32 MiB MALL hit/miss bandwidth via `amd_df` and 16 MiB
hot-buffer retention across 15 cache-modifier and CPU interferer arms.

![Figure 1: Direct 32 MiB MALL cliff and selective cache-policy retention](assets/fig1_memory_mall_hierarchy.svg)

**Figure 2.** 2 MiB-stride pointer chase across cached (`hipMalloc`,
`hipHostMallocNonCoherent`) and coherent (`hipHostMalloc`, `mmap + reg`)
allocators, isolating the pure 2 GiB `UTCL2` step and coherent `0%` GL1/GL2
bypass.

![Figure 2: GPU TLB reach, coherent MTYPE cache bypass, and 2 GiB GTT allocators](assets/fig2_gpu_tlb_architecture.svg)

**Figure 3.** Compute peaks at 2.90 GHz, the 176-to-192 VGPR spill cliff, and
LDS bank-conflict scaling across `ds_read_b32`, `b64`, and `b128`.

![Figure 3: Compute roofline, VGPR spill cliff, and LDS bank-conflict model](assets/fig3_compute_lds_roofline.svg)

**Figure 4.** ROCm 10.2 GPU PMU blocks (slot limits, liveness, derived-metric
caveats), Linux `amd_df` 8-PMC R/W and `GCM`/`CCM` map, and host/SMU telemetry.

![Figure 4: Full-stack Strix Halo telemetry architecture](assets/fig4_rocm102_pmu_map.svg)

**Figure 5.** Warm and cold-DRAM Zen 5 AVX-512 vs. GPU scalar reduction
crossover alongside `NemoChonk-95B` dispatch gaps, LDS conflicts, and ATT
instruction stalls.

![Figure 5: UMA / Zen 5 AVX-512 crossover and 95B MoE LLM telemetry](assets/fig5_uma_and_llm_forensics.svg)

**Figure 6.** LDS-tiled `WMMA-IU8`, `SUDOT4`, `rocBLAS`, and `hipBLASLt`
small-batch GEMM latency (`M = 1..256`, `N = K = 3072`) alongside the settled
AB/BA `DPM=high` vs. `DPM=auto` sweep.

![Figure 6: Tiled GEMM / rocBLAS / hipBLASLt crossovers and settled AB/BA DPM sweep](assets/fig6_tiled_gemm_and_dpm.svg)

## Find a starting point

| Goal | Start here |
| --- | --- |
| Learn the memory path, cache bits, and terms from scratch | Read [docs/background.md](docs/background.md). |
| Check the numbers, controls, and limits for every experiment | Read [docs/findings.md](docs/findings.md) and run `python3 -I tools/check_measurements.py`. |
| Check which claims are established versus single-machine observations | Read [docs/status.md](docs/status.md). |
| Look up a ROCm 10.2 counter, slot limit, or derived-metric bug | Read [docs/pmu-reference.md](docs/pmu-reference.md) and [docs/counter-catalog.md](docs/counter-catalog.md). |
| Measure MALL or per-master bandwidth on your own Strix Halo | Run `python3 tools/collect_bundle.py --profile quick --out my_board.json` or follow [REPRODUCE.md](REPRODUCE.md). |
| Understand the standardized, extensible measurement bundle format | Read [docs/bundle-schema.md](docs/bundle-schema.md) and inspect [submissions/baseline_bios107_rocm102.json](submissions/baseline_bios107_rocm102.json). |
| Submit measurements from a second Strix Halo board | Open a PR adding a validated JSON bundle under `submissions/`, or open a [Second-Board Replication](https://github.com/scientist42-lab/strix-halo-silicon-atlas/issues/new?template=second-board-replication.yml) issue / [Discussion](https://github.com/scientist42-lab/strix-halo-silicon-atlas/discussions). |
| Pick an open question or replicate on a second board | Read [docs/next.md](docs/next.md) and [CONTRIBUTING.md](CONTRIBUTING.md). |
| Trace upstream ROCm bug reports and PR drafts | Read [docs/upstream-issues.md](docs/upstream-issues.md) and [docs/references.md](docs/references.md). |

## Provenance and license

Measurements were collected on a single retail Strix Halo workstation (BIOS
1.07, Linux `7.3.9-1-MANJARO`, ROCm 10.2). Harnesses, scripts, figures, and
prose were written with AI coding-agent assistance; every hardware claim was
executed on physical silicon and checked against archived outputs in
[`results/`](results/). Released under the [MIT License](LICENSE).
