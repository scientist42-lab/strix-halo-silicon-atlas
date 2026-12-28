# Open questions and roadmap

These questions remain open after the measurements recorded in
[findings.md](findings.md) and [status.md](status.md). Each entry states what
is known, what is missing, and what measurement would decide it.

## 1. Replicate on a second Strix Halo board and BIOS

Every timing, power, and clock observation in this repository comes from one
retail workstation (BIOS 1.07, 130+ W sustained PPT). Mini-PC and laptop boards
with lower PPT limits (55 to 95 W) or newer AGESA firmware may show STAPM clock
droop, different `amd_umc` gating, or shifted CPU-GPU crossover sizes.

**Next step.** Run `python3 tools/collect_bundle.py --profile quick --out submissions/<board>.json`
(or `--profile full`) on a second Strix Halo system, verify with
`python3 -I tools/validate_bundle.py`, and compare hardware invariants
(`amd_df` MALL hit rate, `dlc` hit-on-hit / no-allocate-on-miss,
`hipHostMallocNonCoherent` GL2 caching, `UTCL2` 2 GiB reach, `176 VGPR` cliff,
`185 / 255` counter liveness) separately from board-dependent bandwidths via
`tools/compare_bundles.py` ([bundle schema](bundle-schema.md)). Submit the
validated bundle via PR under `submissions/`, the
[Second-Board Replication issue form](https://github.com/scientist42-lab/strix-halo-silicon-atlas/issues/new?template=second-board-replication.yml),
or [Discussions](https://github.com/scientist42-lab/strix-halo-silicon-atlas/discussions)
(also cross-linked from [ROCm/TheRock#10979](https://github.com/ROCm/TheRock/discussions/10979)).

## 2. Characterize XDNA 2 NPU bandwidth and MALL sharing

On the tested Manjaro install, PCI device `0000:c7:00.1` (`amdxdna`) had no
`/dev/accel/*` node because `/lib/firmware/amdnpu` was absent.

**Next step.** Once NPU firmware is installed, test whether XDNA 2 reads share
the same 32 MiB MALL (`amd_df` `0x005:0x20/0x08`) and measure `gpu_metrics_v3_0`
`average_ipu_reads`/`writes` against `amd_df`.

## 3. Repeat AB/BA `DPM` sweeps on a headless console

In [Findings, Section 10](findings.md#10-does-pinning-dpmhigh-improve-throughput-and-at-what-power-cost),
the settled AB/BA sweep (4.5 s microbenchmarks, `Nemotron-30B pp2048x4 / tg256x3`,
`NemoChonk-95B pp512x3 / tg64x3`, 1.5 s SMU head-trim, settled idle gate) showed
steady-state decode and microbenchmarks match within 0.3% between `auto` and
`high`, while long prefill gained +1.5% on 30B at equal socket power. Background
desktop activity still perturbed socket wattage on individual arms (`30B A2`
decode and `B2` idle at `act = 2%`).

**Next step.** Repeat `probes/probe_dpm_abba.py` from a headless TTY without a
desktop compositor to tighten per-arm `tok/J` bounds.

## 4. Track upstream ROCm fixes

Three upstream reports from [upstream-issues.md](upstream-issues.md) are live:
- [ROCm/rocm-systems#17298](https://github.com/ROCm/rocm-systems/pull/17298#issuecomment-8150424971): `gfx1151` 1-cycle unit verification and `ALUStalledByLDS` `(4/B)` batch-count denominator analysis.
- [ROCm/rocm-systems#19226](https://github.com/ROCm/rocm-systems/issues/19226): 14 zero-valued `SPI_*_CSN` counters, HIP-Graph + heavy-PMC KFD hang (`rc=-6`), and `--replay-mode kernel` / `--spm-beta-enabled` `SIGABRT`.
- [ROCm/TheRock#10979](https://github.com/ROCm/TheRock/discussions/10979): Strix Halo (`gfx1151`) atlas summary and call for second-board replication.

On live `ROCm/rocm-systems` `develop`, `config.yaml` now contains zero empty
`gfx1151` descriptions. The `rocBLAS` BF16/FP16 `3.9x` latency cliff at
`M = 2..32` vs. `hipBLASLt`
([Findings, Section 5](findings.md#5-what-are-the-compute-peaks-vgpr-cliff-and-untiled-small-gemm-crossover))
remains open for re-checking on future ROCm releases.

---

## Recently resolved

- **57.5 ns 2 GiB chase gap and ROCm 10.2 coherence escape hatches:** Resolved
  in [Findings, Section 3](findings.md#3-how-large-are-utcl1-and-utcl2-and-how-do-gtt-allocators-differ)
  (`probes/probe_gtt_coherence_gap.py`, `probes/probe_coherence_escape_and_slc_refetch.py`).
  Caused by coherent `MTYPE` bypassing GPU `GL1`/`GL2` (`0.00%` hit rate); on
  ROCm 10.2, `hipHostMallocNonCoherent` (`98.9..99.0%` GL2),
  `hipHostRegisterReadOnly` (`94.5..95.3%` GL2), and `hipMallocManaged` +
  `hipMemAdviseSetCoarseGrain` (`97.3%` GL2) all restore full GL2 caching and
  match `hipMalloc`.
- **`slc dlc` (`__builtin_nontemporal_load`) vs. ISA `dlc`-only across L0 and GL2:**
  Resolved in [Findings, Section 2](findings.md#2-which-cache-modifier-keeps-streaming-traffic-out-of-mall)
  (`probes/probe_coherence_escape_and_slc_refetch.py`). Proves `slc dlc`
  without `glc` still hits the 32 KiB per-CU L0 (`1.00x` EA) but bypasses the
  2 MiB GL2 (`6.47%` GL2, `1.87x` EA on 1.5 MiB 2-pass reuse), whereas ISA
  `dlc` alone keeps both GL2 hits (`42.90%`, `1.08x` EA) and 16 MiB MALL
  protection (`729.5 GB/s`).
- **Tiled `WMMA` vs. `SUDOT4` vs. `rocBLAS` / `hipBLASLt` crossover (`M = 1..256`):**
  Resolved in [Findings, Section 5](findings.md#5-what-are-the-compute-peaks-vgpr-cliff-and-untiled-small-gemm-crossover)
  (`probes/probe_tiled_gemm_crossover.py`). LDS tiling eliminates the `M >= 64`
  collapse (`WMMA-IU8` beats `SUDOT4` from `M = 16`, `2.24x` at `M = 128`),
  `rocBLAS` INT8 leads INT8 (`M = 1..256`), and `hipBLASLt` BF16 beats
  `rocBLAS` BF16 by `1.63x` to `1.86x` across `M = 2..64`.
- **Interleaved AB/BA `DPM=high` vs. `DPM=auto` sweep:** Resolved in
  [Findings, Section 10](findings.md#10-does-pinning-dpmhigh-improve-throughput-and-at-what-power-cost)
  (`probes/probe_dpm_abba.py`).
