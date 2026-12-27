# Open questions and roadmap

These questions remain open after the measurements recorded in
[findings.md](findings.md) and [status.md](status.md). Each entry states what
is known, what is missing, and what measurement would decide it.

## 1. Measure `DPM=high` versus `DPM=auto` in an interleaved AB/BA run

In [Findings, Section 2](findings.md#2-which-cache-modifier-keeps-streaming-traffic-out-of-mall),
`DPM=auto` dropped effective GFX clock from 2849 MHz (64 MiB) to 1368 MHz
(128 MiB cached). Under `NemoChonk-95B` decode, `mul_mat_vec_q` averaged
1102 to 1219 MHz. We do not yet know how much wall-clock throughput `DPM=high`
buys on decode and prefill, or what socket-power penalty it incurs.

**Next step.** Run an interleaved AB/BA sweep (`auto`, `high`, `high`, `auto`)
recording `llama-bench` tok/s, `gpu_metrics_v3_0` GFX/FCLK/UCLK clocks, and
socket PPT (`mW`) across both decode (`tg`) and prefill (`pp`).

## 2. Isolate the remaining 57.5 ns 2 GiB chase gap on `hipHostRegister`

In [Findings, Section 3](findings.md#3-how-large-are-utcl1-and-utcl2-and-how-do-gtt-allocators-differ),
verified 2048 MiB 2 MiB THP with `hipHostRegister` dropped `UTCL2` busy 24.7x
(98.8% to 4.0%) and `amd_iommu_0` PTE misses 33x, matching `hipMalloc` on
streaming, coalesced scatter, and 512 MiB chase. Yet at 2 GiB span (2 MiB
stride), `hipMalloc` still reads 83.2 ns while `hipHostRegister` (140.7 ns) and
`hipHostMalloc` (141.5 ns) sit roughly 58 ns higher.

**Next step.** Inspect `kfd` / `amdgpu` GPUVM page-table levels (2 MiB PDE vs.
4 KiB PTE fragments under HMM/userptr) and test whether `iommu=off` or explicit
`hugetlbfs` (`MAP_HUGETLB`) closes the 57.5 ns gap.

## 3. Measure tiled `MMQ` and `rocBLAS` small-batch GEMM crossovers

[Findings, Section 5](findings.md#5-what-are-the-compute-peaks-vgpr-cliff-and-untiled-small-gemm-crossover)
tested untiled global-memory kernels (`M = 2..128`), where `WMMA-IU8` beat
`SUDOT4` at `M = 8..32` and collapsed at `M >= 64`. Production kernels tile
through LDS.

**Next step.** Benchmark LDS-tiled `WMMA` vs. `SUDOT4` (and `rocBLAS` /
`hipBLASLt` where supported on `gfx1151`) across `M = 1..256` with identical
matrix layouts and accuracy checks.

## 4. Replicate on a second Strix Halo board and BIOS

Every timing and clock observation in this repository comes from one retail
workstation (BIOS 1.07, 130+ W sustained PPT). Mini-PC and laptop boards with
lower PPT limits (55 to 95 W) or newer AGESA firmware may show STAPM clock
droop, different `amd_umc` gating, or shifted CPU-GPU crossover sizes.

**Next step.** Run the five scripts in `probes/` on a second Strix Halo system,
compare hardware invariants (`amd_df` MALL hit rate, `UTCL1`/`UTCL2` entry
counts, `176 VGPR` cliff, `185 / 255` counter liveness) separately from
board-dependent bandwidths, and archive the second machine's JSON outputs under
a machine-tagged directory.

## 5. Characterize XDNA 2 NPU bandwidth and MALL sharing

On the tested Manjaro install, PCI device `0000:c7:00.1` (`amdxdna`) had no
`/dev/accel/*` node because `/lib/firmware/amdnpu` was absent.

**Next step.** Once NPU firmware is installed, test whether XDNA 2 reads share
the same 32 MiB MALL (`amd_df` `0x005:0x20/0x08`) and measure `gpu_metrics_v3_0`
`average_ipu_reads`/`writes` against `amd_df`.

## 6. Submit and track upstream ROCm fixes

Four concrete defects are packaged in [upstream-issues.md](upstream-issues.md):
the `ALUStalledByLDS` `(4/B)` formula bug, legacy quad-cycle prose on `SQ_WAIT_*`,
the 77 empty `gfx1151` descriptions in `config.yaml`, and the unprogrammed
`SPI_DEBUG_CNTL.DEBUG_PIPE_SEL` / HIP-Graph + heavy-PMC KFD hang. Re-run
`probes/probe_pmu_rocm102.py` whenever ROCm updates past 10.2.
