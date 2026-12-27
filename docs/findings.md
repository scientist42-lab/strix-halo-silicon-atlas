# Findings

One entry per experiment: question, status, controls, result, how to rerun, and
limits. For background definitions see [Background and vocabulary](background.md).
For the compact claim register see [Status table](status.md). All commands run
from the repository root.

## How to read the measurements

**Status labels.** Every claim uses one of three labels defined in
[CONTRIBUTING.md](../CONTRIBUTING.md): **Established** (deterministic counter
calibration, compiled ISA inspection, or formula check with positive and
negative controls), **Observed** (timing or bandwidth measurement on the
reported workstation), or **Open** (unmeasured or awaiting a second machine).

**Tested machine.** One retail AMD Ryzen AI Max+ 395 workstation (16 Zen 5
cores, Radeon 8060S `gfx1151`, BIOS 1.07, 128 GiB LPDDR5X-8000, 2 GiB VRAM
carveout + 123.5 GiB GTT), running Linux `7.3.9-1-MANJARO` (`iommu=pt
ttm.pages_limit=32505856`, `kernel.perf_event_paranoid=-1`, `amd-uncore`
loaded), ROCm 10.2 (`hipcc`, `rocprofv3`, `librocprof-trace-decoder.so.0.2.2`),
and `power_dpm_force_performance_level=auto`. Timings are observations on this
machine; board PPT limits, BIOS AGESA versions, and DPM settings can shift
clocks and crossovers on other systems.

**Checked offline.** All fifteen measurement tables below are rebuilt directly from
`results/*.json` by the Python standard library. The unit tests compare them
verbatim against this page and include negative controls that reject corrupted
hit rates, swapped baselines, missing THP verification, or broken coherence controls.

```bash
python3 -I tools/check_measurements.py
python3 -I -m unittest discover -s tests
```

---

## 1. Can Linux Data Fabric counters measure the 32 MiB MALL directly?

**Status.** The counter encoding and hit-rate formula are **Established** on
Data Fabric 4.5 (`amd_df`, `rr = 1.00`). Bandwidth numbers and replacement
percentages are **Observed** on the tested machine.

**Controls.** Positive control: 8 to 32 MiB cached read sweeps must report near
100% MALL hit rate and low DRAM misses. Negative control: switching the exact
same 16 MiB buffer to `__builtin_nontemporal_load` must collapse the hardware
MALL hit rate near 0% and send reads to LPDDR5X.

**Result.** Sweeping Coherent Slave events (`0x01..0x3F`) across all 16 Coherent
Slaves (`k = 0..15`) identifies a direct 64-byte beat pair at
`event = 0x005 + k * 0x40`:

- `umask = 0x20`: pre-MALL total Coherent Slave read beats (MALL hits plus
  LPDDR5X misses, all masters).
- `umask = 0x08`: post-MALL LPDDR5X read miss beats only.
- Hardware MALL hit rate: `1 - sum(um=0x08) / sum(um=0x20)`.

| Working set | Mode | Kernel (GB/s) | CS total (GB/s) | DRAM miss (GB/s) | MALL hit (GB/s) | Hit rate (%) | Running ratio |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 MiB | Cached | 1107.89 | 828.69 | 10.46 | 818.23 | 98.74 | 1.00 |
| 16 MiB | Cached | 986.77 | 892.85 | 10.86 | 881.98 | 98.78 | 1.00 |
| 24 MiB | Cached | 986.98 | 940.58 | 10.27 | 930.30 | 98.91 | 1.00 |
| 32 MiB | Cached | 952.12 | 908.33 | 10.68 | 897.65 | 98.82 | 1.00 |
| 40 MiB | Cached | 729.26 | 665.00 | 87.04 | 577.96 | 86.91 | 1.00 |
| 48 MiB | Cached | 685.10 | 637.57 | 96.23 | 541.34 | 84.91 | 1.00 |
| 64 MiB | Cached | 579.11 | 555.33 | 173.76 | 381.57 | 68.71 | 1.00 |
| 128 MiB | Cached | 219.55 | 225.63 | 224.16 | 1.47 | 0.65 | 1.00 |
| 16 MiB | Non-temporal | 240.21 | 216.76 | 215.69 | 1.06 | 0.49 | 1.00 |
| 128 MiB | Non-temporal | 217.64 | 222.11 | 221.19 | 0.92 | 0.41 | 1.00 |

Two findings follow directly from the sweep:

1. Sequential scans at 40, 48, and 64 MiB retain 86.91%, 84.91%, and 68.71%
   hits instead of collapsing to 0% as pure LRU would. MALL replacement is
   thrash-resistant up to 2x capacity and drops to 0.65% at 128 MiB.
2. On the same 16 MiB buffer, non-temporal loads drop the hit rate from 98.78%
   to 0.49% and raise DRAM reads from 10.86 to 215.69 GB/s.

In a second two-pass experiment using all 8 simultaneous `amd_df` PMCs per pass
(`rr = 1.00`), `event = 0x01F + k * 0x40, umask = 0xFFF` captures LPDDR5X DRAM
writes alongside reads, while `GCM0..7` (`0x41F + k * 0x40`) and `CCM0`/`CCM1`
(`0x61E`, `0x65E`) separate GPU and Zen 5 traffic directly:

| Workload | Kernel (GB/s) | DRAM read (GB/s) | Pre-MALL read (GB/s) | DRAM write (GB/s) | GPU GCM read (GB/s) | GPU GCM write (GB/s) | CPU CCM read (GB/s) | GFX / FCLK (MHz) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| GPU read 16 MiB (MALL) | 947.07 | 2.11 | 845.05 | 0.54 | 841.86 | 0.00 | 1.23 | 1890 / 1886 |
| GPU read 128 MiB (DRAM) | 232.14 | 235.26 | 235.69 | 0.39 | 234.33 | 0.00 | 1.07 | 2660 / 1976 |
| GPU write 128 MiB (DRAM) | 205.24 | 1.10 | 1.68 | 211.85 | 0.06 | 205.69 | 2.92 | 2803 / 1995 |

GPU `GCM` reads match pre-MALL Coherent Slave reads within 0.4% to 0.6%
(841.86 vs. 845.05 GB/s; 234.33 vs. 235.69 GB/s), and `GCM` writes match the
kernel store rate within 0.2% (205.69 vs. 205.24 GB/s) while `0x01F:0xFFF`
measures 211.85 GB/s at the memory controllers.

**Rerun.** `python3 probes/probe_df_mall_counters.py` (requires
`sudo modprobe amd-uncore` and `kernel.perf_event_paranoid=-1`). Data:
[`results/df_mall_direct_counters.json`](../results/df_mall_direct_counters.json).

**Limits.** `amd_df` raw event codes are Family 1Ah Model 70h (DF 4.5) specific
and have not yet been re-checked on other Strix Halo BIOS revisions. Because
Pass A and Pass B run back-to-back rather than in a single 16-counter pass,
channel symmetry assumes uniform address striping across the 16 Coherent Slaves
(observed CV below 2.2% on total reads).

---

## 2. Which cache modifier keeps streaming traffic out of MALL?

**Status.** The compiler ISA emission (`slc dlc` for non-temporal loads;
`glc slc dlc` for non-temporal stores) is **Established** by
`hipcc -O3 -S --cuda-device-only`. Retention percentages and bandwidths are
**Observed** (median of 5 runs per arm).

**Controls.** Positive control: ARM0 (no interferer) retains 100.0% of the
16 MiB hot buffer (732.6 GB/s). Negative control: ARM1 (64 MiB cached read)
evicts the hot buffer to 216.7 GB/s (0.0% retention).

**Result.** Each arm primes a 16 MiB hot buffer in MALL, runs a 64 MiB
interferer (or 128 MiB 16-thread Zen 5 CPU stream), and re-reads the 16 MiB hot
buffer:

| Interferer (64 MiB over 16 MiB hot) | Interferer (GB/s) | Hot probe (GB/s) | Retention (%) | GL1 latency (ns) | EA stall/busy |
| --- | ---: | ---: | ---: | ---: | ---: |
| Control (no interferer) | 0.0 | 732.6 | 100.0 | 145.0 | 3.60 |
| Cached read (64 MiB) | 221.2 | 216.7 | 0.0 | 1272.9 | 11.51 |
| `__builtin_nontemporal_load` | 256.4 | 697.2 | 93.1 | 202.2 | 1.89 |
| ISA `global_load_b128 off glc` | 197.4 | 208.5 | -1.6 | n/a | n/a |
| ISA `global_load_b128 off slc` | 208.6 | 208.5 | -1.6 | 1392.3 | 12.38 |
| ISA `global_load_b128 off dlc` | 270.1 | 708.9 | 95.4 | n/a | n/a |
| ISA `global_load_b128 off glc slc` | 207.6 | 207.8 | -1.7 | 1288.2 | 12.28 |
| ISA `global_load_b128 off glc slc dlc` | 256.7 | 749.0 | 103.2 | 167.6 | 1.90 |
| ISA `global_load_b128 off slc dlc` | 266.4 | 739.3 | 101.3 | n/a | n/a |
| Cached write (64 MiB) | 302.1 | 95.4 | -23.5 | 2926.4 | 26.78 |
| `__builtin_nontemporal_store` | 184.5 | 770.4 | 107.3 | 230.2 | 1.89 |
| ISA `global_store_b128 off glc` | 314.7 | 100.6 | -22.5 | n/a | n/a |
| ISA `global_store_b128 off slc` | 298.0 | 92.8 | -24.0 | 2606.0 | 28.98 |
| ISA `global_store_b128 off glc slc` | 327.8 | 94.0 | -23.8 | n/a | n/a |
| CPU 16-thread stream (128 MiB) | host | 211.4 | -1.0 | 137.8 | 0.95 |

![Figure 1: Direct 32 MiB MALL cliff and selective cache-policy retention](../assets/fig1_memory_mall_hierarchy.svg)

Three mechanisms are isolated cleanly:

1. **`dlc` is hit-on-hit and no-allocate-on-miss; `slc` alone evicts MALL.**
   Every read arm without `dlc` (`glc`, `slc`, `glc slc`) drops the hot probe to
   207.8 to 208.5 GB/s. Every read arm with `dlc` retains 93.1% to 103.2% (697.2
   to 749.0 GB/s). Inspecting `hipcc -O3 -S --cuda-device-only` confirms
   `__builtin_nontemporal_load` emits
   `global_load_b128 v[8:11], v[6:7], off slc dlc` and
   `__builtin_nontemporal_store` emits
   `global_store_b128 v[6:7], v[0:3], off offset:-8 glc slc dlc`.
2. **Why `ARM2/5/7/8` interferer bandwidth exceeded 256 GB/s (flush-buffer
   control).** In the initial 15-arm run above, the pre-arm flush read `d_int`
   itself before priming the 16 MiB `d_hot` buffer, leaving roughly 16 MiB of
   `d_int` still resident in the other half of the 32 MiB MALL. A cached scan
   allocates on misses in the first half of `d_int` and self-evicts those
   leftover lines before reaching them (221.2 to 232.4 GB/s). A `dlc` scan does
   not allocate on misses, so it hits the remaining ~16 MiB of `d_int` in MALL
   at full cache speed (harmonic average 256.4 to 281.8 GB/s). A follow-up
   control flushing MALL with a separate 128 MiB buffer drops the 64 MiB NT
   interferer cleanly to 235.61 GB/s (below the 256.0 GB/s wire ceiling), while
   reading a MALL-resident 16 MiB buffer directly via `__builtin_nontemporal_load`
   hits MALL at 636.51 GB/s (identical to cached 634.56 GB/s):

| Control case (median of 5 runs) | Read BW (GB/s) | Hot 16 MiB probe (GB/s) |
| --- | ---: | ---: |
| Flush with `d_int` -> 64 MiB cached read | 232.35 | 209.62 |
| Flush with `d_int` -> 64 MiB NT (`slc dlc`) read | 281.79 | 637.46 |
| Flush with separate 128 MiB buffer -> 64 MiB cached read | 234.95 | 214.11 |
| Flush with separate 128 MiB buffer -> 64 MiB NT (`slc dlc`) read | 235.61 | 636.49 |
| Direct read of MALL-resident 16 MiB buffer via NT (`slc dlc`) | 636.51 | n/a |
| Direct read of MALL-resident 16 MiB buffer via cached load | 634.56 | n/a |

   The probe script (`probes/probe_mall_and_tlb.py`) now uses a separate
   128 MiB flush buffer for future runs; the original 15-arm dataset is kept
   intact above alongside this control.
3. **Cached writes absorb into MALL and leave dirty writebacks.** Cached 64 MiB
   writes (`ARM9/11/12/13`) measure 298.0 to 327.8 GB/s because up to 32 MiB
   write-allocates into MALL before spilling to LPDDR5X; those dirty lines drop
   the following 16 MiB read to 92.8 to 100.6 GB/s (2926.4 ns GL1 latency, EA
   stall/busy 26.78). `__builtin_nontemporal_store` bypasses MALL write
   allocation (184.5 GB/s) and leaves the hot buffer at 770.4 GB/s.
4. **CPU traffic evicts GPU MALL residency.** A 128 MiB 16-thread CPU stream
   drops the GPU hot probe from 732.6 to 211.4 GB/s.
5. **Why `slc dlc` (`__builtin_nontemporal_load`) differs from ISA `dlc`-only
   between L0 and GL2.** On `gfx1151`, `glc` controls the 32 KiB per-CU L0
   vector cache, `slc` bypasses GL1/GL2, and `dlc` sets MALL no-allocate-on-miss.
   A three-pattern control (`probes/probe_coherence_escape_and_slc_refetch.py`,
   clean-flushed via a separate 128 MiB buffer, with bit-exact XOR checksum
   parity across all three load modes in every pattern) separates all three
   levels:
   - Single wide `b128` scan (64 MiB) and intra-wave `4x b32` loads on the same
     64 B line both hold `1.00x` EA traffic (`64.00 MiB`) across all three
     modes because `slc dlc` without `glc` still hits the 32 KiB per-CU L0.
   - Once reuse spills the 32 KiB L0 while remaining inside the 2 MiB GL2
     (single-launch 2-pass scan: 24 blocks x 64 KiB/block = 1.5 MiB active,
     Pass 0 reads low 32 B of each 64 B line, `__syncthreads()`, Pass 1 reads
     high 32 B, looped over 40 tiles = 60 MiB), `__builtin_nontemporal_load`
     (`slc dlc`) collapses GL2 hit rate from `43.27%` to `6.47%`, inflates EA
     reads to `112.28 MiB` (`1.87x`), and nearly halves stream bandwidth
     (`229.46 -> 123.32 GB/s`).
   - Emitting ISA `dlc` alone (`global_load_b128 ... off dlc`, without `slc`)
     restores full GL2 reuse (`42.90%` GL2 hit, `64.64 MiB` / `1.08x` EA) while
     retaining 16 MiB MALL hot-buffer protection (`729.48 GB/s` vs. `211.84 GB/s`
     cached). The same GL2-bypass cost appears in real inference code: applying
     `__builtin_nontemporal_load` (`slc dlc`) to quantized weight reads in
     `llama.cpp` `mmvq` raised `GL2C_EA_RDREQ_128B` by `+1.86%` (matching
     `+13.67M` extra `amd_df` MALL misses) and regressed decode by `-0.8%` to
     `-4.9%` across `MXFP4`, `IQ4_NL`, and `Q4_K`.

| Access pattern | Load modifier | Stream (GB/s) | Hot 16 MiB probe (GB/s) | GL2 hit (%) | EA read (MiB) | EA amp |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1x `b128` / line (64 MiB) | Cached | 223.05 | 204.11 | 0.24 | 64.00 | 1.00x |
| 1x `b128` / line (64 MiB) | `__builtin_nontemporal_load` (`slc dlc`) | 234.99 | 703.77 | 0.24 | 64.00 | 1.00x |
| 1x `b128` / line (64 MiB) | ISA `dlc` only (no `slc`) | 227.44 | 732.02 | 0.24 | 64.00 | 1.00x |
| 4x `b32` intra-wave L0 (64 MiB) | Cached | 235.98 | 212.92 | 0.24 | 64.00 | 1.00x |
| 4x `b32` intra-wave L0 (64 MiB) | `__builtin_nontemporal_load` (`slc dlc`) | 235.75 | 732.02 | 0.24 | 64.00 | 1.00x |
| 4x `b32` intra-wave L0 (64 MiB) | ISA `dlc` only (no `slc`) | 229.11 | 641.38 | 0.24 | 64.00 | 1.00x |
| 2-pass 1.5 MiB GL2 reuse (60 MiB) | Cached | 229.46 | 211.84 | 43.27 | 64.94 | 1.08x |
| 2-pass 1.5 MiB GL2 reuse (60 MiB) | `__builtin_nontemporal_load` (`slc dlc`) | 123.32 | 730.75 | 6.47 | 112.28 | 1.87x |
| 2-pass 1.5 MiB GL2 reuse (60 MiB) | ISA `dlc` only (no `slc`) | 197.09 | 729.48 | 42.90 | 64.64 | 1.08x |

When `amd-uncore` is unavailable, GPU-side `GL1C_GL2_REQ_READ_LATENCY / GL1C_REQ_MISS`
normalized by effective GFX clock (`GRBM_COUNT / kernel_us`) also separates GL2,
MALL, and LPDDR5X tiers cleanly even when `DPM=auto` lowers SCLK on one tier:

| Working set | Bare (GB/s) | Eff. SCLK (MHz) | GL1 hit (%) | GL2 hit (%) | GL1-to-GL2 (ns) | EA stall/busy | UTCL2 busy (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 KiB (40 WG) | 532.3 | 2549 | 87.9 | 75.04 | 301.7 | 13.46 | 11.3 |
| 1 MiB (GL2 hit) | 1106.0 | 2580 | 61.0 | 94.98 | 138.1 | 16.43 | 17.1 |
| 2 MiB (GL2 edge) | 961.5 | 2451 | 20.5 | 95.93 | 130.1 | 11.82 | 20.9 |
| 8 MiB (32 MiB MALL) | 453.4 | 2852 | 0.0 | 0.01 | 514.9 | 4.63 | 54.8 |
| 16 MiB (32 MiB MALL) | 402.9 | 2819 | 0.0 | 0.01 | 596.8 | 5.65 | 88.1 |
| 64 MiB (LPDDR5X) | 208.8 | 2849 | 0.0 | 0.00 | 901.1 | 10.28 | 97.3 |
| 128 MiB (LPDDR5X) | 220.7 | 1368 | 0.0 | 0.00 | 825.6 | 7.66 | 98.8 |
| 128 MiB non-temporal | 245.2 | 2829 | 0.0 | 0.51 | 762.6 | 7.87 | 98.8 |

**Rerun.** `python3 probes/probe_mall_and_tlb.py`,
`python3 probes/probe_coherence_escape_and_slc_refetch.py`, and
`python3 probes/probe_pmu_rocm102.py`. Data:
[`results/mall_bypass_and_gpu_tlb.json`](../results/mall_bypass_and_gpu_tlb.json),
[`results/coherence_escape_and_slc_refetch.json`](../results/coherence_escape_and_slc_refetch.json),
[`results/pmu_rocm102_audit.json`](../results/pmu_rocm102_audit.json).

**Limits.** On ARM14 (CPU stream), the separate `rocprofv3` PMC replay ran
without re-triggering the host CPU interferer, so the archived `GL1` latency
(137.8 ns) and `EA` stall/busy (0.95) reflect an uncontended probe rather than
the evicted state seen in the bare runs (`[198.3, 199.8, 211.4, 542.1, 585.9]`
GB/s). On `128 MiB` cached in the 8-tier sweep, `DPM=auto` dropped effective
SCLK to 1368 MHz; clock normalization corrects latency in ns, not raw cycles.
In the `gl2_halfline` control, inline-asm `s_waitcnt vmcnt(0)` inside
`load_b128_dlc` prevents the compiler from overlapping loop index arithmetic
with the load, leaving `gl2_halfline_dlc` stream throughput slightly below
cached (`197.09` vs. `229.46 GB/s`) even though `GL2` hit rate (`42.90%` vs.
`43.27%`) and `EA` reads (`64.64` vs. `64.94 MiB`, both `1.08x`) match.

---

## 3. How large are `UTCL1` and `UTCL2`, and how do GTT allocators differ?

**Status.** The 2 MiB THP backing verification (`2048.0 MiB` vs. `0.0 MiB` in
`/proc/self/smaps`) is **Established**. TLB step latencies, throughput, and
IOMMU counts are **Observed** on the tested kernel (`7.3.9-1-MANJARO`,
`iommu=pt`).

**Controls.** Positive control for THP: 2 MiB-aligned `mmap` + `MADV_HUGEPAGE`
confirmed 2048.0 MiB in `AnonHugePages`. Negative control: `MADV_NOHUGEPAGE`
confirmed 0.0 MiB in `AnonHugePages` and produced 98.8% `UTCL2` busy on
streaming. To separate data-cache misses from address translation, the 2 MiB
pointer chase touches at most 256 KiB of data (100% resident in the 2 MiB GL2)
across a 4 GiB virtual address span.

**Result.** On `hipMalloc` (4 GiB GTT), 2 MiB-stride hop latency steps cleanly
at two capacities:

- `16..256 MiB` (`8..128` pages): `34.8..49.0 ns` (`UTCL1` hit; 128 entries =
  256 MiB reach).
- `512..2048 MiB` (`256..1024` pages): `71.1..87.0 ns` (`UTCL2` hit; 1024
  entries = 2 GiB reach).
- `4096 MiB` (`2048` pages): `149.3 ns` (`UTCL2` miss and GPU page-table walk).

Comparing four 2 GiB GTT allocators across contiguous streaming, coalesced
512 B/wave scatter at 720 KiB stride, uncoalesced 16 B/thread scatter, and
pointer chasing isolates page-size effects from uncoalesced write amplification:

| Allocator (2 GiB GTT) | Host THP (MiB) | Stream (GB/s) | Stream UTCL2 (%) | Coalesced scatter (GB/s) | Scatter UTCL2 (%) | Uncoalesced (GB/s) | 512 MiB chase (ns) | 2 GiB chase (ns) | IOMMU PTE misses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hipMalloc` | n/a | 233.4 | 1.0 | 70.1 | 0.0 | 19.9 | 232.5 | 83.2 | 16109 |
| `hipHostMalloc` | n/a | 231.1 | 5.1 | 70.4 | 0.0 | 18.2 | 223.6 | 141.5 | 511 |
| `mmap` (2 MiB THP) + `hipHostRegister` | 2048 | 229.0 | 4.0 | 68.7 | 4.1 | 20.2 | 227.6 | 140.7 | 243 |
| `mmap` (4 KiB) + `hipHostRegister` | 0 | 230.8 | 98.8 | 54.6 | 94.0 | 13.3 | 315.1 | 146.2 | 8126 |

![Figure 2: Radeon 8060S GPU TLB reach and 2 GiB GTT allocators](../assets/fig2_gpu_tlb_architecture.svg)

1. Verified 2 MiB THP with `hipHostRegister` cuts streaming `UTCL2` busy 24.7x
   (98.8% down to 4.0%), cuts `amd_iommu_0` PTE misses 33x (8126 down to 243),
   and raises coalesced scatter by 26% (54.6 to 68.7 GB/s, near `hipMalloc` at
   70.1 GB/s).
2. Uncoalesced 16 B/thread scatter drops all allocators to 13.3 to 20.2 GB/s
   because of memory-sector write amplification on top of TLB traffic.
3. **Why `hipHostRegister` and `hipHostMalloc` trailed `hipMalloc` by 57.5 ns at 2 GiB (coherence control).** A follow-up sweep across all five allocators (`16 MiB` to `4 GiB` at 2 MiB stride) with `GL1C`, `GL2C`, and `UTCL2` PMCs (`probes/probe_gtt_coherence_gap.py`) shows that the 57.5 ns gap is **coherent GPU cache bypass (`MTYPE`)**, not missing page-table coalescing:

| Allocator (2 MiB stride) | 16 MiB (ns) | 512 MiB (ns) | 2048 MiB (ns) | 4096 MiB (ns) | GL1 @ 16M (%) | GL2 @ 2048M (%) | GL2 @ 4096M (%) | UTCL2 @ 4096M (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hipMalloc` | 36.84 | 80.30 | 84.60 | 149.57 | 99.99 | 99.02 | 48.30 | 21.91 |
| `hipHostMalloc` (default, coherent) | 137.80 | 149.26 | 146.39 | 177.59 | 0.00 | 0.00 | 0.00 | 18.20 |
| `hipHostMalloc` (`NonCoherent`) | 36.86 | 73.02 | 77.42 | 140.37 | 99.99 | 99.00 | 48.74 | 22.20 |
| `mmap` (2 MiB THP) + `hipHostRegister` | 131.07 | 143.58 | 144.61 | 171.46 | 0.00 | 0.00 | 0.00 | 18.84 |
| `mmap` (4 KiB) + `hipHostRegister` | 132.44 | 135.56 | 146.85 | 137.49 | 0.00 | 0.00 | 0.00 | 8.02 |

   `hipHostMalloc` (default) and `hipHostRegister` (even with 4096 MiB verified 2 MiB THP) record `0.00%` `GL1` and `0.00%` `GL2` hits across every span (`204,112` to `210,250` `GL2C` misses, `0` hits), sending every load out to the 32 MiB MALL (`131` to `149 ns` even at 16 MiB / 8 nodes). Switching one flag (`hipHostMallocNonCoherent`) restores `99.99%` `GL1` and `99.00%` `GL2` hits and matches `hipMalloc` across the full range (`36.86 / 77.42 / 140.37 ns`).
4. **ROCm 10.2 coherence escape hatches (`hipHostRegisterReadOnly` and `hipMemAdviseSetCoarseGrain`).** A dedicated 8-arm `512 KiB` GL2-resident chase (`probes/probe_coherence_escape_and_slc_refetch.py`) verifies two additional standard-HIP paths that escape the `0% GL2` coherent mapping on ROCm 10.2: registering host memory with `hipHostRegisterReadOnly` (alone or combined with `hipHostRegisterPortable`) and advising managed memory with `hipMemAdvise(..., hipMemAdviseSetCoarseGrain, 0)`. Both restore `94.53%` to `97.30%` GL2 hits, cut EA traffic 13x to 26x, and match `hipMalloc` latency (`63.27` to `68.62 ns` vs. `62.89 ns`), whereas default `hipHostRegister`, default `hipHostMalloc`, and raw `hipMallocManaged` all stay at `0.02%` to `0.07%` GL2 (`126.30` to `136.61 ns`, `70.43` to `70.45 MB` EA):

| Allocator / flags (512 KiB) | Latency (ns) | GL2 hit (%) | EA read (MB) |
| --- | ---: | ---: | ---: |
| `hipMalloc` | 62.89 | 97.29 | 2.69 |
| `hipHostRegister` (`Default`) | 126.30 | 0.07 | 70.45 |
| `hipHostRegister` (`ReadOnly`) | 68.62 | 94.53 | 5.48 |
| `hipHostRegister` (`Portable` + `ReadOnly`) | 63.42 | 95.29 | 4.70 |
| `hipHostMalloc` (`Default`) | 136.61 | 0.04 | 70.44 |
| `hipHostMalloc` (`NonCoherent`) | 65.44 | 98.94 | 1.05 |
| `hipMallocManaged` (raw) | 135.94 | 0.02 | 70.43 |
| `hipMallocManaged` + `CoarseGrain` | 63.27 | 97.30 | 2.67 |

5. **Refined `UTCL1` / `UTCL2` interpretation.** The same PMC check also refines our initial `hipMalloc` 2 MiB-stride attribution: on `hipMalloc` and `hipHostMallocNonCoherent`, `GL1` drops from `99.99%` (16 MiB) to `0.00%` (512 MiB) because 2 MiB stride aliases into `GL1C` sets, and `GL2` drops from `99.02%` (2048 MiB) to `48.30%` (4096 MiB) from `GL2C` set aliasing. On the coherent allocators (`GL1 = GL2 = 0%` at every span), the pure `UTCL2` 1024-entry (`2 GiB`) miss step is isolated cleanly without cache confounding: `UTCL2` busy jumps from `0.62..0.68%` to `18.20..18.84%` at 4096 MiB and latency increases by `+26.9` to `+31.2 ns` (`144.6 -> 171.5 ns`; `146.4 -> 177.6 ns`).

**Rerun.** `python3 probes/probe_mall_and_tlb.py`, `python3 probes/probe_gtt_coherence_gap.py`, and `python3 probes/probe_coherence_escape_and_slc_refetch.py`. Data:
[`results/mall_bypass_and_gpu_tlb.json`](../results/mall_bypass_and_gpu_tlb.json),
[`results/gtt_coherence_gap.json`](../results/gtt_coherence_gap.json),
[`results/coherence_escape_and_slc_refetch.json`](../results/coherence_escape_and_slc_refetch.json).

**Limits.** On `mmap_4K_reg`, 4096 MiB latency (137.49 ns, `UTCL2` busy 8.02%) is lower than at 2048 MiB (146.85 ns) because single-thread serial chasing under `DPM=auto` can shift clock state slightly between short runs; the `UTCL2` 1024-entry step is established on the 2 MiB-backed coherent arms (`hipHostMalloc` and `mmap_2M_THP_reg`).

---

## 4. What do LDS bank conflicts cost across `b32`, `b64`, and `b128`?

**Status.** Exact bank-conflict counts and zero-conflict padding restoration are
**Established** via `SQC_LDS_BANK_CONFLICT`. Bandwidths are **Observed** across
40 CUs (640 workgroups x 256 threads, 16 KiB LDS per workgroup, median of 5
runs).

**Controls.** Positive control: stride-1 and padded (`+4 B`, `+8 B`, `+16 B`)
patterns must report `0.0%` conflict ratio. Negative control: power-of-two
strides (`2`, `4`, `8`, `16`, `32`) must scale conflict ratio as `1 - 1/k` and
halve bandwidth per conflict doubling.

**Result.**

| Pattern | Width (B) | Bandwidth (TB/s) | Conflict ratio (%) | Conflict cyc / inst | LDS wait (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `b32_s1_clean` | 4 | 4.065 | 0.0 | 0.00 | 24.8 |
| `b32_s2_2way` | 4 | 4.138 | 49.8 | 1.97 | 31.9 |
| `b32_s4_4way` | 4 | 2.090 | 74.9 | 3.96 | 52.9 |
| `b32_s8_8way` | 4 | 1.053 | 87.4 | 9.24 | 55.3 |
| `b32_s16_16way` | 4 | 0.530 | 93.7 | 19.79 | 56.7 |
| `b32_s32_32way` | 4 | 0.265 | 96.9 | 40.91 | 50.0 |
| `b32_s33_pad4B` | 4 | 4.380 | 0.0 | 0.00 | 0.6 |
| `b64_s1_clean` | 8 | 8.258 | 0.0 | 0.00 | 48.3 |
| `b64_s2_2way` | 8 | 4.149 | 49.9 | 1.99 | 58.5 |
| `b64_s4_4way` | 8 | 2.099 | 74.9 | 5.98 | 57.8 |
| `b64_s8_8way` | 8 | 1.058 | 87.5 | 13.95 | 64.6 |
| `b64_s16_16way` | 8 | 0.530 | 93.7 | 29.88 | 65.8 |
| `b64_s17_pad8B` | 8 | 8.253 | 0.0 | 0.00 | 48.3 |
| `b128_s1_clean` | 16 | 7.471 | 0.0 | 0.00 | 56.5 |
| `b128_s2_2way` | 16 | 4.202 | 50.0 | 3.99 | 60.0 |
| `b128_s4_4way` | 16 | 2.118 | 75.0 | 11.98 | 62.6 |
| `b128_s8_8way` | 16 | 1.061 | 87.5 | 27.95 | 63.9 |
| `b128_s9_pad16B` | 16 | 7.476 | 0.0 | 0.00 | 56.5 |

`ds_read_b64` peaks at 8.258 TB/s, ahead of both `ds_read_b128` (7.471 TB/s) and
`ds_read_b32` (4.380 TB/s). Stride padding (`+4 B`, `+8 B`, `+16 B`) eliminates
bank conflicts to 0.0% in all three widths.

**Rerun.** `python3 probes/probe_lds_and_wmma.py`. Data:
[`results/lds_and_wmma_roofline.json`](../results/lds_and_wmma_roofline.json).

**Limits.** Bandwidths are measured on a read-only microkernel at 16 KiB LDS
per workgroup; mixed read-write tiles or higher per-workgroup LDS footprints
that lower occupancy below 4 workgroups/CU will scale differently.

---

## 5. What are the compute peaks, VGPR cliff, and untiled small-GEMM crossover?

**Status.** Register counts, scratch spill sizes, and dual-issue ratios come
directly from `rocprofv3` (**Established** for the compiled ROCm 10.2 kernels).
Throughputs, soak clocks, and GEMM timings are **Observed**.

**Controls.** `VOPD_FP32_FMA` reaches `100.0%` dual-issue VALU (positive
control); `SDOT4_INT8` records `0.0%` dual-issue (negative control). For the
VGPR sweep, scratch stays `0 B` up to 176 VGPRs and jumps to `228 B` at 192
VGPRs.

**Result.** At sustained 2.90 GHz (15-second `BF16` WMMA soak: 55.37 TFLOPS at
0.07 s, 56.29 at 5.6 s, 55.86 at 14.8 s; 2899 MHz clock, 131.1 W peak socket
PPT, 75.0 C peak, zero STAPM droop), all four WMMA types reach 91.8% to 95.1%
of silicon peak, and `BF16` WMMA stays flat from 24 through 176 VGPRs before
halving at 192 VGPRs:

| Kernel | Throughput | Peak (%) | VGPRs | Scratch (B) | Waves / CU | Dual-issue (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `WMMA_FP16_acc4` | 54.54 TFLOPS | 91.8 | 56 | 0 | 31.66 | 33.2 |
| `WMMA_BF16_acc4` | 56.49 TFLOPS | 95.1 | 48 | 0 | 31.65 | 19.9 |
| `WMMA_IU8_acc4` | 54.88 TOPS | 92.4 | 48 | 0 | 31.71 | 19.9 |
| `WMMA_IU4_acc4` | 109.03 TOPS | 91.8 | 40 | 0 | 31.66 | 11.1 |
| `SDOT4_INT8` | 29.18 TOPS | n/a | 16 | 0 | 31.70 | 0.0 |
| `VOPD_FP32_FMA` | 22.77 TFLOPS | n/a | 24 | 0 | 31.05 | 100.0 |
| `BF16_VGPR_acc1` | 55.65 TFLOPS | n/a | 24 | 0 | 29.83 | 11.1 |
| `BF16_VGPR_acc2` | 56.53 TFLOPS | n/a | 32 | 0 | 31.10 | 11.1 |
| `BF16_VGPR_acc8` | 55.09 TFLOPS | n/a | 80 | 0 | 25.16 | 5.9 |
| `BF16_VGPR_acc12` | 55.15 TFLOPS | n/a | 112 | 0 | 18.73 | 4.0 |
| `BF16_VGPR_acc16` | 55.16 TFLOPS | n/a | 144 | 0 | 16.11 | 5.9 |
| `BF16_VGPR_acc20` | 55.20 TFLOPS | n/a | 176 | 0 | 13.77 | 4.8 |
| `BF16_VGPR_acc24` | 27.35 TFLOPS | n/a | 192 | 228 | 9.74 | 14.3 |

![Figure 3: Compute roofline, VGPR spill cliff, and LDS bank-conflict model](../assets/fig3_compute_lds_roofline.svg)

For untiled small-batch GEMM (`N = K = 3072`), `WMMA-IU8` beats `SUDOT4` from
`M = 8` through `M = 32`, then degrades sharply at `M = 64` and `M = 128` where
the untiled global-memory loop loses cache reuse (all 7 measured rows shown):

| M | BF16 WMMA (ms) | IU8 WMMA (ms) | SUDOT4 (ms) | IU8 vs SUDOT4 |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 0.0811 | 0.0369 | 0.0227 | 0.62x |
| 4 | 0.0941 | 0.0358 | 0.0260 | 0.73x |
| 8 | 0.0903 | 0.0368 | 0.0392 | 1.07x |
| 16 | 0.0929 | 0.0373 | 0.0615 | 1.65x |
| 32 | 0.1600 | 0.0521 | 0.1113 | 2.14x |
| 64 | 3.7620 | 0.4439 | 0.2171 | 0.49x |
| 128 | 7.5004 | 2.6489 | 0.4076 | 0.15x |

To remove the untiled global-memory collapse at `M >= 64`, `probes/probe_tiled_gemm_crossover.py` compares LDS-tiled `WMMA-IU8` (`32x64` output tile, `+16 B`-padded LDS), LDS-tiled `SUDOT4` (`+8 B`-padded LDS), `rocBLAS` (`INT8`, `BF16`, `FP16`), and `hipBLASLt` (`BF16`) on identical device buffers (`N = K = 3072`, median of 15 runs after 5 warmup runs; exact CPU verification at `M = 64` gives `max_abs_err = 0` for all three INT8 kernels, `0.000000` for `rocBLAS` BF16/FP16, `0.000013` for `hipBLASLt` BF16, and `max_abs_err = 3` on a 1-weight corruption negative control):

| M | Tiled WMMA-IU8 (ms) | Tiled SUDOT4 (ms) | `rocBLAS` INT8 (ms) | `rocBLAS` BF16 (ms) | `rocBLAS` FP16 (ms) | `hipBLASLt` BF16 (ms) | `hipBLASLt` vs `rocBLAS` BF16 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.0907 | 0.0869 | 0.0819 | 0.0602 | 0.0599 | 0.1246 | 0.48x |
| 2 | 0.0906 | 0.0871 | 0.0821 | 0.2329 | 0.2254 | 0.1308 | 1.78x |
| 4 | 0.0937 | 0.0900 | 0.0829 | 0.2327 | 0.2258 | 0.1268 | 1.84x |
| 8 | 0.0945 | 0.0916 | 0.0831 | 0.2330 | 0.2256 | 0.1268 | 1.84x |
| 16 | 0.0989 | 0.1015 | 0.0833 | 0.2337 | 0.2267 | 0.1274 | 1.83x |
| 32 | 0.1144 | 0.1101 | 0.0837 | 0.2369 | 0.2297 | 0.1274 | 1.86x |
| 64 | 0.1225 | 0.1406 | 0.0846 | 0.4315 | 0.4203 | 0.2646 | 1.63x |
| 128 | 0.1488 | 0.3340 | 0.0843 | 0.5855 | 0.4703 | 0.4775 | 1.23x |
| 256 | 0.3637 | 0.5229 | 0.1205 | 1.0121 | 0.8948 | 0.8789 | 1.15x |

Three findings appear once LDS tiling and vendor libraries are compared side by side:

1. **LDS tiling removes the `M >= 64` collapse.** Tiled `WMMA-IU8` stays within 4% of tiled `SUDOT4` for `M = 1..8`, crosses over at `M = 16` (`0.0989` vs. `0.1015 ms`), and leads by `2.24x` at `M = 128` (`0.1488` vs. `0.3340 ms`, 16.23 vs. 7.23 TOPS) and `1.44x` at `M = 256`.
2. **`rocBLAS` INT8 leads from `M = 1` through `M = 256` among INT8 options** (`0.0819` to `0.0846 ms` up to `M = 128`, reaching `28.66 TOPS`, and `0.1205 ms` / `40.10 TOPS` at `M = 256`).
3. **`rocBLAS` BF16/FP16 hits a 3.9x latency cliff at `M = 2..32` on ROCm 10.2 (`gfx1151`).** At `M = 1`, `rocBLAS` BF16/FP16 dispatches a fast GEMV kernel (`0.0602` / `0.0599 ms`). From `M = 2` to `M = 32`, `rocBLAS` jumps to `0.2327..0.2369 ms`, where **`hipBLASLt` BF16 is `1.78x` to `1.86x` faster** (`0.1268..0.1308 ms`) and remains `1.63x` faster at `M = 64` and `1.15x..1.23x` faster at `M = 128..256`.

**Rerun.** `python3 probes/probe_lds_and_wmma.py` and `python3 probes/probe_tiled_gemm_crossover.py`. Data:
[`results/lds_and_wmma_roofline.json`](../results/lds_and_wmma_roofline.json),
[`results/tiled_gemm_crossover.json`](../results/tiled_gemm_crossover.json).

**Limits.** `N = K = 3072` INT8 weights (`9.0 MiB`) and BF16 weights (`18.0 MiB`) fit inside the 32 MiB MALL; larger multi-layer weight sweeps that miss MALL will be LPDDR5X-bandwidth-bound at small `M` regardless of GEMM library. Sustained 2.90 GHz without STAPM droop depends on the host board's 130+ W PPT budget and cooling.

---

## 6. When is one Zen 5 core faster than a full GPU reduction, and what does coherent UMA handoff cost?

**Status.** **Observed** on the tested workstation.

**Controls.** Coherent ping-pong verifies exact payload accumulation across
2000 CPU-GPU turns (`final_payload = 2201.0`, zero `hipMemcpy`, zero
`hipDeviceSynchronize`). The CPU crossover benchmark places
`__attribute__((noinline))` plus a compiler barrier around the Zen 5 AVX-512
reduction and measures both a cache-warm buffer and a cold rotating 192 MiB
DRAM pool against a GPU kernel performing the complete cross-block `atomicAdd`
scalar reduction.

**Result.**

- Coherent UMA atomic ping-pong round trip: **846.3 ns** (**423.2 ns** one-way,
  about 19x faster than `hipDeviceSynchronize` at 8.0 to 8.5 us).

| Size | CPU warm (us) | CPU cold DRAM (us) | GPU sync (us) | GPU async (us) | Warm vs async | Cold vs async |
| ---: | ---: | ---: | ---: | ---: | --- | --- |
| 1 KiB | 0.004 | 0.034 | 7.80 | 2.19 | CPU (548x) | CPU (64x) |
| 4 KiB | 0.013 | 0.102 | 8.13 | 2.61 | CPU (201x) | CPU (26x) |
| 16 KiB | 0.051 | 0.422 | 9.58 | 3.94 | CPU (77x) | CPU (9.34x) |
| 64 KiB | 0.288 | 1.547 | 14.80 | 9.12 | CPU (32x) | CPU (5.90x) |
| 256 KiB | 1.137 | 6.454 | 27.32 | 19.66 | CPU (17x) | CPU (3.05x) |
| 1 MiB | 4.718 | 24.942 | 32.94 | 20.07 | CPU (4.25x) | GPU (1.24x) |
| 4 MiB | 28.945 | 107.158 | 35.64 | 24.69 | GPU (1.17x) | GPU (4.34x) |

Even cold from LPDDR5X DRAM, one Zen 5 AVX-512 core beats GPU async full
reduction up to 256 KiB (6.454 vs. 19.66 us) and GPU sync up to 1 MiB (24.942
vs. 32.94 us). At 4 MiB, GPU async beats both CPU arms.

**Rerun.** `python3 probes/probe_uma_and_gaps.py`. Data:
[`results/uma_coherence_and_special_pmus.json`](../results/uma_coherence_and_special_pmus.json).

**Limits.** Cross-block GPU `atomicAdd` contention adds roughly 15 us at
256 KiB and above compared with a partial block-sum kernel that leaves the
final reduction fused into a subsequent GPU pass. A fused GPU kernel has no
launch overhead and shifts the crossover downward.

---

## 7. Which ROCm 10.2 GPU counters work, and which built-in formulas are wrong?

**Status.** **Established** on ROCm 10.2 (`gfx1151`, `config.yaml` and
`rocprofv3` live execution).

**Controls.** All 255 raw counters across all 13 blocks were swept in 12 packed
passes (0 errors). Known-size streaming reads (64, 128, 256 MiB) and writes
(64 MiB) served as exact byte-count controls; 4-way LDS bank-conflict kernels
tested `LDSBankConflict`, `LdsLatency`, and `ALUStalledByLDS`.

**Result.**

- **Raw liveness:** 182 / 255 live on base streaming + LDS workloads; **185 /
  255** verified live after adding targeted write, atomic, FP64, and
  transcendental kernels (`SQ_INSTS_VALU_DP`, `SQ_INSTS_VALU_TRANS`,
  `GL2C_ATOMIC`). All 70 remaining zero counters are classified in
  [counter-catalog.md](counter-catalog.md): 14 `SPI_*_CSN` (`aqlprofile` does
  not program `SPI_DEBUG_CNTL.DEBUG_PIPE_SEL`), 11 graphics/RT/sampler/removed
  GDS, 6 Wave64/CWSR, and 39 unexcited compute counters.
- **ROCm Issue #2352 verified fixed:** `GL2C_EA_RDREQ_128B * 128 B` equals
  64.000 MiB (524,291 beats) and 256.000 MiB (2,097,155 beats) to 100.00%.
- **1-cycle `SQ` units:** `SQ_WAVE_CYCLES`, `SQ_WAIT_ANY`, and
  `SQ_WAIT_INST_LDS` count in 1-cycle units on `gfx1151`, not legacy `gfx9`
  quad-cycles (`SQ_WAIT_ANY / SQ_WAVE_CYCLES = 0.997`; multiplying
  `SQ_WAIT_INST_LDS / SQ_WAVE_CYCLES` by 4 gives 193% to 263%).
- **Live derived-metric audit (two corrections from live testing):**
  1. **`LdsLatency` is live (517.48 cycles on 4-way LDS).** Although raw
     `SQ_INST_LEVEL_LDS` reads 0 alone, `rocprofiler-sdk`'s
     `accumulate(SQ_INST_LEVEL_LDS, HIGH_RES)` enables the hardware accumulator.
  2. **`ALUStalledByLDS` has a `(4 / B)` workgroup-batch bug.** Its YAML
     formula `400*SQ_WAIT_INST_LDS/(SQ_WAVES*GRBM_GUI_ACTIVE)` equals
     `(4 / B) * true_stall%`, where `B` is the number of sequential workgroup
     batches on 40 CUs. On `k_lds_bw` (`640 WGs / 160 active = B = 4`), `4 / 4`
     cancels by coincidence (59.37% vs. true 62.23%), while `B = 1` overreports
     4x and `B = 40` underreports 10x. Use `100 * SQ_WAIT_INST_LDS / SQ_WAVE_CYCLES`.
- **ROCm 10.2 mode limits:** `--kernel-trace`, `--hip-graph-trace`, `--pmc`
  (application replay), and `--att` (SQTT) run cleanly. `--pc-sampling-beta-enabled`
  is unsupported (`rc=1`, `ROCm/rocm-systems#3428`); `--replay-mode kernel` and
  `--spm-beta-enabled` abort with `SIGABRT` (`rc=-6`).

![Figure 4: Full-stack Strix Halo telemetry architecture](../assets/fig4_rocm102_pmu_map.svg)

**Rerun.** `python3 probes/probe_pmu_rocm102.py` and
`python3 scripts/generate_counter_catalog.py`. Details:
[pmu-reference.md](pmu-reference.md) and [counter-catalog.md](counter-catalog.md).
Data: [`results/pmu_rocm102_audit.json`](../results/pmu_rocm102_audit.json),
[`results/pmu_255_catalog.json`](../results/pmu_255_catalog.json).

**Limits.** Of the 77 raw counters whose ROCm 10.2 `config.yaml` entry has an
empty description, 25 are directly calibrated on `gfx1151` or root-caused via
register notes; the remaining descriptions in [counter-catalog.md](counter-catalog.md)
are explicitly labeled `Inferred (AMD naming)` and have not been cross-checked
against unpublished AMD internal manuals.

---

## 8. What host, IOMMU, SMU, and NPU telemetry is available on Linux 7.3.9?

**Status.** **Established** on Linux `7.3.9-1-MANJARO` (BIOS 1.07).

**Controls.** RAPL `power/energy-pkg` matches `hwmon` socket PPT within 1.4%
(confirming it includes the GPU GFX rail). `gpu_metrics_v3_0` struct size
equals 264 bytes (`format_revision=3, content_revision=0`) and matches live
`rocm-smi` temperature, clock, and power readings.

**Result.**

- **Live:** `amd_df` (8 PMCs, `rr=1.00`), `amd_l3` (`0x04` lookup state,
  `0xAC/0xAD` sampled latency), `cpu` (5 of 6 GP PMCs free because
  `nmi_watchdog=1` holds one), `ibs_fetch`/`ibs_op`, `amd_iommu_0` (24 events,
  active even under `iommu=pt`), `power`/`power_core`, and zero-sudo 264-byte
  `/sys/class/drm/card*/device/gpu_metrics` (decoded in
  `probes/probe_pmu_rocm102.py`).
- **Gated or absent:** `amd_umc_0..15` nodes open cleanly but return 0 on this
  client APU/BIOS (`umc0_memclk_delta = 0`); use `amd_df` `0x005:0x08` (read)
  and `0x01F:0xFFF` (write) instead. PCI device `0000:c7:00.1` (XDNA 2 NPU) is
  visible and `amdxdna` is loaded, but `/dev/accel/*` is absent because
  `/lib/firmware/amdnpu` is missing on stock Manjaro.

**Rerun.** `python3 probes/probe_pmu_rocm102.py` and
`python3 probes/probe_uma_and_gaps.py`. Data:
[`results/pmu_rocm102_audit.json`](../results/pmu_rocm102_audit.json).

**Limits.** `amd_umc` gating and NPU firmware availability are board/OS
dependent and may change with future BIOS or `linux-firmware` packages.

---

## 9. What does the telemetry stack find on a 54 GB MoE LLM (`NemoChonk-95B`)?

**Status.** **Observed** on `llama.cpp` (`llama-bench`, ROCm 10.2) running
`NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL` (49.70 GiB GGUF, MXFP4 MoE + Q8_0
dense/GDN) on the tested machine.

**Controls.** Unperturbed `--kernel-trace` timings were kept separate from
heavy `--pmc` passes. Heavy `--pmc` passes ran with
`GGML_CUDA_DISABLE_GRAPHS=1` because HIP-Graph replay combined with
`GCEA_SARB_STALLED` / `TD_*` / `GL2C_MC_WRREQ_STALL` triggered a KFD hang
(`rc=-6`) in Pass P2 on decode.

**Result.**

1. **Decode (`tg16`, 28.78 t/s, 19,981 dispatches, 518.2 ms active GPU time,
   0 B scratch):** 150 `hipGraphLaunch` calls cover 84.5% of dispatches; 19,297
   inter-kernel gaps fall between 2 and 10 us, totaling 48.18 ms (**9.3%** of
   active GPU time, 2.47 us mean).
2. **Multi-Token Prediction (`MTP dmax=2`, 21,011 dispatches, 1623.2 ms active
   GPU time):** 115 `hipGraphLaunch` calls cover only 49.3% of dispatches,
   leaving 10,089 eager gaps in 10 to 50 us totaling 327.0 ms (**20.1%** of
   active GPU time; `CPC_ME1_BUSY_FOR_PACKET_DECODE = 29.7%`).
3. **Prefill (`pp512`):** `SQC_LDS_BANK_CONFLICT` records 1.996 billion stall
   cycles, 99.8% inside `mul_mat_q<MXFP4, J=32>` (1.553 billion, 77.8%) and
   `mul_mat_q<Q8_0, J=128>` (438.9 million, 22.0%). Decode `tg16` records 0 LDS
   bank conflicts.
4. **GTT TLB pressure and live ATT stalls:** Global `GRBM_UTCL2_BUSY` reaches
   52.2% on `tg16` (65.8% to 72.9% in `mul_mat_vec_q`), 67.5% on MTP (83.8% to
   85.9% in `mmvq`), and 93.9% in MoE `quantize_mmq_q8_1`. Live `--att` traces
   on `mul_mat_vec_q<Q8_0>` place 96.6% to 97.5% of latency in stalls, with
   98.8% to 99.4% concentrated on a single `s_waitcnt vmcnt(2)` instruction
   (90.4% on `s_waitcnt vmcnt(3)` for `MXFP4`).

![Figure 5: UMA / Zen 5 AVX-512 crossover and 95B MoE LLM telemetry](../assets/fig5_uma_and_llm_forensics.svg)

**Rerun.** Requires a local `llama-bench` binary and model weights; see the
`rocprofv3` commands in [REPRODUCE.md](../REPRODUCE.md). Archived output:
[`results/nemochonk_95b_forensics.json`](../results/nemochonk_95b_forensics.json).

**Limits.** Single-run diagnostic profile on one model and one `llama.cpp`
build. Pass P2 aborted under HIP Graphs (`pass_p2_rc = -6` on `tg16`), so
`GCEA_SARB_STALLED` and `TD_*` counters come from the graph-disabled passes
and should not be extrapolated to graph-enabled dispatch overhead.

---

## 10. Does pinning `DPM=high` improve throughput, and at what power cost?

**Status.** **Observed** in a settled, interleaved AB/BA run (`A1=auto`,
`B1=high`, `B2=high`, `A2=auto`) on the tested workstation
(`power_dpm_force_performance_level` restored to `auto` on exit).

**Controls.** Before every arm, the probe waits at least 5 s until SMU
`gfx_act_pct <= 3%` continuously, then averages 60 samples (3.0 s at 20 Hz) of
true settled idle. Sustained HIP microbenchmarks (`read_16m_mall`,
`read_128m_dram`, `wmma_bf16`) run for 4.5 s after a 0.5 s synced warmup, and
multi-rep `llama-bench` workloads (`Nemotron-30B-A3B` `pp2048 x 4` /
`tg256 x 3`; `NemoChonk-95B-A7B` `pp512 x 3` / `tg64 x 3`) filter telemetry to
active GPU samples (`gfx_act_pct >= 50%`) with the first 1.25 to 1.5 s of each
burst trimmed to remove the SMU rolling-average lag.

**Result.**

- **True settled idle power (`gfx_act <= 2%`):** At true idle (`act = 0.0..1.4%`),
  `DPM=auto` settles to 604 to 685 MHz GFX / 1662 to 1675 MHz FCLK at 22.7 to
  23.7 W socket (`0.04` to `1.54 W` GFX rail). At `0.2%` activity (`B1`),
  `DPM=high` clock-gates the shaders even while reporting 2899 MHz / 2000 MHz
  and idles at **20.6 W socket / 1.58 W GFX** (indistinguishable from `auto`).
  When light desktop GPU wakeups raise activity to `2.0%` (`B2`), forced 2900
  MHz raises socket draw to 37.8 W (`7.60 W` GFX). An earlier un-settled run
  sampled 0.5 s after load (`act = 16..18%`) and overstated the idle delta.
- **Sustained HIP microbenchmarks (`n = 48..68` steady samples, no gain from
  `DPM=high`):**
  - `read_16m_mall`: 1012.44 / 1012.46 GB/s (`auto`, 2826..2827 MHz) vs.
    1012.38 / 1012.40 GB/s (`high`, 2900 MHz).
  - `read_128m_dram`: 237.20 / 229.83 GB/s (`auto`, 2892..2893 MHz) vs.
    235.10 / 231.33 GB/s (`high`, 2900 MHz).
  - `wmma_bf16`: 54.89 / 54.91 TFLOPS (`auto`, 2893 MHz GFX, FCLK throttled
    down to 1695..1929 MHz) vs. 54.89 / 54.88 TFLOPS (`high`, 2900 MHz GFX /
    2000 MHz FCLK).
- **Steady-state multi-rep LLM workloads (`llama-bench`, ROCm 10.2):**

| Model | Arm | DPM | Prefill (t/s) | Prefill power (W) | Prefill GFX (MHz) | Decode (t/s) | Decode power (W) | Decode GFX (MHz) | Decode (tok/J) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Nemotron-30B-A3B (`pp2048`/`tg256`) | A1 | `auto` | 2316.21 | 146.5 | 2667 | 65.99 | 87.3 | 2856 | 0.756 |
| Nemotron-30B-A3B (`pp2048`/`tg256`) | B1 | `high` | 2327.54 | 145.3 | 2746 | 64.69 | 105.8 | 2897 | 0.611 |
| Nemotron-30B-A3B (`pp2048`/`tg256`) | B2 | `high` | 2347.14 | 147.3 | 2774 | 65.84 | 92.8 | 2898 | 0.710 |
| Nemotron-30B-A3B (`pp2048`/`tg256`) | A2 | `auto` | 2287.89 | 147.9 | 2594 | 60.89 | 120.6 | 2848 | 0.505 |
| NemoChonk-95B-A7B (`pp512`/`tg64`) | A1 | `auto` | 1207.21 | 119.6 | 2609 | 33.86 | 85.3 | 2856 | 0.397 |
| NemoChonk-95B-A7B (`pp512`/`tg64`) | B1 | `high` | 1167.88 | 127.0 | 2861 | 33.57 | 94.7 | 2900 | 0.355 |
| NemoChonk-95B-A7B (`pp512`/`tg64`) | B2 | `high` | 1215.66 | 122.5 | 2878 | 34.13 | 80.9 | 2900 | 0.422 |
| NemoChonk-95B-A7B (`pp512`/`tg64`) | A2 | `auto` | 991.64 | 131.7 | 2335 | 33.65 | 92.9 | 2864 | 0.362 |

1. **Steady-state decode is effectively identical under `auto` and `high`.**
   On `NemoChonk-95B` `tg64 x 3` (`±0.10..0.25 t/s` per arm), `auto` averages
   33.76 t/s (89.1 W, 2856..2864 MHz) versus 33.85 t/s (**+0.3%**, 87.8 W, 2900
   MHz) under `high`. On `Nemotron-30B` `tg256 x 3`, the cleanest arms match
   within 0.2% (`A1 auto = 65.99 ± 0.07` at 87.3 W vs. `B2 high = 65.84 ± 0.01`
   at 92.8 W), showing `auto` ramps to 2850+ MHz on its own during sustained
   generation.
2. **Long prefill sees a small clock-hold gain under `high` at similar socket
   power.** On `Nemotron-30B` `pp2048 x 4`, `high` holds 2746..2774 MHz vs.
   `auto` 2594..2667 MHz and averages 2337.3 t/s vs. 2302.1 t/s (**+1.5%**) at
   the same 146..147 W socket power. On `NemoChonk-95B` `pp512 x 3`, the best
   arms are within 0.7% (`1215.7` vs. `1207.2 t/s`), while `high` avoids `A2`'s
   2335 MHz dip (`991.6 ± 111.3 t/s`).

![Figure 6: Tiled GEMM / rocBLAS / hipBLASLt crossovers and settled AB/BA DPM sweep](../assets/fig6_tiled_gemm_and_dpm.svg)

**Rerun.** `python3 probes/probe_dpm_abba.py` (set `ATLAS_LLAMA_BENCH` and
`ATLAS_DPM_MODELS` to include `llama-bench` models). Data:
[`results/dpm_abba_sweep.json`](../results/dpm_abba_sweep.json).

**Limits.** Socket power on a live desktop workstation includes background CPU
tasks (visible in `Nemotron-30B` `A2` decode at 120.6 W / 60.89 t/s and `B1`
decode at 105.8 W / 64.69 t/s, as well as `B2` idle at `act = 2.0%`). Running
on a headless console without desktop activity would tighten per-arm wattage
variance further.
