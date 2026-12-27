# Background and vocabulary

This document defines the hardware path, cache modifiers, address-translation
tiers, and telemetry terms used across the repository from first principles.

## 1. The memory path on Strix Halo

AMD Strix Halo (Ryzen AI Max+ 395) combines 16 Zen 5 CPU cores (two Core
Complex Dies with 32 MiB of CPU L3 each) and an integrated Radeon 8060S GPU
(`gfx1151`, RDNA 3.5, 20 Workgroup Processors / 40 Compute Units) on one package
sharing 128 GiB of LPDDR5X-8000 unified memory. At 8000 MT/s across a 256-bit
interface, the raw wire ceiling is `256.0 GB/s`.

Follow a single 128-byte vector load issued by a GPU wavefront (`Wave32`, 32
lanes):

1. **Per-CU L0 vector cache (`TCP`).** Each of the 40 Compute Units has a 32 KiB
   vector cache (1.25 MiB aggregate across the GPU).
2. **Per-Shader-Array L1 cache (`GL1C`).** Four Shader Arrays each hold a
   256 KiB L1 cache (1 MiB aggregate).
3. **Global L2 cache (`GL2C`).** All 40 CUs share a single 2 MiB global L2
   cache.
4. **External Agent (`GCEA`).** Misses leaving `GL2C` cross the System Arbiter
   (`SARB`) toward the package Data Fabric as 32-byte request beats and return
   as 64-byte beats.
5. **Data Fabric (`amd_df`) and 32 MiB MALL.** Sixteen Coherent Slaves (`CS 0`
   through `CS 15`) partition a 32 MiB Memory-Attached Last-Level (MALL) cache
   (2 MiB per Coherent Slave) in front of the LPDDR5X memory controllers.
6. **Unified LPDDR5X-8000.** Only reads and writes that miss the 32 MiB MALL
   reach DRAM.

This topology explains why two discrete-GPU habits mislead on Strix Halo:

- **GPU cache counters stop before MALL.** `GL2C_EA_RDREQ_DRAM` counts every
  request leaving `GL2C` toward DRAM address space, whether it later hits the
  32 MiB MALL at roughly 900 GB/s or misses to LPDDR5X at roughly 230 GB/s.
  Measuring MALL hits directly requires the Linux Data Fabric PMU (`amd_df`) at
  the Coherent Slaves.
- **CPU and GPU share MALL.** Because the 32 MiB MALL sits inside the Data
  Fabric rather than private to the GPU, a streaming Zen 5 CPU workload evicts
  lines placed in MALL by the GPU (and vice versa).

## 2. Cache modifiers on RDNA 3.5 (`glc`, `slc`, `dlc`)

Global load and store instructions (`global_load_b128`, `global_store_b128`)
carry three one-bit cache-coherency modifiers in the `gfx1151` instruction
encoding:

- **`glc` (globally coherent):** bypasses the per-CU L0 vector cache (`TCP`).
- **`slc` (system-level coherent):** sets streaming/bypass hints at the GPU L2
  level (`GL2C`).
- **`dlc` (device-level coherent):** sets a no-allocate-on-miss policy at the
  device-level fabric cache (the 32 MiB MALL on Strix Halo). Loads with `dlc`
  still hit lines that are already resident in MALL, but misses read from
  LPDDR5X without allocating into or evicting MALL.

On HIP (`hipcc` with ROCm 10.2 targeting `gfx1151`),
`__builtin_nontemporal_load` compiles to `global_load_b128 ... slc dlc`, and
`__builtin_nontemporal_store` compiles to `global_store_b128 ... glc slc dlc`.
As shown in [Findings, Section 2](findings.md#2-which-cache-modifier-keeps-streaming-traffic-out-of-mall),
`dlc` is the bit that prevents streaming reads from evicting hot data from MALL;
`slc` alone does not.

## 3. Address translation on 128 GiB unified memory

On the tested system, the BIOS reserves 2 GiB as a VRAM carveout and exposes
123.5 GiB as Graphics Translation Table (GTT) memory (`ttm.pages_limit=32505856`
in `/proc/cmdline`). Large models (50 to 100 GB) live almost entirely in GTT.

Every GPU memory access translates its virtual address through two GPU TLB
levels before hitting memory:

- **`UTCL1` (per-client L1 TLB):** holds 128 entries per client (256 MiB reach
  with 2 MiB pages; 35 to 49 ns hit latency).
- **`UTCL2` (shared L2 TLB):** holds 1024 entries (2 GiB reach with 2 MiB pages;
  71 to 87 ns hit latency). Misses walk the GPU page tables (about 149 ns total
  at 4 GiB span).
- **Host page backing (`4 KiB` vs. `2 MiB` THP) and IOMMU (`amd_iommu_0`):**
  Memory allocated via `hipMalloc` receives 2 MiB GPU page-table entries (PTEs)
  directly. Memory mapped in user space with `mmap` and registered via
  `hipHostRegister` uses 4 KiB pages unless the mapping is 2 MiB-aligned and
  backed by Transparent Huge Pages (`MADV_HUGEPAGE`, verifiable in
  `/proc/self/smaps`). Even with `iommu=pt` on the kernel command line,
  `amd_iommu_0` records active translation events during GTT traffic.

## 4. Compute units, LDS banks, and matrix instructions

Each of the 20 Workgroup Processors (WGPs) contains two Compute Units (40 CUs
total) and four SIMD32 execution units (80 SIMD32 total).

- **Local Data Share (`LDS`).** Each CU has 64 KiB of low-latency scratchpad
  arranged into 32 banks of 4 bytes each (`bank = (byte_addr / 4) mod 32`).
  When lanes of a 32-thread wavefront read addresses in the same bank (for
  example, stride 4 in `ds_read_b32`), accesses serialize into extra bank-conflict
  cycles. Padding a row by one bank width (`+4 B`, `+8 B`, or `+16 B`) shifts
  successive rows across banks and restores conflict-free access.
- **Wave Matrix Multiply-Accumulate (`WMMA`).** At 2.90 GHz, one CU performs
  512 FLOPs/cycle for `16x16x16` `FP16`, `BF16`, or `IU8` WMMA (59.39 TFLOPS or
  TOPS across 40 CUs) and 1024 OPs/cycle for `IU4` WMMA (118.78 TOPS).
- **`SUDOT4` and `VOPD`.** `v_dot4_i32_iu8` executes four-element INT8 dot
  products on standard VALU lanes without `16`-row matrix padding. `VOPD`
  (dual-issue Wave32 VALU) issues two independent FP32 instructions in one cycle
  per SIMD32 when operands obey the port constraints.
- **VGPRs and scratch spill.** Vector General-Purpose Registers partition each
  SIMD32's register file across resident wavefronts. Exceeding the register
  allocation threshold forces the compiler to spill registers to scratch memory
  in global RAM, sharply lowering throughput.

## 5. Telemetry layers used in this repository

Three independent hardware interfaces observe Strix Halo:

1. **GPU performance counters (`rocprofv3 --pmc`) and Thread Trace (`--att`).**
   ROCm 10.2 exposes 255 raw counters across 13 GPU blocks (`SQ`, `SQG`, `SPI`,
   `TCP`, `GL1C`, `GL1A`, `GL2C`, `GCEA`, `CPC`, `CPF`, `GRBM`, `TA`, `TD`) plus
   155 derived expressions. `--att` records per-instruction hit counts, latency,
   and stall cycles on a target CU.
2. **Linux `perf_event` uncore and host PMUs.** Loading `amd-uncore` exposes
   `amd_df` (Data Fabric 4.5, 8 simultaneous 48-bit PMCs with zero multiplexing),
   `amd_l3` (Zen 5 L3), and `amd_umc_0..15` (client-gated to zero on the tested
   BIOS). Host PMUs also expose `cpu`, `ibs_fetch`, `ibs_op`, `amd_iommu_0`, and
   `power`.
3. **SMU binary sysfs telemetry (`gpu_metrics_v3_0`).** Reading the 264-byte
   file `/sys/class/drm/card*/device/gpu_metrics` requires no root privileges
   and reports live GFX/FCLK/UCLK clocks, socket and rail power (mW),
   temperatures, and STAPM/thermal throttle counters.

## 6. Glossary

| Term | Hardware meaning on Strix Halo (`gfx1151`) |
| --- | --- |
| **MALL** | 32 MiB Memory-Attached Last-Level cache partitioned across 16 Data Fabric Coherent Slaves (2 MiB each), shared by GPU and Zen 5 CPU. |
| **CS (`0..15`)** | Data Fabric Coherent Slaves mediating traffic between masters (`GCM`, `CCM`) and LPDDR5X controllers. |
| **GCM / CCM** | Graphics Coherent Master (`GCM0..7`, GPU) and Core Coherent Master (`CCM0`, `CCM1`, Zen 5 CCD0/CCD1) fabric ports. |
| **Running ratio (`rr`)** | Fraction of a `perf_event` window during which a hardware counter was actively scheduled (`1.00` means zero time multiplexing). |
| **GL0 (`TCP`) / GL1 (`GL1C`) / GL2 (`GL2C`)** | GPU cache hierarchy upstream of the Data Fabric: 32 KiB per CU (L0), 256 KiB per Shader Array (L1), and 2 MiB global (L2). |
| **`glc`, `slc`, `dlc`** | RDNA 3.5 global-memory cache modifier bits; `dlc` controls MALL allocation bypass. |
| **GTT** | Graphics Translation Table: host LPDDR5X memory mapped into GPU virtual address space (123.5 GiB on the tested system). |
| **THP** | Linux Transparent Huge Pages (2 MiB host pages instead of 4 KiB). |
| **`UTCL1` / `UTCL2`** | GPU L1 (128-entry) and L2 (1024-entry) address translation caches. |
| **LDS** | 64 KiB per-CU Local Data Share scratchpad organized as 32 banks of 4 bytes. |
| **WMMA / `SUDOT4` / `VOPD`** | RDNA 3.5 `16x16x16` matrix instructions, 4-way INT8 dot-product instruction, and dual-issue Wave32 VALU instruction format. |
| **ATT / SQTT** | Advanced Thread Trace (Shader Quad Thread Trace), per-instruction hardware stall profiler via `rocprofv3 --att`. |
| **DPM / STAPM** | Dynamic Power Management (`auto` vs. `high` clock policy) and Skin Temperature Aware Power Management (sustained package power limit). |
