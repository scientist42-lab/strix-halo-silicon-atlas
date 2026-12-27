# PMU reference (ROCm 10.2 and Linux 7.3.9)

Hardware performance counter inventory, per-pass hardware slot limits,
live-versus-zero classification, calibrated undocumented counters, derived
metric checks, Data Fabric (`amd_df`) event encodings, and profiling workarounds
on AMD Radeon 8060S (`gfx1151`, RDNA 3.5) and Ryzen AI Max+ 395 (Zen 5,
Family 1Ah Model 70h).

For the full 255-row counter table and all 24 composite derived metrics, see
[counter-catalog.md](counter-catalog.md). For background hardware definitions,
see [background.md](background.md).

## 1. GPU PMU blocks in ROCm 10.2

`rocprofv3 --list-avail` on ROCm 10.2 exposes 469 entries for `gfx1151`: 255
raw hardware counters across 13 blocks plus 214 derived metrics, sums, and
constants (155 explicit derived expressions in
`/opt/rocm/share/rocprofiler-sdk/config.yaml`: 131 simple `_sum`/`_max`/`_min`/`_avr`
reductions and 24 composite formulas).

Sweeping all 255 raw counters across 12 packed passes (up to 47 counters per
pass) returned 0 errors: 182 / 255 live on the base streaming and LDS kernels,
and **185 / 255** verified live after adding targeted write, atomic, FP64, and
transcendental kernels (`probes/probe_uma_and_gaps.py`). Exceeding `Max / pass`
in any block fails with `rocprofiler_create_counter_config` error 38.

| Block | Pipeline stage | Listed | Max / pass | Live / total | Highlights and limits |
| --- | --- | ---: | ---: | ---: | --- |
| `SQ` | Shader Sequencer (Wave32) | 92 | 8 | 66 / 92 | `SQ_WAIT_{ANY,CNT_VMVS,CNT_LGKM,BARRIER,DELAY_ALU,IFETCH}`, `SQ_INSTS_DUAL_VALU_WAVE32`, `SQC_LDS_BANK_CONFLICT`, `SQ_INSTS_VALU_{DP,TRANS}`, `SQC_{D,I}CACHE_*`. No dedicated WMMA raw counter (use `--att`). |
| `SQG` | WGP Sequencer | 9 | 8 | 6 / 9 | `SQG_BUSY_CYCLES`, `SQG_CYCLES` (`WGPUtilization`), `SQG_WAVES`, `SQG_ITEMS`. `REFCLKS` and `WAVES_SAVED/RESTORED` read 0. |
| `SPI` | Shader Processor Input | 16 | 6 | 1 / 16 | Only `SPI_BUSY` (event 283) counts. All 14 `SPI_*_CSN` counters plus `SPI_RA_REQ_NO_ALLOC` read 0 (Section 2.1). |
| `TCP` | Per-CU L0 Vector Cache (32 KiB x 40) | 15 | 4 | 15 / 15 | All 15 live: `TCP_REQ`, `TCP_REQ_MISS`, `TCP_TCP_LATENCY`, `TCP_PENDING_STALL_CYCLES`, `TCP_DATA_FIFO_STALL`, `TCP_GL1_TCP_BACK_PRESSURE`. |
| `GL1C` | Per-SA L1 Cache (256 KiB x 4) | 22 | 4 | 17 / 22 | `GL1C_REQ`, `GL1C_REQ_MISS`, `GL1C_GL2_REQ_READ_LATENCY`, `GL1C_GL2_REQ_WRITE_LATENCY`, `GL1C_STALL_GL2_GL1`, `GL1C_ARB_RET_LEVEL`. |
| `GL2C` | Global L2 Cache (2 MiB) | 22 | 4 | 18 / 22 | `GL2C_HIT`, `GL2C_MISS`, `GL2C_EA_RDREQ_{128B,64B}`, `GL2C_EA_WRREQ_64B`, `GL2C_EA_RDREQ_DRAM`, `GL2C_ATOMIC`, `GL2C_MC_WRREQ_STALL`. |
| `GCEA` | External Agent / Arbiter | 17 | 2 | 16 / 17 | All 17 have blank `description` in `config.yaml`; 16 live (Section 2.2). `GCEA_PRB_REQ` reads 0 even under coherent ping-pong. |
| `CPC` | Compute Command Processor | 23 | 2 | 15 / 23 | `CPC_CPC_STAT_{BUSY,STALL}`, `CPC_ME1_BUSY_FOR_PACKET_DECODE`, `CPC_UTCL1_STALL_ON_TRANSLATION`, `CPC_CPC_UTCL2IU_BUSY`. |
| `GRBM` | Register Bus Manager | 11 | 2 | 10 / 11 | `GRBM_COUNT`, `GRBM_GUI_ACTIVE`, `GRBM_EA_BUSY`, `GRBM_UTCL2_BUSY`, `GRBM_{GL2C,SPI,TA,CPC,CPF}_BUSY` (`GRBM_GDS_BUSY = 0`). |
| `TA` | Texture Addressing | 15 | 2 | 12 / 15 | `TA_TA_BUSY`, `TA_ADDR_STALLED_BY_TC_CYCLES`, `TA_ALIGNER_BUSY`, `TA_{FLAT,BUFFER}_TOTAL_CYCLES`. |
| `TD` | Texture Data Return | 10 | 2 | 6 / 10 | `TD_TD_BUSY`, `TD_INPUT_BUSY`, `TD_TC_RAM_STALL`, `TD_TC_STALL`, `TD_LDS_STALL` (`RAY_TRACING_BVH4` and `SAMPLER_*` read 0). |
| `GL1A` | GL1 Return Arbiter | 2 | 2 | 2 / 2 | `GL1A_BUSY`, `GL1A_CYCLE`. |
| `CPF` | Command Processor Fetcher | 1 | 1 | 1 / 1 | `CPF_CPF_STAT_BUSY`. |

### Classification of the 70 zero counters

| Category | Count | Representative counters and reason |
| --- | ---: | --- |
| `SPI_*_CSN` (`aqlprofile` gap) | 14 | `SPI_CSN_*`, `SPI_RA_*_FULL_CSN`: `aqlprofile` does not program `SPI_DEBUG_CNTL.DEBUG_PIPE_SEL`. |
| Graphics / RT / sampler / removed GDS | 11 | `GRBM_GDS_BUSY`, `SQ_INSTS_GDS`, `SQ_INSTS_EXP*`, `SQ_INSTS_TEX_LOAD`, `SQ_INSTS_*_LDS_PARAM_LOAD`, `GL2C_COMPRESSED_READ_96_REQ`, `TD_RAY_TRACING_BVH4_BUSY`, `TD_SAMPLER_*`. |
| Wave64 / CWSR preemption | 6 | `SQ_WAVE64_INSTS`, `SQ_WAVES_EQ_64`, `SQ*_WAVES_{SAVED,RESTORED}` (`gfx1151` executes Wave32; no preemption triggered). |
| Unexcited or unused compute features | 39 | `GCEA_PRB_REQ` (always 0), `SQ_INST_LEVEL_LDS` (0 raw, live inside derived `LdsLatency`), `SPI_RA_REQ_NO_ALLOC`, `GL2C_EA_RDREQ_{32,96}B`, `SQ_LDS_ATOMIC_RETURN`, `SQ_WAVES_LT_{16,32}`. |

## 2. Undocumented counters, unit traps, and derived metrics

In ROCm 10.2 `config.yaml`, 77 raw `gfx1151` counters have `description: ''`
(17/17 `GCEA`, 18/22 `GL1C`, 10/22 `GL2C`, 11/23 `CPC`, 8/15 `TCP`, 12/92 `SQ`,
1/16 `SPI`). Every blank entry is labeled in [counter-catalog.md](counter-catalog.md)
with its provenance (live calibrated, root-caused, or AMD naming inference).

### 2.1 Why all 14 `SPI_*_CSN` counters read 0

AMD's YAML comment notes that `SPI_CSN_*` and `SPI_RA_*_FULL_CSN` require
programming `SPI_DEBUG_CNTL.DEBUG_PIPE_SEL` to choose a compute shader pipe
(`CS0..CS3`). `aqlprofile` on `gfx1151` leaves this register unprogrammed, so
all 14 `CSN` occupancy-limiter counters (and `SPI_RA_REQ_NO_ALLOC`) return 0.
Diagnose occupancy from `MeanOccupancyPerCU = SQ_WAVE_CYCLES / GRBM_GUI_ACTIVE / 40`
together with `VGPR_Count` and `LDS_Block_Size` from `--kernel-trace`.

### 2.2 Calibrated `GCEA` and `GL2C` counters

| Counter | Event | Provenance | Calibrated meaning and unit on `gfx1151` |
| --- | ---: | --- | --- |
| `GL2C_EA_RDREQ_128B` | 70 | Live measured | Exact 128-byte GL2-to-EA reads. ROCm Issue #2352 (50% underreport) is fixed in ROCm 10.2: 524,291 x 128 B = 64.000 MiB and 2,097,155 x 128 B = 256.000 MiB (100.00%). |
| `GL2C_EA_RDREQ_DRAM` | 110 | Spec + live | RDNA 3.5 counterpart of CDNA `TCC_EA_RDREQ_DRAM`. Counts upstream of MALL (`GL2C_EA_RDREQ_DRAM == GL2C_MC_RDREQ` on both MALL and DRAM tiers). |
| `GCEA_RDRAM_SIZE_REQ` | 77 | Live measured | 32-byte read beats sent from GCEA to Data Fabric (`4.003 x GL2C_EA_RDREQ_128B`). |
| `GCEA_RRET_VLD` | 66 | Live measured | 64-byte read-return beats from Data Fabric (`2.0004 x GL2C_EA_RDREQ_128B`). |
| `GCEA_WDRAM_SIZE_REQ` | 78 | Live measured | 32-byte write beats sent from GCEA to Data Fabric (`2.0006 x GL2C_EA_WRREQ_64B`). |
| `GCEA_WRET_VLD` | 67 | Live measured | 64-byte write-return beats (`1.0005 x GL2C_EA_WRREQ_64B`). |
| `GCEA_SARB_STALLED` | 63 | Spec + live | System Arbiter backpressure cycles from DF/MALL/UMC. `SARB_STALLED / SARB_BUSY` rises from 4.6..5.6x (MALL) to 7.7..10.3x (LPDDR5X) and 26.8x (dirty writeback). |
| `GCEA_PRB_REQ` | 68 | Live measured | Coherency probe requests; reads 0 on `gfx1151` under both isolated GPU traffic and coherent atomic ping-pong. |

### 2.3 `SQ` unit corrections (1-cycle versus legacy 4-cycle text)

Legacy `gfx9` prose in `config.yaml` still calls `SQ_WAVE_CYCLES`,
`SQ_WAIT_ANY`, and `SQ_WAIT_INST_LDS` quad-cycles (4 cycles). Live runs on
`gfx1151` establish that all three report **1-cycle** counts:

- `SQ_WAIT_ANY` is 99.7% of `SQ_WAVE_CYCLES` and 1.005x `SQ_WAIT_CNT_VMVS` on
  streaming DRAM kernels.
- AMD's own `MeanOccupancyPerCU = SQ_WAVE_CYCLES / GRBM_GUI_ACTIVE / CU_NUM`
  uses no factor of 4.
- Scaling `SQ_WAIT_INST_LDS / SQ_WAVE_CYCLES` by 4 gives 193% to 263% on pure
  LDS microkernels, whereas the unscaled ratio lies in 48.3% to 65.8%.

### 2.4 Live check of ROCm 10.2 composite derived metrics

Each composite derived expression in `config.yaml` was tested individually on
`gfx1151` (combining more than four `GL2C` or `accumulate` metrics in one pass
exceeds block slot limits and aborts with `rc=-6`):

| Derived metric | Status on `gfx1151` | Live reading and mechanism |
| --- | --- | --- |
| `ALUStalledByLDS` | Grid-biased (`4/B` bug) | `400*SQ_WAIT_INST_LDS/(SQ_WAVES*GRBM_GUI_ACTIVE)` equals `(4 / B) * true_stall%` where `B` is the number of sequential workgroup batches on 40 CUs. Reads 59.37% (vs. 62.23%) when `B = 4` (640 WGs / 160 active), overreports 4x at `B = 1`, and underreports 10x at `B = 40`. Use `100 * SQ_WAIT_INST_LDS / SQ_WAVE_CYCLES`. |
| `LdsLatency` | Verified live (`accumulate`) | Returns 517.48 cycles on 4-way LDS conflicts via `accumulate(SQ_INST_LEVEL_LDS, HIGH_RES)`, even though raw `SQ_INST_LEVEL_LDS` reads 0 alone. |
| `SIMD_UTILIZATION` | Verified live (`0..1`) | Returns a 0..1 fraction (0.996 on saturated 40-CU LDS, matching `WGPUtilization = 99.59%`). |
| `GDSInsts` | Always zero | Returns 0.0 (GDS was removed on RDNA 3 / 3.5; `SQ_INSTS_GDS = 0`). |
| `FETCH_SIZE`, `WRITE_SIZE` | Verified exact | `FETCH_SIZE` matches 64/128/256 MiB reads to 100.00%; `WRITE_SIZE` reads 64,000.125 KiB on a 64 MiB store (62.5 MiB evicted + 1.5 MiB dirty in 2 MiB GL2). |
| `MeanOccupancyPerCU`, `OccupancyPercent`, `LDSBankConflict`, `L2CacheHit`, `GPUBusy`, `WGPUtilization`, `WriteUnitStalled` | Verified live | Live readings: `MeanOccupancyPerCU = 31.15`, `OccupancyPercent = 95.70%`, `LDSBankConflict = 74.93%` (4-way), `GPUBusy = 100.0%`, `WGPUtilization = 99.59%`, `WriteUnitStalled = 60.97%`. |

## 3. ROCm 10.2 profiling modes and workarounds

| Mode / flag | Status on `gfx1151` | Observed behavior and workaround |
| --- | --- | --- |
| `--kernel-trace` | Live (`rc=0`) | Unperturbed kernel durations, dispatch gaps, VGPR, LDS, and scratch sizes. |
| `--hip-graph-trace` | Live (`rc=0`) | Records per-`hipGraphLaunch` `graph_exec_id` and `kernel_dispatch_count` in JSON/rocpd. |
| `--pmc` (`application` replay) | Live (`rc=0`) | Stable across all 13 blocks within slot limits. Set `GGML_CUDA_DISABLE_GRAPHS=1` for heavy passes (`GCEA_SARB_STALLED`, `TD_*`, `GL2C_MC_WRREQ_STALL`) on HIP-Graph workloads to avoid a KFD GPU hang (`rc=-6`). |
| `--att` (ATT / SQTT) | Live (`rc=0`) | Per-dispatch `stats_ui_output_*.csv` with RDNA 3.5 ISA, hit count, latency, stall, idle, and source line (compile with `-gline-tables-only`) via `librocprof-trace-decoder.so.0.2.2`. Scope with `--att-target-cu 0 --kernel-include-regex ... --kernel-iteration-range "[2-2]"`. One RDNA 3.5 opcode in `gated_delta_net_cuda_hh3` decodes as `v_illegal`. |
| `--pc-sampling-beta-enabled` | Unsupported (`rc=1`) | `rocprofv3-avail info --pc-sampling` returns empty (`ROCm/rocm-systems#3428`). |
| `--replay-mode kernel --kernel-replay-beta-enabled` | `SIGABRT` (`rc=-6`) | Aborts in `correlation_id.cpp` on `gfx1151`. Use multi-pass `application` replay. |
| `--spm-beta-enabled --spm ...` | `SIGABRT` (`rc=-6`) | Aborts during finalization on `gfx1151`. |

## 4. Data Fabric (`amd_df`), `gpu_metrics_v3_0`, and host PMUs (Linux 7.3.9)

Non-root system PMUs require `sysctl -w kernel.perf_event_paranoid=-1` and
`sudo modprobe amd-uncore`.

### 4.1 Data Fabric (`amd_df`, DF 4.5) event map

Strix Halo's `amd_df` PMU supports **8 simultaneous non-multiplexed 48-bit PMCs
(`rr = 1.00`)** per pass, with `perf_event_attr.config` encoded as
`(ev & 0xFF) | (((ev >> 8) & 0x3F) << 32) | ((um & 0xFF) << 8) | (((um >> 8) & 0xF) << 24)`.
Each data beat is 64 bytes.

| Role | Event | Umask | Masters and meaning |
| --- | --- | --- | --- |
| Post-MALL LPDDR5X read | `0x005 + k*0x40` (`k=0..15`) | `0x008` | All masters: LPDDR5X DRAM read misses only (64 B/beat). |
| Pre-MALL total CS read | `0x005 + k*0x40` (`k=0..15`) | `0x020` | All masters: total CS read beats (MALL hits + DRAM misses). `Hit% = 1 - sum(0x08)/sum(0x20)`. |
| LPDDR5X DRAM write | `0x01F + k*0x40` (`k=0..15`) | `0xFFF` | All masters: LPDDR5X DRAM write beats (64 B/beat). Combines with `0x005:0x08` and `0x005:0x20` in one 8-PMC `rr = 1.00` pass. |
| GPU-only pre-MALL CS read | `0x007 + k*0x40` (`k=0..15`) | `0x002` | GPU-only pre-MALL CS reads (omits CPU reads; includes MALL hits). |
| Per-master GPU (`GCM0..7`) | `0x41F + k*0x40` (`k=0..7`, inst 16..23) | `0xFFE` (R) / `0xFFF` (W) | GPU Graphics Coherent Master fabric reads and writes (`CV < 1%` across instances). |
| Per-master CPU CCD0 (`CCM0`) | `0x61E` (inst 24) | `0xFFE` (R) / `0xFFF` (W) | Zen 5 CCD0 fabric reads and writes. |
| Per-master CPU CCD1 (`CCM1`) | `0x65E` (inst 25) | `0xFFE` (R) / `0xFFF` (W) | Zen 5 CCD1 fabric reads and writes. Combines with `GCM` in one 8-PMC `rr = 1.00` pass. |
| Fabric clock (`FCLK`) | `0x000` | `0x001` | Live Data Fabric clock ticks (1886 to 1995 MHz under load). |

### 4.2 Zero-sudo SMU binary telemetry (`gpu_metrics_v3_0`, 264 B)

`/sys/class/drm/card*/device/gpu_metrics` exposes Linux `struct gpu_metrics_v3_0`
(`format_revision = 3`, `content_revision = 0`, 264 bytes, LP64 unpack format
`<HBB49H2xQIH2x4I45H2x8I4x`, implemented in `probes/probe_pmu_rocm102.py`):

- Temperatures (`centi-C`): `temperature_gfx`, `temperature_soc`,
  `temperature_core[16]`, `temperature_skin`.
- Activity and SMU DRAM/IPU counters: `average_gfx_activity`,
  `average_vcn_activity`, `average_ipu_activity[8]`,
  `average_core_c0_activity[16]`, `average_dram_reads`, `average_dram_writes`,
  `average_ipu_reads`, `average_ipu_writes`.
- Power rails (`mW`): `average_socket_power`, `average_ipu_power`,
  `average_apu_power`, `average_gfx_power`, `average_all_core_power`,
  `average_core_power[16]`, `average_sys_power`, `stapm_power_limit`,
  `current_stapm_power_limit`.
- Clocks (`MHz`): `average_gfxclk`, `average_socclk`, `average_vpeclk`,
  `average_ipuclk`, `average_fclk`, `average_vclk`, `average_uclk`,
  `average_mpipuclk`, `current_coreclk[16]`, `current_core_maxfreq`,
  `current_gfx_maxfreq`.
- Seven SMU throttle residency counters: `prochot`, `spl`, `fppt`, `sppt`,
  `thm_core`, `thm_gfx`, `thm_soc`.

### 4.3 Host and uncore PMU summary

| PMU (`sysfs`) | Scope | Status on Linux 7.3.9 | Notes |
| --- | --- | --- | --- |
| `amd_df` (`amd-uncore`) | 16 CS + 32 MiB MALL + GCM/CCM | Live (`rr=1.00`, 8 PMCs/pass) | Section 4.1 (`0x005:0x08/0x20`, `0x01F:0xFFF`, `GCM`/`CCM`). |
| `amd_l3` (`amd-uncore`) | 2x 32 MiB Zen 5 L3 (`CCD0`/`CCD1`) | Live | `0x04` (`L3LookupState`) and `0xAC/0xAD` (`XiSampledLatency`, x 10 ns). |
| `amd_umc_0..15` (`amd-uncore`) | 16 LPDDR5X UMC channels | Gated to 0 | Sysfs nodes open, but counters read 0 on this client APU/BIOS. Use `amd_df`. |
| `cpu` (Zen 5) | 16C / 32T core PMCs | Live (5 of 6 GP PMCs) | `nmi_watchdog=1` reserves 1 of 6 GP PMCs (`k=5` gives `rr=1.00`, `k=6` gives `rr=0.819`). |
| `ibs_fetch` / `ibs_op` | Zen 5 IBS | Live | Delivers `PERF_RECORD_SAMPLE` ring-buffer records (1170 fetch / 744 op in 80 ms). |
| `amd_iommu_0` | GTT DMA translation | Live (24 events) | Active even under `iommu=pt` (`mem_iommu_tlb_pte_{hit,mis}`, `mem_iommu_tlb_pde_{hit,mis}`). |
| `power` / `power_core` | Socket and core RAPL | Live | `power/energy-pkg` includes GPU GFX rail (matches `hwmon` PPT within 1.4%). |
| `gpu_metrics` (`v3.0`) | 264 B SMU binary | Live (zero sudo) | Decoded in `probes/probe_pmu_rocm102.py` (Section 4.2). |
| XDNA 2 NPU (`0000:c7:00.1`) | 50 TOPS NPU (`rev 11`) | Unbound (no firmware) | PCI device present and `amdxdna` loaded; `/dev/accel/*` absent without `/lib/firmware/amdnpu`. |
