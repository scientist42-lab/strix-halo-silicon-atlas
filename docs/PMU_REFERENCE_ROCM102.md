# AMD Strix Halo (`gfx1151`) PMU Reference (ROCm 10.2 & Linux 7.3.9)

Complete hardware performance counter inventory, exact per-pass slot limits, live-vs-zero liveness taxonomy, decoded undocumented counters, derived-metric audit, Data Fabric (`amd_df`) R/W + per-master map, and profiling caveats for AMD Radeon 8060S (`gfx1151`, RDNA 3.5) and Ryzen AI Max+ 395 (Zen 5 Family `1Ah` Model `70h`).

---

## 1. GPU PMU Inventory: All 13 Hardware Blocks (`ROCm 10.2`)

`rocprofv3 --list-avail` on `ROCm 10.2` exposes `469` total entries on `gfx1151`: `255` raw hardware counters across `13` blocks plus `214` derived metrics, sums, and constants (`155` explicit derived formulas in `/opt/rocm/share/rocprofiler-sdk/config.yaml`: `131` simple reductions plus `24` composite metrics). Sweeping all `255` raw counters across `12` packed passes (up to `47` counters per pass) produced `0` errors: `182 / 255` live on the base streaming+LDS workloads and `185 / 255` verified live including targeted write, atomic, FP64, and transcendental excitation (`probe_uma_and_gaps.py`). Exceeding `Max/Pass` in any single block fails with `rocprofiler_create_counter_config` error `38`. For the full counter-by-counter table with hardware event IDs and zero-cause classification, see [`ALL_255_COUNTERS.md`](ALL_255_COUNTERS.md).

| Block | Pipeline Stage | Listed | Max / Pass (HW Slots) | Live / Total | Verified Live Highlights and Caveats |
|---|---|---:|---:|---:|---|
| `SQ` | Shader Sequencer (Wave32) | `92` | `8` | `66 / 92` | `SQ_WAIT_{ANY,CNT_VMVS,CNT_LGKM,BARRIER,DELAY_ALU,IFETCH}`, `SQ_INSTS_DUAL_VALU_WAVE32`, `SQC_LDS_BANK_CONFLICT`, `SQ_INSTS_VALU_{DP,TRANS}`, `SQC_{D,I}CACHE_*`. Zero dedicated WMMA raw counters (use `--att`). |
| `SQG` | WGP Sequencer | `9` | `8` | `6 / 9` | `SQG_BUSY_CYCLES`, `SQG_CYCLES` (`WGPUtilization`), `SQG_WAVES`, `SQG_ITEMS` (`REFCLKS` and `WAVES_SAVED/RESTORED` are `0`). |
| `SPI` | Shader Processor Input | `16` | `6` | `1 / 16` | Only `SPI_BUSY` (`ev=283`) counts. All `14` `SPI_*_CSN` counters plus `SPI_RA_REQ_NO_ALLOC` read `0` (Section 2.1). |
| `TCP` | Per-CU L0 Vector Cache (`32 KiB x 40`) | `15` | `4` | `15 / 15` | 100% live: `TCP_REQ`, `TCP_REQ_MISS`, `TCP_TCP_LATENCY`, `TCP_PENDING_STALL_CYCLES`, `TCP_DATA_FIFO_STALL`, `TCP_GL1_TCP_BACK_PRESSURE`. |
| `GL1C` | Per-SA L1 Cache (`256 KiB x 4`) | `22` | `4` | `17 / 22` | `GL1C_REQ`, `GL1C_REQ_MISS`, `GL1C_GL2_REQ_READ_LATENCY`, `GL1C_GL2_REQ_WRITE_LATENCY`, `GL1C_STALL_GL2_GL1`, `GL1C_ARB_RET_LEVEL`. |
| `GL2C` | Global L2 Cache (`2 MiB`) | `22` | `4` | `18 / 22` | `GL2C_HIT`, `GL2C_MISS`, `GL2C_EA_RDREQ_{128B,64B}`, `GL2C_EA_WRREQ_64B`, `GL2C_EA_RDREQ_DRAM`, `GL2C_ATOMIC`, `GL2C_MC_WRREQ_STALL`. |
| `GCEA` | External Agent / Arbiter | `17` | `2` | `16 / 17` | All 17 have empty `description` in `config.yaml`; 16 live (Section 2.2). `GCEA_PRB_REQ` reads `0` even under coherent ping-pong. |
| `CPC` | Compute Command Processor | `23` | `2` | `15 / 23` | `CPC_CPC_STAT_{BUSY,STALL}`, `CPC_ME1_BUSY_FOR_PACKET_DECODE`, `CPC_UTCL1_STALL_ON_TRANSLATION`, `CPC_CPC_UTCL2IU_BUSY`. |
| `GRBM` | Register Bus Manager | `11` | `2` | `10 / 11` | `GRBM_COUNT`, `GRBM_GUI_ACTIVE`, `GRBM_EA_BUSY`, `GRBM_UTCL2_BUSY`, `GRBM_{GL2C,SPI,TA,CPC,CPF}_BUSY` (`GRBM_GDS_BUSY=0`). |
| `TA` | Texture Addressing | `15` | `2` | `12 / 15` | `TA_TA_BUSY`, `TA_ADDR_STALLED_BY_TC_CYCLES`, `TA_ALIGNER_BUSY`, `TA_{FLAT,BUFFER}_TOTAL_CYCLES`. |
| `TD` | Texture Data Return | `10` | `2` | `6 / 10` | `TD_TD_BUSY`, `TD_INPUT_BUSY`, `TD_TC_RAM_STALL`, `TD_TC_STALL`, `TD_LDS_STALL` (`RAY_TRACING_BVH4` and `SAMPLER_*` are `0`). |
| `GL1A` | GL1 Return Arbiter | `2` | `2` | `2 / 2` | `GL1A_BUSY`, `GL1A_CYCLE`. |
| `CPF` | Command Processor Fetcher | `1` | `1` | `1 / 1` | `CPF_CPF_STAT_BUSY`. |

### Zero-Counter Taxonomy (`70 / 255`)

| Category | Count | Representative Counters & Reason |
|---|---:|---|
| `SPI_*_CSN` (`aqlprofile` gap) | `14` | `SPI_CSN_*`, `SPI_RA_*_FULL_CSN`: `aqlprofile` does not program `SPI_DEBUG_CNTL.DEBUG_PIPE_SEL`. |
| Graphics / RT / Sampler / Removed GDS | `11` | `GRBM_GDS_BUSY`, `SQ_INSTS_GDS`, `SQ_INSTS_EXP*`, `SQ_INSTS_TEX_LOAD`, `SQ_INSTS_*_LDS_PARAM_LOAD`, `GL2C_COMPRESSED_READ_96_REQ`, `TD_RAY_TRACING_BVH4_BUSY`, `TD_SAMPLER_*`. |
| Wave64 / CWSR Preemption | `6` | `SQ_WAVE64_INSTS`, `SQ_WAVES_EQ_64`, `SQ*_WAVES_{SAVED,RESTORED}` (`gfx1151` runs native Wave32; `cwsr_enable=0`). |
| Unexcited / HW-Unused Compute | `39` | `GCEA_PRB_REQ` (always `0`), `SQ_INST_LEVEL_LDS` (reads `0` raw, but works inside derived `LdsLatency` via `accumulate(..., HIGH_RES)`), `SPI_RA_REQ_NO_ALLOC`, `GL2C_EA_RDREQ_{32,96}B`, `SQ_LDS_ATOMIC_RETURN`, `SQ_WAVES_LT_{16,32}`. |

*Artifacts:* `results/pmu_rocm102_audit.json`, `results/pmu_255_catalog.json`, `results/uma_coherence_and_special_pmus.json`.

---

## 2. Decoded Undocumented Counters (`77 / 255`), Unit Traps, and Derived Metrics

In ROCm `10.2` `config.yaml`, `77` raw `gfx1151` counters have empty `description: ''` strings (`17/17` `GCEA`, `18/22` `GL1C`, `10/22` `GL2C`, `11/23` `CPC`, `8/15` `TCP`, `12/92` `SQ`, `1/16` `SPI`). Every blank counter is cataloged with explicit provenance in [`ALL_255_COUNTERS.md`](ALL_255_COUNTERS.md).

### 2.1 Why All 14 `SPI_*_CSN` Counters Read `0`

AMD's register note in `config.yaml` documents that `SPI_CSN_*` and `SPI_RA_*_FULL_CSN` require programming `SPI_DEBUG_CNTL.DEBUG_PIPE_SEL` to select a compute shader pipe (`CS0..CS3`). `aqlprofile` on `gfx1151` does not program this privileged register, leaving all 14 `CSN` occupancy-limiter counters (plus `SPI_RA_REQ_NO_ALLOC`) at `0`. Diagnose occupancy limits via `MeanOccupancyPerCU = SQ_WAVE_CYCLES / GRBM_GUI_ACTIVE / 40` combined with `VGPR_Count` and `LDS_Block_Size` from `--kernel-trace`.

### 2.2 Calibrated `GCEA` and `GL2C` Memory Counters

| Counter | HW Event | Provenance | Exact Calibrated Meaning and Unit on `gfx1151` |
|---|---:|---|---|
| `GL2C_EA_RDREQ_128B` | `GL2C 70` | Live measured | Exact 128-byte GL2->EA reads. ROCm Issue `#2352` (`50%` underreport) is fixed in ROCm `10.2`: `524291 * 128 B = 64.000 MiB`, `2097155 * 128 B = 256.000 MiB` (`100.00%` exact). |
| `GL2C_EA_RDREQ_DRAM` | `GL2C 110` | Spec + live | RDNA 3.5 equivalent of CDNA `TCC_EA_RDREQ_DRAM` (DRAM address space vs. PCIe/MMIO). Counts upstream of MALL (`GL2C_EA_RDREQ_DRAM == GL2C_MC_RDREQ` identically on MALL and DRAM tiers). |
| `GCEA_RDRAM_SIZE_REQ` | `GCEA 77` | Live measured | **32-byte read beats** sent from GCEA to Data Fabric (`4.003 x GL2C_EA_RDREQ_128B`). |
| `GCEA_RRET_VLD` | `GCEA 66` | Live measured | **64-byte read-return beats** returning from Data Fabric (`2.0004 x GL2C_EA_RDREQ_128B`). |
| `GCEA_WDRAM_SIZE_REQ` | `GCEA 78` | Live measured | **32-byte write beats** sent from GCEA to Data Fabric (`2.0006 x GL2C_EA_WRREQ_64B`). |
| `GCEA_WRET_VLD` | `GCEA 67` | Live measured | **64-byte write-return beats** (`1.0005 x GL2C_EA_WRREQ_64B`). |
| `GCEA_SARB_STALLED` | `GCEA 63` | Spec + live | System Arbiter backpressure cycles from DF/MALL/UMC. `SARB_STALLED / SARB_BUSY` rises from `4.6..5.6x` (MALL) to `7.7..10.3x` (LPDDR5X) and `26.8x` (dirty writeback). |
| `GCEA_PRB_REQ` | `GCEA 68` | Live measured | Coherency probe requests; reads `0` on `gfx1151` under both isolated GPU traffic and coherent atomic ping-pong. |

### 2.3 `SQ` Counter Unit Corrections (`1-Cycle` vs. Legacy `4-Cycle` Text)

Legacy `gfx9` prose inside `config.yaml` still describes `SQ_WAVE_CYCLES`, `SQ_WAIT_ANY`, and `SQ_WAIT_INST_LDS` as *"quad-cycles (4 cycles)"*. Live verification on `gfx1151` proves all three count in **1-cycle** units:

- `SQ_WAIT_ANY` equals `99.7%` of `SQ_WAVE_CYCLES` and `1.005x` `SQ_WAIT_CNT_VMVS` on streaming DRAM kernels.
- AMD's own `gfx1151` formula `MeanOccupancyPerCU = SQ_WAVE_CYCLES / GRBM_GUI_ACTIVE / CU_NUM` uses no `4x` factor.
- Multiplying `SQ_WAIT_INST_LDS / SQ_WAVE_CYCLES` by `4` yields `193%` to `263%` on pure LDS kernels, whereas the unscaled `1x` ratio lies cleanly in `48.3%` to `65.8%`.

### 2.4 Live Audit of `ROCm 10.2` Derived Metrics (`24` Composite Formulas)

Live-testing individual composite derived expressions from `/opt/rocm/share/rocprofiler-sdk/config.yaml` on `gfx1151` (combining >4 `GL2C` or `accumulate` metrics in one pass aborts with `rc=-6` due to hardware slot limits) reveals one subtle grid-dependent bug and clarifies two surprising behaviors (full 24-row table in [`ALL_255_COUNTERS.md`](ALL_255_COUNTERS.md)):

| Derived Metric | Live Status on `gfx1151` | Verified Live Reading & Exact Mechanism |
|---|---|---|
| `ALUStalledByLDS` | **GRID-BIASED (`4 / B` bug)** | Formula `400*SQ_WAIT_INST_LDS/(SQ_WAVES*GRBM_GUI_ACTIVE)` equals `(4 / B) * true_stall%` where `B` is the number of sequential workgroup batches on the 40 CUs. It accidentally reads `59.37%` (vs. true `62.23%`) when `B = 4` (`640 WGs / 160 active`), but overreports `4x` at `B = 1` and underreports `10x` at `B = 40`. Use `100 * SQ_WAIT_INST_LDS / SQ_WAVE_CYCLES`. |
| `LdsLatency` | **VERIFIED LIVE (`accumulate`)** | Returns **`517.48 cycles`** on 4-way LDS conflicts! Although raw `SQ_INST_LEVEL_LDS` reads `0`, `rocprofiler-sdk`'s `accumulate(SQ_INST_LEVEL_LDS, HIGH_RES)` activates the hardware accumulator mode. |
| `SIMD_UTILIZATION` | **VERIFIED LIVE (`0..1`)** | Returns a `0..1` fraction (**`0.996`** on saturated 40-CU LDS, matching `WGPUtilization = 99.59%`). |
| `GDSInsts` | **ALWAYS ZERO** | Returns `0.0` (Global Data Share removed on RDNA 3 / 3.5; `SQ_INSTS_GDS = 0`). |
| `FETCH_SIZE`, `WRITE_SIZE` | **VERIFIED EXACT** | `FETCH_SIZE` matches `64 / 128 / 256 MiB` reads to `100.00%`; `WRITE_SIZE` measures `64,000.125 KiB` on a `64 MiB` store (`62.5 MiB` evicted + `1.5 MiB` retained dirty in `2 MiB` GL2). |
| `MeanOccupancyPerCU`, `OccupancyPercent`, `LDSBankConflict`, `L2CacheHit`, `GPUBusy`, `WGPUtilization`, `WriteUnitStalled` | **VERIFIED LIVE** | Live verified on `gfx1151`: `MeanOccupancyPerCU = 31.15`, `OccupancyPercent = 95.70%`, `LDSBankConflict = 74.93%` (4-way), `GPUBusy = 100.0%`, `WGPUtilization = 99.59%`, `WriteUnitStalled = 60.97%`. |

---

## 3. ROCm 10.2 Profiling Modes and Workarounds on `gfx1151`

| Mode / CLI Flag | Status on `gfx1151` | Verified Behavior and Workarounds |
|---|---|---|
| `--kernel-trace` | LIVE (`rc=0`) | Unperturbed kernel durations, exact inter-kernel dispatch gaps, VGPR, LDS, and Scratch sizes. |
| `--hip-graph-trace` | LIVE (`rc=0`) | Emits per-`hipGraphLaunch` records (`graph_exec_id`, `kernel_dispatch_count`) in JSON/rocpd. |
| `--pmc` (`application` replay) | LIVE (`rc=0`) | Stable across all 13 blocks within slot limits. **Workaround:** pass `GGML_CUDA_DISABLE_GRAPHS=1` when collecting heavy `--pmc` passes (`GCEA_SARB_STALLED`, `TD_*`, `GL2C_MC_WRREQ_STALL`) on HIP-Graph workloads to prevent a KFD GPU hang (`rc=-6`) and timestamp inflation in `counter_collection.csv`. |
| `--att` (Advanced Thread Trace / SQTT) | LIVE (`rc=0`) | Emits per-dispatch CSVs (`stats_ui_output_*.csv`) with RDNA 3.5 ISA, `Hitcount`, `Latency`, `Stall`, `Idle`, and C++ source lines (compile with `-gline-tables-only` to populate source column) via `librocprof-trace-decoder.so.0.2.2`. Scope with `--att-target-cu 0 --kernel-include-regex ... --kernel-iteration-range "[2-2]"`. Minor decoder quirk: one RDNA 3.5 opcode in `gated_delta_net_cuda_hh3` decodes as `v_illegal`. |
| `--pc-sampling-beta-enabled` | UNSUPPORTED (`rc=1`) | `rocprofv3-avail info --pc-sampling` returns empty; tracked in `ROCm/rocm-systems#3428`. |
| `--replay-mode kernel --kernel-replay-beta-enabled` | SIGABRT (`rc=-6`) | Aborts in `correlation_id.cpp` on `gfx1151`. Use multi-pass `application` replay. |
| `--spm-beta-enabled --spm ...` | SIGABRT (`rc=-6`) | Aborts during finalization on `gfx1151`. |

---

## 4. Data Fabric (`amd_df`), `gpu_metrics_v3_0`, and Host PMUs (Linux `7.3.9`)

Requires `sysctl -w kernel.perf_event_paranoid=-1` for non-root system PMUs and `sudo modprobe amd-uncore` for Data Fabric (`amd_df`) and L3 (`amd_l3`).

### 4.1 Complete Strix Halo Data Fabric (`amd_df`, DF 4.5) Event Map

Strix Halo's `amd_df` PMU supports **8 simultaneous non-multiplexed 48-bit PMCs (`running_ratio = 1.00`)** per pass (encoding: `config = (ev & 0xFF) | (((ev >> 8) & 0x3F) << 32) | ((um & 0xFF) << 8) | (((um >> 8) & 0xF) << 24)`). Each data beat equals `64 B`.

| DF Role | `event` | `umask` | Masters & Exact Meaning |
|---|---|---|---|
| **Post-MALL LPDDR5X Read** | `0x005 + k*0x40` (`k=0..15`) | `0x008` | **All masters:** true LPDDR5X DRAM read misses only (64 B/beat). |
| **Pre-MALL Total CS Read** | `0x005 + k*0x40` (`k=0..15`) | `0x020` | **All masters:** total Coherent Slave read beats (MALL hits + DRAM misses). `MALL_Hit% = 1 - sum(0x08)/sum(0x20)`. |
| **LPDDR5X DRAM Write** | `0x01F + k*0x40` (`k=0..15`) | `0xFFF` | **All masters:** LPDDR5X DRAM write beats (64 B/beat). Combines with `0x005:0x08` + `0x005:0x20` in one 8-PMC `rr=1.00` pass (e.g., 3 RD + 2 Pre-MALL + 3 WR sampled channels scaled by `16/n`). |
| **GPU-Only Pre-MALL CS Read** | `0x007 + k*0x40` (`k=0..15`) | `0x002` | **GPU-only** pre-MALL CS reads (misses CPU reads and includes MALL hits; prefer `0x005:0x20` for all-master totals). |
| **Per-Master GPU (`GCM0..7`)** | `0x41F + k*0x40` (`k=0..7`, inst `16..23`) | `0xFFE` (R) / `0xFFF` (W) | Isolates pure GPU Graphics Coherent Master fabric read/write traffic (`CV < 1%` across instances). |
| **Per-Master CPU CCD0 (`CCM0`)** | `0x61E` (inst `24`) | `0xFFE` (R) / `0xFFF` (W) | Isolates Zen 5 CCD0 fabric read/write traffic. |
| **Per-Master CPU CCD1 (`CCM1`)** | `0x65E` (inst `25`) | `0xFFE` (R) / `0xFFF` (W) | Isolates Zen 5 CCD1 fabric read/write traffic. Combines with `GCM` in one 8-PMC `rr=1.00` pass. |
| **Fabric Clock (`FCLK`)** | `0x000` | `0x001` | Live Data Fabric clock ticks (`1903..1983 MHz` under load). |

### 4.2 Zero-Sudo SMU Binary Telemetry (`gpu_metrics_v3_0`, `264 B`)

`/sys/class/drm/card*/device/gpu_metrics` exposes Linux `struct gpu_metrics_v3_0` (`format_revision=3, content_revision=0, 264 B`, LP64 unpack format `<HBB49H2xQIH2x4I45H2x8I4x`, implemented in `probes/probe_pmu_rocm102.py`):

- **Temperatures (`centi-C`):** `temperature_gfx`, `temperature_soc`, `temperature_core[16]`, `temperature_skin`.
- **Activity & SMU DRAM/IPU counters:** `average_gfx_activity`, `average_vcn_activity`, `average_ipu_activity[8]`, `average_core_c0_activity[16]`, `average_dram_reads`, `average_dram_writes`, `average_ipu_reads`, `average_ipu_writes`.
- **Power rails (`mW`):** `average_socket_power`, `average_ipu_power`, `average_apu_power`, `average_gfx_power`, `average_all_core_power`, `average_core_power[16]`, `average_sys_power`, `stapm_power_limit`, `current_stapm_power_limit`.
- **Clocks (`MHz`):** `average_gfxclk`, `average_socclk`, `average_vpeclk`, `average_ipuclk`, `average_fclk`, `average_vclk`, `average_uclk`, `average_mpipuclk`, `current_coreclk[16]`, `current_core_maxfreq`, `current_gfx_maxfreq`.
- **7 SMU throttle residency counters:** `prochot`, `spl`, `fppt`, `sppt`, `thm_core`, `thm_gfx`, `thm_soc`.

### 4.3 Host & Uncore System PMU Summary

| PMU (`sysfs`) | Hardware Scope | Live Status on Linux `7.3.9` | Notes and Exact Formulas |
|---|---|---|---|
| `amd_df` (`amd-uncore`) | 16x CS + 32 MiB MALL + GCM/CCM | LIVE (`rr=1.00`, 8 PMCs/pass) | See Section 4.1 (`0x005:0x08/0x20`, `0x01F:0xFFF`, `GCM`/`CCM`). |
| `amd_l3` (`amd-uncore`) | 2x 32 MiB Zen 5 L3 (`CCD0`/`CCD1`) | LIVE | `0x04` (`L3LookupState`: hit/miss masks per CCD) and `0xAC/0xAD` (`XiSampledLatency`, `* 10 ns` per sampled request). |
| `amd_umc_0..15` (`amd-uncore`) | 16x LPDDR5X UMC channels | Client-gated (`0`) | Sysfs nodes open cleanly, but `UMC_PerfMonCntr` reads `0` (`umc0_memclk_delta = 0`) on client APU/BIOS. Use `amd_df` `0x005:0x08` (R) and `0x01F:0xFFF` (W) instead. |
| `cpu` (Zen 5) | 16C / 32T Core PMCs | LIVE (`5/6` GP PMCs) | `nmi_watchdog=1` reserves 1 of 6 GP PMCs (`k=5` -> `rr=1.00`, `k=6` -> `rr=0.819`). |
| `ibs_fetch` / `ibs_op` | Zen 5 Instruction-Based Sampling | LIVE | Delivers `PERF_RECORD_SAMPLE` ring-buffer records (`1170` fetch / `744` op samples in `80 ms`). |
| `amd_iommu_0` | GTT DMA Translation | LIVE (24 events) | Key events: `mem_trans_total`, `mem_iommu_tlb_pte_{hit,mis}`, `mem_iommu_tlb_pde_{hit,mis}`, `mem_pass_untrans`. Active even under `iommu=pt`. |
| `power` / `power_core` | Socket & Core RAPL | LIVE | `power/energy-pkg` includes the GPU GFX rail (matches `hwmon` PPT within `1.4%`). |
| `gpu_metrics` (`v3.0`) | `264 B` SMU sysfs binary | LIVE (zero sudo) | Full binary decoder in `probes/probe_pmu_rocm102.py` (Section 4.2). |
| XDNA 2 NPU (`0000:c7:00.1`) | 50 TOPS NPU (`rev 11`) | Unbound (no firmware) | PCI device present and `amdxdna` module loaded, but `/dev/accel/*` is absent because `/lib/firmware/amdnpu` is missing on stock Manjaro. |

*Artifacts:* `results/pmu_rocm102_audit.json`, `results/pmu_255_catalog.json`, `results/df_mall_direct_counters.json`, `results/uma_coherence_and_special_pmus.json`.
