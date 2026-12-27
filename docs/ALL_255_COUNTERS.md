# Complete `gfx1151` Hardware Counter & Derived Metric Catalog (`ROCm 10.2`)

Exhaustive searchable reference of all **255 raw GPU hardware counters** across all **13 blocks** plus all **24 non-trivial derived metrics** (from `155` derived formulas including `_sum`/`_max`/`_min`/`_avr` reductions) exposed by `rocprofv3 --list-avail` on AMD Radeon 8060S (`gfx1151`, ROCm `10.2`).

- **Base two-kernel sweep (`stream_64M` + `compute_lds`):** `182 / 255` live (`0` errors).
- **Including targeted write/atomic/DP/transcendental excitation (`probe_uma_and_gaps.py`):** `185 / 255` verified live.
- **Remaining `70` zero counters classified by cause:** `14` `SPI_CSN` (`aqlprofile` missing `DEBUG_PIPE_SEL`), `11` graphics/RT/sampler/removed-GDS, `6` Wave64/CWSR preemption, and `39` unexcited compute features.
- **Blank `description: ''` in ROCm 10.2 `config.yaml`:** `77 / 255` counters (every blank entry below is either calibrated live on `gfx1151` or explicitly tagged as `Inferred (AMD naming)`).

## Block Overview

| Block | Pipeline Stage | Raw Counters | Max / Pass | Base Live | Verified Live | Blank YAML Desc |
|---|---|---:|---:|---:|---:|---:|
| [`SQ`](#sq) | Shader Sequencer (Wave32, 40 CU) | `92` | `8` | `64` | `66` | `12` |
| [`SQG`](#sqg) | Workgroup Processor (20 WGP) | `9` | `8` | `6` | `6` | `0` |
| [`SPI`](#spi) | Shader Processor Input | `16` | `6` | `1` | `1` | `1` |
| [`TCP`](#tcp) | Per-CU L0 Vector Cache (32 KiB x 40) | `15` | `4` | `15` | `15` | `8` |
| [`GL1C`](#gl1c) | Per-SA L1 Cache (256 KiB x 4) | `22` | `4` | `17` | `17` | `18` |
| [`GL1A`](#gl1a) | GL1 Return Arbiter | `2` | `2` | `2` | `2` | `0` |
| [`GL2C`](#gl2c) | Global L2 Cache (2 MiB) | `22` | `4` | `17` | `18` | `10` |
| [`GCEA`](#gcea) | External Agent / System Arbiter | `17` | `2` | `16` | `16` | `17` |
| [`CPC`](#cpc) | Compute Command Processor | `23` | `2` | `15` | `15` | `11` |
| [`CPF`](#cpf) | Command Processor Fetcher | `1` | `1` | `1` | `1` | `0` |
| [`GRBM`](#grbm) | Graphics Register Bus Manager | `11` | `2` | `10` | `10` | `0` |
| [`TA`](#ta) | Texture Addressing | `15` | `2` | `12` | `12` | `0` |
| [`TD`](#td) | Texture Data Return | `10` | `2` | `6` | `6` | `0` |

## Audit of Non-Trivial Derived Metrics (`ROCm 10.2` `config.yaml`)

Out of `155` `gfx1151` derived expressions (`131` simple `_sum`/`_max`/`_min`/`_avr` reductions + `24` composite metrics), every key metric was live-tested individually on `gfx1151` (combining >4 `GL2C` or `accumulate` metrics in one pass triggers `rocprofv3` slot abort `rc=-6`):

| Derived Metric | Status on `gfx1151` | ROCm 10.2 Expression | Audit Finding |
|---|---|---|---|
| `ALUStalledByLDS` | **GRID-BIASED (4/B bug)** | `400*reduce(SQ_WAIT_INST_LDS,sum)/reduce(SQ_WAVES,sum)/reduce(GRBM_GUI_ACTIVE,max)` | Formula 400*SQ_WAIT_INST_LDS/(SQ_WAVES*GRBM_GUI_ACTIVE) scales as (4/B)*true_stall% where B is sequential WG batches: reads 59.4% vs 62.2% when B=4, but overreports 4x at B=1 and underreports 10x at B=40. Use 100*SQ_WAIT_INST_LDS/SQ_WAVE_CYCLES. |
| `CU_NUM` | **HW CONSTANT** | `simd_count/simd_per_cu` | 40 CUs on Radeon 8060S (gfx1151). |
| `FETCH_SIZE` | **VERIFIED EXACT** | `(GL2C_EA_RDREQ_32B_sum*32+GL2C_EA_RDREQ_64B_sum*64+GL2C_EA_RDREQ_96B_sum*96+GL2C_EA_RDREQ_128B_sum*128)/1024` | ROCm #2352 fixed in ROCm 10.2: GL2C_EA_RDREQ_128B * 128 / 1024 matches 64/128/256 MiB to 100.00% (counts upstream of 32 MiB MALL). |
| `GDSInsts` | **ALWAYS ZERO** | `reduce(SQ_INSTS_GDS,sum)/reduce(SQ_WAVES,sum)` | Global Data Share (GDS) was removed on RDNA 3 / 3.5 (live verified 0.0; SQ_INSTS_GDS = 0). |
| `GPUBusy` | **VERIFIED LIVE** | `100*reduce(GRBM_GUI_ACTIVE,max)/reduce(GRBM_COUNT,max)` | 100 * GRBM_GUI_ACTIVE / GRBM_COUNT (live verified 100.0%). |
| `GPU_UTIL` | **VERIFIED LIVE** | `100*reduce(GRBM_GUI_ACTIVE,max)/reduce(GRBM_COUNT,max)` | Alias of GPUBusy. |
| `L2CacheHit` | **VERIFIED LIVE** | `100*reduce(GL2C_HIT,sum)/(reduce(GL2C_HIT,sum)+reduce(GL2C_MISS,sum))` | 100 * GL2C_HIT / (GL2C_HIT + GL2C_MISS); drops from 95.9% at 2 MiB to 0.01% at 8 MiB. |
| `LDSBankConflict` | **VERIFIED LIVE** | `100*reduce(SQC_LDS_BANK_CONFLICT,sum)/reduce(SQC_LDS_IDX_ACTIVE,sum)` | 100 * SQC_LDS_BANK_CONFLICT / SQC_LDS_IDX_ACTIVE; live verified 74.93% on 4-way LDS (0.0% clean/padded). |
| `LdsLatency` | **VERIFIED LIVE (accumulate)** | `reduce(accumulate(SQ_INST_LEVEL_LDS, HIGH_RES),sum)/reduce(SQ_INSTS_LDS,sum)` | Returns 517.48 cycles on 4-way LDS conflict via rocprofiler-sdk accumulate(SQ_INST_LEVEL_LDS, HIGH_RES) even though raw SQ_INST_LEVEL_LDS alone reads 0. |
| `MAX_WAVE_SIZE` | **HW CONSTANT** | `wave_front_size` | 32 (Wave32 native on RDNA 3.5). |
| `MeanOccupancyPerActiveCU` | **VERIFIED LIVE** | `reduce(SQ_WAVE_CYCLES,sum)/reduce(SQ_BUSY_CYCLES,sum)` | SQ_WAVE_CYCLES / SQ_BUSY_CYCLES. |
| `MeanOccupancyPerCU` | **VERIFIED EXACT** | `reduce(SQ_WAVE_CYCLES,sum)/reduce(GRBM_GUI_ACTIVE,max)/CU_NUM` | Uses 1-cycle SQ_WAVE_CYCLES / GRBM_GUI_ACTIVE / 40 without legacy 4x scaling; live verified 31.15 waves/CU on LDS and 31.7 on WMMA. |
| `MemUnitBusy` | **VERIFIED LIVE** | `100*reduce(TA_TA_BUSY,max)/reduce(GRBM_GUI_ACTIVE,max)` | 100 * TA_TA_BUSY / GRBM_GUI_ACTIVE. |
| `OccupancyPercent` | **VERIFIED EXACT** | `100*reduce(SQ_WAVE_CYCLES,sum)/reduce(GRBM_GUI_ACTIVE,max)/CU_NUM/32` | Normalizes MeanOccupancyPerCU against 32 wave32/CU hardware ceiling (live verified 95.70% on 4-way LDS). |
| `SALUInsts` | **VERIFIED LIVE** | `reduce(SQ_INSTS_SALU,sum)/reduce(SQ_WAVES,sum)` | SQ_INSTS_SALU / SQ_WAVES. |
| `SE_NUM` | **HW CONSTANT** | `array_count/simd_arrays_per_engine` | Shader Engine count. |
| `SFetchInsts` | **VERIFIED LIVE** | `reduce(SQ_INSTS_SMEM,sum)/reduce(SQ_WAVES,sum)` | SQ_INSTS_SMEM / SQ_WAVES. |
| `SIMD_NUM` | **HW CONSTANT** | `simd_count` | 80 SIMD32 units (20 WGPs x 4 SIMD32). |
| `SIMD_UTILIZATION` | **VERIFIED LIVE (0..1)** | `reduce(SQ_BUSY_CYCLES,sum)/reduce(GRBM_COUNT,max)/(SIMD_NUM/4)` | Reports 0..1 fraction (0.996 on saturated 40-CU LDS kernel, matching WGPUtilization = 99.59%). |
| `VALUInsts` | **VERIFIED LIVE** | `reduce(SQ_INSTS_VALU,sum)/reduce(SQ_WAVES,sum)` | SQ_INSTS_VALU / SQ_WAVES. |
| `WGPUtilization` | **VERIFIED LIVE** | `100*reduce(SQG_BUSY_CYCLES,sum)/reduce(SQG_CYCLES,sum)` | 100 * SQG_BUSY_CYCLES / SQG_CYCLES across all 20 WGPs (live verified 99.59%). |
| `WRITE_SIZE` | **VERIFIED EXACT** | `((GL2C_MC_WRREQ_sum-GL2C_EA_WRREQ_64B_sum)*32+GL2C_EA_WRREQ_64B_sum*64)/1024` | Live verified 64,000.125 KiB on 64 MiB store (62.5 MiB evicted from GL2 + 1.5 MiB retained dirty in 2 MiB GL2). |
| `Wavefronts` | **VERIFIED LIVE** | `reduce(SQ_WAVES,sum)` | Total wave32 wavefronts launched (reduce(SQ_WAVES, sum)). |
| `WriteUnitStalled` | **VERIFIED LIVE** | `100*GL2C_WRREQ_STALL_max/reduce(GRBM_GUI_ACTIVE,max)` | 100 * GL2C_WRREQ_STALL_max / GRBM_GUI_ACTIVE (live verified 60.97% on 64 MiB store). |

## SQ

Stage: **Shader Sequencer (Wave32, 40 CU)** | Hardware slots per pass: **`8`** | Verified live: **`66 / 92`**.

| Counter | HW Event | Status | Provenance | Description / Calibrated Meaning |
|---|---:|---|---|---|
| `SQC_DCACHE_BUSY_CYCLES` | `292` | LIVE | ROCm 10.2 YAML | Clock cycles while cache is reporting that it is busy. (No-Masking, nondeterministic, unwindowed) |
| `SQC_DCACHE_HITS` | `294` | LIVE | ROCm 10.2 YAML | Number of cache hits. (per-SQ, per-Bank, nondeterministic) |
| `SQC_DCACHE_INFLIGHT_LEVEL` | `276` | ZERO (unexcited) | ROCm 10.2 YAML | Level count total outstanding transactions in data cache (per-SQ, nondeterministic) |
| `SQC_DCACHE_INPUT_VALID_READYB` | `281` | LIVE | ROCm 10.2 YAML | Input stalled by SQC (per-SQ, nondeterministic, unwindowed) |
| `SQC_DCACHE_MISSES` | `295` | LIVE | ROCm 10.2 YAML | Number of cache misses, includes uncached requests. (per-SQ, per-Bank, nondeterministic) |
| `SQC_DCACHE_MISSES_DUPLICATE` | `296` | LIVE | ROCm 10.2 YAML | Number of misses that were duplicates (access to a non-resident, miss pending CL). (per-SQ, per-Bank, nondeterministic) |
| `SQC_DCACHE_REQ` | `293` | LIVE | ROCm 10.2 YAML | Number of requests (post-bank-serialization). (per-SQ, per-Bank) |
| `SQC_DCACHE_REQ_READ_1` | `306` | LIVE | ROCm 10.2 YAML | Number of constant cache 1 dw read requests. (per-SQ) |
| `SQC_DCACHE_REQ_READ_16` | `310` | ZERO (unexcited) | ROCm 10.2 YAML | Number of constant cache 16 dw read requests. (per-SQ) |
| `SQC_DCACHE_REQ_READ_2` | `307` | LIVE | ROCm 10.2 YAML | Number of constant cache 2 dw read requests. (per-SQ) |
| `SQC_DCACHE_REQ_READ_4` | `308` | LIVE | ROCm 10.2 YAML | Number of constant cache 4 dw read requests. (per-SQ) |
| `SQC_DCACHE_REQ_READ_8` | `309` | LIVE | ROCm 10.2 YAML | Number of constant cache 8 dw read requests. (per-SQ) |
| `SQC_ICACHE_BUSY_CYCLES` | `268` | LIVE | ROCm 10.2 YAML | Clock cycles while cache is reporting that it is busy. (No-Masking, nondeterministic, unwindowed) |
| `SQC_ICACHE_HITS` | `270` | LIVE | ROCm 10.2 YAML | Number of cache hits. (per-SQ, per-Bank, nondeterministic) |
| `SQC_ICACHE_INFLIGHT_LEVEL` | `275` | ZERO (unexcited) | ROCm 10.2 YAML | Level count total outstanding transactions in instruction cache (per-SQ, nondeterministic) |
| `SQC_ICACHE_INPUT_VALID_READYB` | `280` | LIVE | ROCm 10.2 YAML | Input stalled by SQC (per-SQ, nondeterministic, unwindowed) |
| `SQC_ICACHE_MISSES` | `271` | LIVE | ROCm 10.2 YAML | Number of cache misses, includes uncached requests. (per-SQ, per-Bank, nondeterministic) |
| `SQC_ICACHE_MISSES_DUPLICATE` | `272` | LIVE | ROCm 10.2 YAML | Number of misses that were duplicates (access to a non-resident, miss pending CL). (per-SQ, per-Bank, nondeterministic) |
| `SQC_ICACHE_REQ` | `269` | LIVE | ROCm 10.2 YAML | Number of requests. (per-SQ, per-Bank) |
| `SQC_LDS_BANK_CONFLICT` | `256` | LIVE | Calibrated on gfx1151 | LDS bank-conflict stall cycles (0.0% with +4B/+8B/+16B stride padding; 2.00B cycles in 95B LLM prefill). |
| `SQC_LDS_IDX_ACTIVE` | `261` | LIVE | ROCm 10.2 YAML | Number of cycles LDS is used for indexed (non-direct,non-interpolation) operations. {per-simd, emulated, C1} |
| `SQC_TC_DATA_READ_REQ` | `284` | LIVE | ROCm 10.2 YAML | Number of data read requests to the TC (No-Masking, nondeterministic) |
| `SQC_TC_INST_REQ` | `283` | LIVE | ROCm 10.2 YAML | Number of insruction requests to the TC (No-Masking, nondeterministic) |
| `SQC_TC_REQ` | `282` | LIVE | ROCm 10.2 YAML | Total number of TC requests that were issued by instruction and constant caches. (No-Masking, nondeterministic) |
| `SQC_TC_STALL` | `285` | ZERO (unexcited) | ROCm 10.2 YAML | Valid request stalled TC request interface (no-credits). (No-Masking, nondeterministic, unwindowed) |
| `SQ_ACCUM_PREV` | `1` | ZERO (unexcited) | ROCm 10.2 YAML | This is a hardware register that can be used for accumulating values for other counters. This is useful in expressions where you want to integrate over time. Only accumulates once every 4 cycles. This counter is primarily for use with derived counters supplied by rocprof. |
| `SQ_BUSY_CYCLES` | `3` | LIVE | ROCm 10.2 YAML | Number of clock cycles there are active waves in a shader engine (as reported by the distributed sequencer). This value does not denote the number of active waves, only the clock cycle in which any wave is present in a SE. This value is returned on a per-shader engine basis in clock cycles. |
| `SQ_CYCLES` | `2` | LIVE | ROCm 10.2 YAML | Clock cycles. Value is returned per-SIMD. |
| `SQ_EVENTS` | `12` | ZERO (unexcited) | ROCm 10.2 YAML | Number of events. (unwindowed, emulated, global) |
| `SQ_INSTS_ALL` | `48` | LIVE | ROCm 10.2 YAML | Number of all instructions issued. {emulated, C1} |
| `SQ_INSTS_BRANCH` | `49` | LIVE | ROCm 10.2 YAML | Total number of BRANCH instructions issued. This value is returned per-SE (aggregate of values in SIMDs in the SE). This value SHOULD NOT be used in combination with SQ_ACTIVE_INST_MISC to calculate latency. SQ_ACTIVE_INST_MISC includes both BRANCH and SENDMSG instructions while this is only BRANCH. |
| `SQ_INSTS_DUAL_VALU_WAVE32` | `178` | LIVE | Calibrated on gfx1151 | Dual-issue VOPD Wave32 VALU instructions (reaches 100.0% on dual FP32 FMA microkernel). |
| `SQ_INSTS_EXP` | `55` | ZERO (graphics/RT/GDS) | ROCm 10.2 YAML | Number of EXP instructions issued, excluding skipped export instructions. (per-simd, emulated) |
| `SQ_INSTS_EXP_GDS` | `53` | ZERO (graphics/RT/GDS) | ROCm 10.2 YAML | Total number of EXPORT or GDS (global wave state) instructions issued. When used in combination with SQ_ACTIVE_INST_EXP_GDS (cycle count for executing instructions) the average latency of EXPORT/GDS instruction execution can be calculated (SQ_ACTIVE_INST_EXP_GDS / SQ_INSTS_EXP_GDS). This value is returned per-SE (aggregate of values in SIMDs in the SE). |
| `SQ_INSTS_FLAT` | `56` | LIVE | ROCm 10.2 YAML | Total number of FLAT instructions issued. When used in combination with SQ_ACTIVE_INST_FLAT (cycle count for executing instructions) the average latency of FLAT instruction execution can be calculated (SQ_ACTIVE_INST_FLAT / SQ_INSTS). This value is returned per-SE (aggregate of values in SIMDs in the SE). |
| `SQ_INSTS_FLAT_LOAD` | `189` | LIVE | Inferred (AMD naming + live) | FLAT/GLOBAL load instructions issued by the sequencer. |
| `SQ_INSTS_FLAT_STORE` | `190` | LIVE | Inferred (AMD naming + live) | FLAT/GLOBAL store instructions issued by the sequencer. |
| `SQ_INSTS_GDS` | `54` | ZERO (graphics/RT/GDS) | ROCm 10.2 YAML | Total number of GDS (global data sync) instructions issued. This value is returned per-SE (aggregate of values in SIMDs in the SE). See AMD ISAs for more information on GDS (global data sync) instructions. |
| `SQ_INSTS_INTERNAL` | `69` | LIVE | Inferred (AMD naming + live) | Internal sequencer-generated instructions (non-ISA micro-ops). |
| `SQ_INSTS_LDS` | `57` | LIVE | ROCm 10.2 YAML | Total number of LDS instructions issued (including FLAT). This value is returned per-SE (aggregate of values in SIMDs in the SE). See AMD ISAs for more information on LDS instructions. |
| `SQ_INSTS_LDS_DIRECT_LOAD` | `171` | ZERO (unexcited) | Inferred (AMD naming) | Direct-to-LDS load instructions bypassing VGPRs (zero on standard compute kernels). |
| `SQ_INSTS_LDS_PARAM_LOAD` | `172` | ZERO (graphics/RT/GDS) | Inferred (AMD naming) | Graphics interpolation parameter loads into LDS (zero on compute workloads). |
| `SQ_INSTS_SALU` | `58` | LIVE | ROCm 10.2 YAML | Total Number of SALU (Scalar ALU) instructions issued. This value is returned per-SE (aggregate of values in SIMDs in the SE). See AMD ISAs for more information on SALU instructions. |
| `SQ_INSTS_SENDMSG` | `61` | LIVE | ROCm 10.2 YAML | Total number of Sendmsg (typically an interrupt to the CPU host) instructions issued. This value is returned per-SE (aggregate of values in SIMDs in the SE). See AMD ISAs for more information on Sendmsg instructions. |
| `SQ_INSTS_SMEM` | `59` | LIVE | ROCm 10.2 YAML | Total number of SMEM (Scalar Memory Read) instructions issued. This value is returned per-SE (aggregate of values in SIMDs in the SE). See AMD ISAs for more information on SMEM instructions. |
| `SQ_INSTS_SMEM_NORM` | `60` | LIVE | ROCm 10.2 YAML | Number of SMEM instructions issued normalized to match the level of memory accessed (i.e. scratch, global, etc). This normalized value is designed to give a hint of high cost memory actions being used. The formula used to calculate this value is the following (INST_COUNT *2 for load/store; INST_COUNT*2 atomic; INST_COUNT*2 memtime; INST_COUNT*4 wb/inv). This value is returned per-SE (aggregate of values in SIMDs in the SE). |
| `SQ_INSTS_TEX` | `65` | LIVE | Inferred (AMD naming + live) | Texture / VMEM image instructions issued by the sequencer. |
| `SQ_INSTS_TEX_LOAD` | `66` | ZERO (graphics/RT/GDS) | ROCm 10.2 YAML | The number of buffer load, image load, sample, or atomic (with return) texture instructions issued. The value is returned per-SE (aggregate of values in SIMDs in the SE). See AMD ISAs for more information on TEX_LOAD instructions. |
| `SQ_INSTS_TEX_STORE` | `67` | LIVE | ROCm 10.2 YAML | The number of buffer store, image store, or atomic (without return) texture instructions issued. The value is returned per-SE (aggregate of values in SIMDs in the SE). See AMD ISAs for more information on TEX_STORE instructions. |
| `SQ_INSTS_VALU` | `62` | LIVE | ROCm 10.2 YAML | The number of VALU (Vector ALU) instructions issued. The value is returned per-SE (aggregate of values in SIMDs in the SE). See AMD ISAs for more information on VALU instructions. |
| `SQ_INSTS_VALU_DP` | `182` | LIVE (targeted) | Calibrated on gfx1151 | Double-precision (FP64) VALU instructions issued (verified live: 135,168 on FP64 FMA excitation). |
| `SQ_INSTS_VALU_TRANS` | `170` | LIVE (targeted) | ROCm 10.2 YAML | Number transcendental VALU instructions issued {emulated} |
| `SQ_INSTS_WAVE32` | `70` | LIVE | ROCm 10.2 YAML | Number of wave32 instructions issued, for flat, lds, valu, tex. {emulated, C1} |
| `SQ_INSTS_WAVE32_LDS` | `72` | LIVE | ROCm 10.2 YAML | Number of wave32 LDS indexed instructions issued. Wave64 may count 1 or 2, depending on what gets issued. {emulated, C1} |
| `SQ_INSTS_WAVE32_LDS_PARAM_LOAD` | `173` | ZERO (graphics/RT/GDS) | Inferred (AMD naming) | Wave32 graphics interpolation parameter loads into LDS (zero on compute). |
| `SQ_INSTS_WAVE32_VALU` | `73` | LIVE | ROCm 10.2 YAML | Number of wave32 valu instructions issued. Wave64 may count 1 or 2, depending on what gets issued. {emulated, C1} |
| `SQ_INST_CYCLES_LDS` | `109` | LIVE | Inferred (AMD naming + live) | Active execution cycles for LDS instructions in the sequencer. |
| `SQ_INST_CYCLES_VALU` | `103` | LIVE | ROCm 10.2 YAML | Number of cycles needed to execute VALU operations (SIMD cycles), where there is overlapping V_OP32_1 and V_OP32_T instruction, count them separately. |
| `SQ_INST_LEVEL_LDS` | `88` | ZERO (unexcited) | ROCm 10.2 YAML | Number of in-flight LDS instructions. This value represents the number of instructions each wave spends executing instructions accessing the local data store (data shared between SIMDs on the same CU). Set next counter to ACCUM_PREV and divide by INSTS_LDS for average latency. Includes FLAT instructions. This value is returned on a per-SE (aggregate of values in SIMDs in the SE) basis. |
| `SQ_INST_LEVEL_SMEM` | `89` | ZERO (unexcited) | ROCm 10.2 YAML | Number of in-flight SMEM instructions (*2 load/store; *2 atomic; *2 memtime; *4 wb/inv). Set next counter to ACCUM_PREV and divide by INSTS_SMEM for average latency per smem request. Falls slightly short of total request latency because some fetches are divided into two requests that may finish at different times and this counter collects the average latency of the two. This value is returned on a per-SE (aggregate of values in SIMDs in the SE) basis. |
| `SQ_INST_LEVEL_TEX_LOAD` | `90` | ZERO (unexcited) | ROCm 10.2 YAML | Number of in-flight buffer load, image load, sample, or atomic (with return) instructions. Set next counter to ACCUM_PREV and divide by INST_TEX_LOAD for average latency. Includes FLAT instructions. {level, nondeterministic, C2} |
| `SQ_ITEMS` | `8` | LIVE | ROCm 10.2 YAML | Number of valid items per wave. This value is returned on a per-SE (aggregate of values in SIMDs in the SE) basis. |
| `SQ_LDS_ATOMIC_RETURN` | `260` | ZERO (unexcited) | ROCm 10.2 YAML | The number of atomic return cycles in LDS (local data store). This value is returned on a per-SE (aggregate of values in SIMDs in the SE) basis. |
| `SQ_LDS_MEM_VIOLATIONS` | `259` | ZERO (unexcited) | ROCm 10.2 YAML | Number of threads that have a memory violation in the LDS (local data store). This value is returned on a per-SE (aggregate of values in SIMDs in the SE) basis. |
| `SQ_LDS_UNALIGNED_STALL` | `258` | ZERO (unexcited) | ROCm 10.2 YAML | Number of cycles LDS (local data store) is stalled processing flat unaligned load/store ops. This value is returned on a per-SE (aggregate of values in SIMDs in the SE) basis. |
| `SQ_LEVEL_WAVES` | `7` | ZERO (unexcited) | ROCm 10.2 YAML | Track the number of waves. Set ACCUM_PREV for the next counter to use this. This value is returned on a per-SIMD basis. |
| `SQ_VALU_STARVE` | `115` | LIVE | ROCm 10.2 YAML | Number of cycles VALU is starved while waves are present (cycles in which no sq_sp_cmd credits are in use). {nondeterministic, C1} |
| `SQ_VMEM_BUS_ACTIVE` | `119` | LIVE | ROCm 10.2 YAML | Cycles sending address/data to LDS/TA, not windowed by perf_en |
| `SQ_VMEM_BUS_STALL` | `120` | LIVE | ROCm 10.2 YAML | Cycles stalled from sending address/data to LDS/TA |
| `SQ_WAIT_ANY` | `35` | LIVE | Unit corrected (gfx1151) | Wavefront stall cycles for any reason in 1-cycle units (99.7% of SQ_WAVE_CYCLES on DRAM stream). |
| `SQ_WAIT_BARRIER` | `42` | LIVE | Inferred (AMD naming + live) | Wavefront stall cycles waiting at s_barrier synchronization points (1-cycle units). |
| `SQ_WAIT_CNT_ANY` | `36` | LIVE | Inferred (AMD naming + live) | Wavefront stall cycles waiting on any s_waitcnt dependency (VMEM, LDS, or SMEM). |
| `SQ_WAIT_CNT_LGKM` | `38` | LIVE | ROCm 10.2 YAML | Number of clock cycles spent waiting for LGKM counter. In units of cycles. {nondeterministic, C1} |
| `SQ_WAIT_CNT_VMVS` | `37` | LIVE | ROCm 10.2 YAML | Number of clock cycles spent waiting for VM or VS counter. In units of cycles. {nondeterministic, C1} |
| `SQ_WAIT_DELAY_ALU` | `45` | LIVE | ROCm 10.2 YAML | Number of clock cycles spent waiting for s_delay_alu to finish. {nondeterministic, C1} |
| `SQ_WAIT_IFETCH` | `41` | LIVE | Inferred (AMD naming + live) | Wavefront stall cycles waiting on instruction cache fetch / decode. |
| `SQ_WAIT_INST_ANY` | `26` | LIVE | ROCm 10.2 YAML | Number of wave-cycles spent waiting for any instruction issue. Units in quad-cycles(4 cycles). |
| `SQ_WAIT_INST_LDS` | `29` | LIVE | Unit corrected (gfx1151) | Wavefront cycles waiting on LDS instructions in 1-cycle units (48.3% to 65.8% on pure LDS kernels; ALUStalledByLDS 400x factor is wrong). |
| `SQ_WAIT_INST_SCA` | `28` | LIVE | ROCm 10.2 YAML | Number of clock cycles spent waiting for SALU or SMEM instruction issue. In units of cycles. {nondeterministic, C1} |
| `SQ_WAIT_INST_VALU` | `27` | LIVE | ROCm 10.2 YAML | Number of clock cycles spent waiting for VALU instruction issue. In units of cycles. {nondeterministic, C1} |
| `SQ_WAIT_INST_VMEM` | `32` | LIVE | ROCm 10.2 YAML | Sum of wait_inst_tex + wait_inst_flat + wait_inst_lds {nondeterministic} |
| `SQ_WAVE32_INSTS` | `82` | LIVE | ROCm 10.2 YAML | Number of instructions issued by wave32 waves. Skipped instructions are not counted. {emulated} |
| `SQ_WAVE64_INSTS` | `83` | ZERO (Wave64/CWSR) | ROCm 10.2 YAML | Number of instructions issued by wave64 waves. Skipped instructions are not counted. {emulated} |
| `SQ_WAVES` | `4` | LIVE | ROCm 10.2 YAML | Count number of waves sent to distributed sequencers (SQs). This value represents the number of waves that are sent to each SQ. This only counts new waves sent since the start of collection (for dispatch profiling this is the timeframe of kernel execution, for agent profiling it is the timeframe between start_context and read counter data). A sum of all SQ_WAVES values will give the total number of waves started by the application during the collection timeframe. Returns one value per-SE (aggregates of SIMD values). |
| `SQ_WAVES_EQ_64` | `14` | ZERO (Wave64/CWSR) | ROCm 10.2 YAML | Count number of waves with exactly 64 active threads sent to SQs. This value represents the number of waves that an each individual SIMD has enqueued during the collection timeframe (for dispatch profiling this is the timeframe of kernel execution, for agent profiling it is the timeframe between start_context and read counter data) with exactly 64 threads. A sum of all SQ_WAVES_EQ_64 values will give the total number of waves with 64 threads enqueued during the collection timeframe by the application. Returns one value per-SE (aggregates of SIMD values). Useful for checking for wavefront occupancy. |
| `SQ_WAVES_LT_16` | `18` | ZERO (unexcited) | ROCm 10.2 YAML | Count number of waves sent <16 active threads sent to SQs. (per-simd, emulated, global). This value represents the number of waves that an each individual SIMD has enqueued during the collection timeframe (for dispatch profiling this is the timeframe of kernel execution, for agent profiling it is the timeframe between start_context and read counter data) with less than 16 threads. A sum of all SQ_WAVES_LT_16 values will give the total number of waves with 16 threads enqueued during the collection timeframe by the application. Returns one value per-SE (aggregates of SIMD values). Useful for checking for wavefront occupancy. |
| `SQ_WAVES_LT_32` | `17` | ZERO (unexcited) | ROCm 10.2 YAML | Count number of waves sent <32 active threads sent to SQs. This value represents the number of waves that an each individual SIMD has enqueued during the collection timeframe (for dispatch profiling this is the timeframe of kernel execution, for agent profiling it is the timeframe between start_context and read counter data) with less than 32 threads. A sum of all SQ_WAVES_LT_32 values will give the total number of waves with 32 threads enqueued during the collection timeframe by the application. Returns one value per-SE (aggregates of SIMD values). Useful for checking for wavefront occupancy. |
| `SQ_WAVES_LT_48` | `16` | LIVE | ROCm 10.2 YAML | Count number of waves with <48 active threads sent to SQs. This value represents the number of waves that an each individual SIMD has enqueued during the collection timeframe (for dispatch profiling this is the timeframe of kernel execution, for agent profiling it is the timeframe between start_context and read counter data) with less than 48 threads. A sum of all SQ_WAVES_LT_48 values will give the total number of waves with 48 threads enqueued during the collection timeframe by the application. Returns one value per-SE (aggregates of SIMD values). Useful for checking for wavefront occupancy. |
| `SQ_WAVES_LT_64` | `15` | LIVE | ROCm 10.2 YAML | Count number of waves with <64 active threads sent to SQs. This value represents the number of waves that an each individual SIMD has enqueued during the collection timeframe (for dispatch profiling this is the timeframe of kernel execution, for agent profiling it is the timeframe between start_context and read counter data) with less than 64 threads. A sum of all SQ_WAVES_LT_64 values will give the total number of waves with 64 threads enqueued during the collection timeframe by the application. Returns one value per-SE (aggregates of SIMD values). Useful for checking for wavefront occupancy. |
| `SQ_WAVES_RESTORED` | `19` | ZERO (Wave64/CWSR) | ROCm 10.2 YAML | Count number of context-restored waves sent to SQs. This value represents the number of waves whose current register state has been restored from a register bank during the collection timeframe (for dispatch profiling this is the timeframe of kernel execution, for agent profiling it is the timeframe between start_context and read counter data). Context saving/restoring is a slow operation and should be limited. High values can also indicate that stalling may be taking place (waiting for free register space). Returns one value per-SE (aggregates of SIMD values). |
| `SQ_WAVES_SAVED` | `20` | ZERO (Wave64/CWSR) | ROCm 10.2 YAML | Count number of context-saved waves sent to SQs. This value represents the number of waves whose current register state has been saved to a register bank during the collection timeframe (for dispatch profiling this is the timeframe of kernel execution, for agent profiling it is the timeframe between start_context and read counter data) . Context saving/restoring is a slow operation and should be limited. High values can also indicate that stalling may be taking place (waiting for free register space). Returns one value per-SE (aggregates of SIMD values). |
| `SQ_WAVE_CYCLES` | `24` | LIVE | Unit corrected (gfx1151) | Active wave cycles in 1-cycle units (not legacy gfx9 quad-cycles). Used by MeanOccupancyPerCU. |

## SQG

Stage: **Workgroup Processor (20 WGP)** | Hardware slots per pass: **`8`** | Verified live: **`6 / 9`**.

| Counter | HW Event | Status | Provenance | Description / Calibrated Meaning |
|---|---:|---|---|---|
| `SQG_BUSY_CYCLES` | `16` | LIVE | ROCm 10.2 YAML | Number of clock cycles SQG is reporting that it is busy (per shader engine). SQG_PERF_SEL_BUSY_CYCLES. |
| `SQG_CYCLES` | `15` | LIVE | ROCm 10.2 YAML | Number of SQG clock cycles (per shader engine). SQG_PERF_SEL_CYCLES. |
| `SQG_ITEMS` | `24` | LIVE | ROCm 10.2 YAML | Sum of work items processed by SQG-tracked waves. Useful for computing average wave occupancy across pipeline stages (per shader engine). SQG_PERF_SEL_ITEMS. |
| `SQG_MSG` | `18` | LIVE | ROCm 10.2 YAML | Number of S_SENDMSG instructions issued by waves observed by SQG (per shader engine). SQG_PERF_SEL_MSG. |
| `SQG_REFCLKS` | `33` | ZERO (unexcited) | ROCm 10.2 YAML | Number of SQG reference clock cycles (per shader engine). SQG_PERF_SEL_REFCLKS. |
| `SQG_WAVES` | `20` | LIVE | ROCm 10.2 YAML | Number of waves dispatched and observed by SQG, summed across all graphics and compute pipeline stages (per shader engine). SQG_PERF_SEL_WAVES. |
| `SQG_WAVES_INITIAL_PREFETCH` | `10` | LIVE | ROCm 10.2 YAML | Number of waves that issued an initial instruction prefetch (per shader engine). SQG_PERF_SEL_WAVES_INITIAL_PREFETCH. |
| `SQG_WAVES_RESTORED` | `12` | ZERO (Wave64/CWSR) | ROCm 10.2 YAML | Number of waves restored by context-switch (per shader engine). SQG_PERF_SEL_WAVES_RESTORED. |
| `SQG_WAVES_SAVED` | `13` | ZERO (Wave64/CWSR) | ROCm 10.2 YAML | Number of waves saved by context-switch (per shader engine). SQG_PERF_SEL_WAVES_SAVED. |

## SPI

Stage: **Shader Processor Input** | Hardware slots per pass: **`6`** | Verified live: **`1 / 16`**.

| Counter | HW Event | Status | Provenance | Description / Calibrated Meaning |
|---|---:|---|---|---|
| `SPI_BUSY` | `283` | LIVE | Calibrated on gfx1151 | Shader Processor Input active cycles (only live SPI counter on ROCm 10.2 gfx1151). |
| `SPI_CSN_BUSY` | `46` | ZERO (SPI_CSN aqlprofile) | Root-caused on gfx1151 | Reads 0 on ROCm 10.2 because aqlprofile does not program SPI_DEBUG_CNTL.DEBUG_PIPE_SEL. |
| `SPI_CSN_NUM_THREADGROUPS` | `47` | ZERO (SPI_CSN aqlprofile) | Root-caused on gfx1151 | Reads 0 on ROCm 10.2 because aqlprofile does not program SPI_DEBUG_CNTL.DEBUG_PIPE_SEL. |
| `SPI_CSN_WAVE` | `50` | ZERO (SPI_CSN aqlprofile) | Root-caused on gfx1151 | Reads 0 on ROCm 10.2 because aqlprofile does not program SPI_DEBUG_CNTL.DEBUG_PIPE_SEL. |
| `SPI_CSN_WINDOW_VALID` | `45` | ZERO (SPI_CSN aqlprofile) | Root-caused on gfx1151 | Reads 0 on ROCm 10.2 because aqlprofile does not program SPI_DEBUG_CNTL.DEBUG_PIPE_SEL. |
| `SPI_RA_BAR_CU_FULL_CSN` | `179` | ZERO (SPI_CSN aqlprofile) | Root-caused on gfx1151 | Reads 0 on ROCm 10.2 because aqlprofile does not program SPI_DEBUG_CNTL.DEBUG_PIPE_SEL. |
| `SPI_RA_BULKY_CU_FULL_CSN` | `181` | ZERO (SPI_CSN aqlprofile) | Root-caused on gfx1151 | Reads 0 on ROCm 10.2 because aqlprofile does not program SPI_DEBUG_CNTL.DEBUG_PIPE_SEL. |
| `SPI_RA_LDS_CU_FULL_CSN` | `174` | ZERO (SPI_CSN aqlprofile) | Root-caused on gfx1151 | Reads 0 on ROCm 10.2 because aqlprofile does not program SPI_DEBUG_CNTL.DEBUG_PIPE_SEL. |
| `SPI_RA_REQ_NO_ALLOC` | `144` | ZERO (unexcited) | ROCm 10.2 YAML | Arb cycles with requests but no allocation. Source is RA0 |
| `SPI_RA_REQ_NO_ALLOC_CSN` | `149` | ZERO (SPI_CSN aqlprofile) | Root-caused on gfx1151 | Reads 0 on ROCm 10.2 because aqlprofile does not program SPI_DEBUG_CNTL.DEBUG_PIPE_SEL. |
| `SPI_RA_RES_STALL_CSN` | `154` | ZERO (SPI_CSN aqlprofile) | Root-caused on gfx1151 | Reads 0 on ROCm 10.2 because aqlprofile does not program SPI_DEBUG_CNTL.DEBUG_PIPE_SEL. |
| `SPI_RA_TGLIM_CU_FULL_CSN` | `183` | ZERO (SPI_CSN aqlprofile) | Root-caused on gfx1151 | Reads 0 on ROCm 10.2 because aqlprofile does not program SPI_DEBUG_CNTL.DEBUG_PIPE_SEL. |
| `SPI_RA_TMP_STALL_CSN` | `159` | ZERO (SPI_CSN aqlprofile) | Root-caused on gfx1151 | Reads 0 on ROCm 10.2 because aqlprofile does not program SPI_DEBUG_CNTL.DEBUG_PIPE_SEL. |
| `SPI_RA_VGPR_SIMD_FULL_CSN` | `169` | ZERO (SPI_CSN aqlprofile) | Root-caused on gfx1151 | Reads 0 on ROCm 10.2 because aqlprofile does not program SPI_DEBUG_CNTL.DEBUG_PIPE_SEL. |
| `SPI_RA_WAVE_SIMD_FULL_CSN` | `164` | ZERO (SPI_CSN aqlprofile) | Root-caused on gfx1151 | Reads 0 on ROCm 10.2 because aqlprofile does not program SPI_DEBUG_CNTL.DEBUG_PIPE_SEL. |
| `SPI_RA_WVLIM_STALL_CSN` | `188` | ZERO (SPI_CSN aqlprofile) | Root-caused on gfx1151 | Reads 0 on ROCm 10.2 because aqlprofile does not program SPI_DEBUG_CNTL.DEBUG_PIPE_SEL. |

## TCP

Stage: **Per-CU L0 Vector Cache (32 KiB x 40)** | Hardware slots per pass: **`4`** | Verified live: **`15 / 15`**.

| Counter | HW Event | Status | Provenance | Description / Calibrated Meaning |
|---|---:|---|---|---|
| `TCP_DATA_FIFO_STALL` | `41` | LIVE | Inferred (AMD naming + live) | Per-CU L0 vector cache (TCP) stall cycles due to full data FIFO. |
| `TCP_GATE_EN1` | `0` | LIVE | ROCm 10.2 YAML | TCP interface clocks are turned on. Not Windowed. |
| `TCP_GATE_EN2` | `1` | LIVE | ROCm 10.2 YAML | TCP core clocks are turned on. Not Windowed. |
| `TCP_GL1_REQ_READ` | `30` | LIVE | Inferred (AMD naming + live) | Read requests forwarded from per-CU L0 (TCP) to per-SA L1 (GL1C). |
| `TCP_GL1_REQ_READ_128B` | `31` | LIVE | Inferred (AMD naming + live) | 128-byte read requests forwarded from TCP to GL1C. |
| `TCP_GL1_REQ_WRITE` | `33` | LIVE | Inferred (AMD naming + live) | Write requests forwarded from per-CU L0 (TCP) to per-SA L1 (GL1C). |
| `TCP_GL1_TCP_BACK_PRESSURE` | `51` | LIVE | Inferred (AMD naming + live) | Backpressure stall cycles from GL1C pushing back on TCP. |
| `TCP_PENDING_STALL_CYCLES` | `54` | LIVE | ROCm 10.2 YAML | Stall due to data pending from L2 |
| `TCP_REQ` | `9` | LIVE | ROCm 10.2 YAML | Total cache line accesses |
| `TCP_REQ_MISS` | `17` | LIVE | ROCm 10.2 YAML | Total cache requests that missed |
| `TCP_REQ_READ` | `10` | LIVE | Inferred (AMD naming + live) | Total read requests arriving at per-CU L0 vector cache (TCP). |
| `TCP_REQ_WRITE` | `14` | LIVE | Inferred (AMD naming + live) | Total write requests arriving at per-CU L0 vector cache (TCP). |
| `TCP_TA_REQ` | `2` | LIVE | ROCm 10.2 YAML | Total requests from TA into TCP (L0). Tracks TA aligner throughput. |
| `TCP_TCP_LATENCY` | `38` | LIVE | ROCm 10.2 YAML | Total TCP wave latency (from first clock of wave entering to first clock of wave leaving), divide by TA_TCP_STATE_READ to avg wave latency |
| `TCP_TCP_TA_REQ_STALL` | `39` | LIVE | Inferred (AMD naming + live) | TCP request stall cycles pushing back on Texture Addressing (TA). |

## GL1C

Stage: **Per-SA L1 Cache (256 KiB x 4)** | Hardware slots per pass: **`4`** | Verified live: **`17 / 22`**.

| Counter | HW Event | Status | Provenance | Description / Calibrated Meaning |
|---|---:|---|---|---|
| `GL1C_ARB_RET_LEVEL` | `3` | LIVE | Calibrated on gfx1151 | GL1C return-arbiter occupancy accumulator. |
| `GL1C_BUSY` | `1` | LIVE | Inferred (AMD naming + live) | Active clock cycles in per-SA L1 cache (GL1C). |
| `GL1C_CYCLE` | `0` | LIVE | Inferred (AMD naming + live) | Total clock cycles elapsed in GL1C (denominator for GL1C_BUSY). |
| `GL1C_GL2_REQ_READ` | `4` | LIVE | Inferred (AMD naming + live) | Read requests forwarded from GL1C to global L2 (GL2C). |
| `GL1C_GL2_REQ_READ_128B` | `5` | LIVE | Inferred (AMD naming + live) | 128-byte read requests from GL1C to GL2C. |
| `GL1C_GL2_REQ_READ_32B` | `6` | ZERO (unexcited) | Inferred (AMD naming) | 32-byte read requests from GL1C to GL2C (zero on aligned 128B streaming). |
| `GL1C_GL2_REQ_READ_64B` | `7` | ZERO (unexcited) | Inferred (AMD naming) | 64-byte read requests from GL1C to GL2C (zero on aligned 128B streaming). |
| `GL1C_GL2_REQ_READ_LATENCY` | `8` | LIVE | Calibrated on gfx1151 | Cumulative read latency cycles from GL1C to GL2C; divide by GL1C_REQ_MISS and eff_SCLK for ns latency. |
| `GL1C_GL2_REQ_WRITE` | `9` | LIVE | Inferred (AMD naming + live) | Write requests forwarded from GL1C to GL2C. |
| `GL1C_GL2_REQ_WRITE_32B` | `10` | ZERO (unexcited) | Inferred (AMD naming) | 32-byte write requests from GL1C to GL2C (zero on aligned 64B/128B stores). |
| `GL1C_GL2_REQ_WRITE_64B` | `11` | LIVE | Inferred (AMD naming + live) | 64-byte write requests from GL1C to GL2C. |
| `GL1C_GL2_REQ_WRITE_LATENCY` | `12` | LIVE | Calibrated on gfx1151 | Cumulative write latency cycles from GL1C to GL2C. |
| `GL1C_REQ` | `14` | LIVE | Inferred (AMD naming + live) | Total lookup requests arriving at per-SA L1 cache (GL1C). |
| `GL1C_REQ_MISS` | `18` | LIVE | Inferred (AMD naming + live) | Cache misses in per-SA L1 cache (GL1C); denominator for GL1C_GL2_REQ_READ_LATENCY. |
| `GL1C_REQ_READ` | `21` | LIVE | Inferred (AMD naming + live) | Read lookup requests arriving at GL1C. |
| `GL1C_REQ_READ_128B` | `22` | LIVE | ROCm 10.2 YAML | Count of read requests for 128B of data |
| `GL1C_REQ_READ_32B` | `23` | ZERO (unexcited) | ROCm 10.2 YAML | Count of read requests for 32B of data |
| `GL1C_REQ_READ_64B` | `24` | LIVE | ROCm 10.2 YAML | Count of read requests for 64B of data |
| `GL1C_REQ_WRITE` | `28` | LIVE | Inferred (AMD naming + live) | Write lookup requests arriving at GL1C. |
| `GL1C_STALL_GL2_GL1` | `31` | LIVE | Calibrated on gfx1151 | Backpressure stall cycles from GL2C into GL1C. |
| `GL1C_STALL_LFIFO_FULL` | `32` | ZERO (unexcited) | Inferred (AMD naming) | GL1C stall cycles due to full latency FIFO (zero on tested workloads). |
| `GL1C_STARVE` | `2` | LIVE | Inferred (AMD naming + live) | GL1C cycles starved waiting for incoming requests from TCP. |

## GL1A

Stage: **GL1 Return Arbiter** | Hardware slots per pass: **`2`** | Verified live: **`2 / 2`**.

| Counter | HW Event | Status | Provenance | Description / Calibrated Meaning |
|---|---:|---|---|---|
| `GL1A_BUSY` | `0` | LIVE | ROCm 10.2 YAML | Number of cycles. Not windowable. |
| `GL1A_CYCLE` | `23` | LIVE | ROCm 10.2 YAML | Number of cycles. Not windowable. |

## GL2C

Stage: **Global L2 Cache (2 MiB)** | Hardware slots per pass: **`4`** | Verified live: **`18 / 22`**.

| Counter | HW Event | Status | Provenance | Description / Calibrated Meaning |
|---|---:|---|---|---|
| `GL2C_ATOMIC` | `8` | LIVE (targeted) | Calibrated on gfx1151 | Global atomic operations handled by GL2C (verified live: 4,096 on atomicAdd excitation). |
| `GL2C_BUSY` | `2` | LIVE | ROCm 10.2 YAML | Number of cycles we have a request pending. Not windowable. |
| `GL2C_COMPRESSED_READ_96_REQ` | `81` | ZERO (graphics/RT/GDS) | Inferred (AMD naming) | 96-byte compressed graphics read requests in GL2C (zero on compute). |
| `GL2C_CYCLE` | `1` | LIVE | ROCm 10.2 YAML | Number of cycles. Not windowable. |
| `GL2C_EA_RDREQ_128B` | `102` | LIVE | Calibrated on gfx1151 | Exact 128-byte GL2->EA read requests (ROCm #2352 fixed: 100.00% exact on 64/128/256 MiB). |
| `GL2C_EA_RDREQ_32B` | `99` | ZERO (unexcited) | ROCm 10.2 YAML | Number of 32-byte GL2C/EA read requests |
| `GL2C_EA_RDREQ_64B` | `100` | LIVE | ROCm 10.2 YAML | Number of 64-byte GL2C/EA read requests |
| `GL2C_EA_RDREQ_96B` | `101` | ZERO (unexcited) | ROCm 10.2 YAML | Number of 96-byte GL2C/EA read requests |
| `GL2C_EA_RDREQ_DRAM` | `110` | LIVE | Calibrated on gfx1151 | GL2->EA reads to DRAM address space (upstream of 32 MiB MALL; equals GL2C_MC_RDREQ on UMA). |
| `GL2C_EA_WRREQ_64B` | `85` | LIVE | Calibrated on gfx1151 | 64-byte GL2->EA write requests (1,024,000 exact on 64 MiB store). |
| `GL2C_EA_WRREQ_DRAM` | `111` | LIVE | Calibrated on gfx1151 | GL2->EA writes to DRAM address space (verified live on 64 MiB store microkernel). |
| `GL2C_HIT` | `42` | LIVE | ROCm 10.2 YAML | Number of cache hits |
| `GL2C_MC_RDREQ` | `96` | LIVE | ROCm 10.2 YAML | Number of GL2C/EA read requests (either 32-byte or 64-byte or 128-byte). |
| `GL2C_MC_WRREQ` | `83` | LIVE | ROCm 10.2 YAML | Number of transactions (either 32-byte or 64-byte) going over the GL2C_EA_wrreq interface. Atomics may travel over the same interface and are generally classified as write requests. This does not include probe commands |
| `GL2C_MC_WRREQ_STALL` | `88` | LIVE | ROCm 10.2 YAML | Number of cycles a write request was stalled. |
| `GL2C_MISS` | `43` | LIVE | ROCm 10.2 YAML | Number of cache misses. UC reads count as misses. |
| `GL2C_READ` | `6` | LIVE | Inferred (AMD naming + live) | Total read requests handled by global L2 cache (GL2C). |
| `GL2C_READ_128_REQ` | `75` | LIVE | Inferred (AMD naming + live) | 128-byte read requests handled by GL2C. |
| `GL2C_READ_32_REQ` | `73` | ZERO (unexcited) | Inferred (AMD naming) | 32-byte read requests handled by GL2C (zero on aligned 128B streaming). |
| `GL2C_READ_64_REQ` | `74` | LIVE | Inferred (AMD naming + live) | 64-byte read requests handled by GL2C. |
| `GL2C_REQ` | `3` | LIVE | Inferred (AMD naming + live) | Total lookup requests (read + write + atomic) arriving at GL2C. |
| `GL2C_WRITE` | `7` | LIVE | Inferred (AMD naming + live) | Total write requests handled by GL2C. |

## GCEA

Stage: **External Agent / System Arbiter** | Hardware slots per pass: **`2`** | Verified live: **`16 / 17`**.

| Counter | HW Event | Status | Provenance | Description / Calibrated Meaning |
|---|---:|---|---|---|
| `GCEA_ALWAYS_COUNT` | `0` | LIVE | Calibrated on gfx1151 | Free-running GCEA clock tick counter. |
| `GCEA_PRB_REQ` | `68` | ZERO (unexcited) | Calibrated on gfx1151 | Coherency probe requests; reads 0 on gfx1151 even during coherent CPU-GPU atomic ping-pong. |
| `GCEA_RDRAM_CHAINED_REQ_PER_CLIGRP` | `3` | LIVE | Inferred (AMD naming + live) | Chained DRAM read requests per GCEA client group. |
| `GCEA_RDRAM_NUM_BANKS_VLD` | `1` | LIVE | Inferred (AMD naming + live) | Valid DRAM read bank/channel slots per cycle in GCEA. |
| `GCEA_RDRAM_REQ_PER_CLIGRP` | `2` | LIVE | Inferred (AMD naming + live) | DRAM read requests issued per GCEA client group. |
| `GCEA_RDRAM_SIZE_REQ` | `77` | LIVE | Calibrated on gfx1151 | 32-byte read data beats from GCEA to Data Fabric (4.003x GL2C_EA_RDREQ_128B). |
| `GCEA_RRET_VLD` | `66` | LIVE | Calibrated on gfx1151 | 64-byte valid read-return beats from Data Fabric (2.0004x GL2C_EA_RDREQ_128B). |
| `GCEA_SARB_BUSY` | `62` | LIVE | Calibrated on gfx1151 | System Arbiter active cycles handling GL2->DF requests. |
| `GCEA_SARB_DRAM_REQ_PER_VC` | `51` | LIVE | Inferred (AMD naming + live) | System Arbiter DRAM requests per virtual channel. |
| `GCEA_SARB_REQ_PER_VC` | `50` | LIVE | Inferred (AMD naming + live) | Total System Arbiter requests per virtual channel. |
| `GCEA_SARB_STALLED` | `63` | LIVE | Calibrated on gfx1151 | System Arbiter backpressure cycles from DF/MALL/UMC (SARB_STALLED/BUSY = 4.6x MALL, 10.3x DRAM, 26.8x dirty writeback). |
| `GCEA_SARB_STARVING` | `64` | LIVE | Calibrated on gfx1151 | System Arbiter cycles waiting for incoming GL2 requests. |
| `GCEA_WDRAM_CHAINED_REQ_PER_CLIGRP` | `10` | LIVE | Inferred (AMD naming + live) | Chained DRAM write requests per GCEA client group (live on 64 MiB store). |
| `GCEA_WDRAM_NUM_BANKS_VLD` | `8` | LIVE | Inferred (AMD naming + live) | Valid DRAM write bank/channel slots per cycle in GCEA (live on 64 MiB store). |
| `GCEA_WDRAM_REQ_PER_CLIGRP` | `9` | LIVE | Inferred (AMD naming + live) | DRAM write requests issued per GCEA client group (live on 64 MiB store). |
| `GCEA_WDRAM_SIZE_REQ` | `78` | LIVE | Calibrated on gfx1151 | 32-byte write data beats from GCEA to Data Fabric (2.0006x GL2C_EA_WRREQ_64B). |
| `GCEA_WRET_VLD` | `67` | LIVE | Calibrated on gfx1151 | 64-byte valid write-return beats from Data Fabric (1.0005x GL2C_EA_WRREQ_64B). |

## CPC

Stage: **Compute Command Processor** | Hardware slots per pass: **`2`** | Verified live: **`15 / 23`**.

| Counter | HW Event | Status | Provenance | Description / Calibrated Meaning |
|---|---:|---|---|---|
| `CPC_ALWAYS_COUNT` | `0` | LIVE | ROCm 10.2 YAML | Always Count. |
| `CPC_CPC_STAT_BUSY` | `25` | LIVE | ROCm 10.2 YAML | CPC Busy. |
| `CPC_CPC_STAT_IDLE` | `26` | ZERO (unexcited) | ROCm 10.2 YAML | CPC Idle. |
| `CPC_CPC_STAT_STALL` | `27` | LIVE | ROCm 10.2 YAML | CPC Stalled. |
| `CPC_CPC_TCIU_BUSY` | `28` | LIVE | ROCm 10.2 YAML | CPC TCIU interface Busy. |
| `CPC_CPC_TCIU_IDLE` | `29` | LIVE | ROCm 10.2 YAML | CPC TCIU interface Idle. |
| `CPC_CPC_UTCL2IU_BUSY` | `30` | LIVE | ROCm 10.2 YAML | CPC UTCL2 interface Busy. |
| `CPC_CPC_UTCL2IU_IDLE` | `31` | LIVE | ROCm 10.2 YAML | CPC UTCL2 interface Idle. |
| `CPC_CPC_UTCL2IU_STALL` | `32` | ZERO (unexcited) | ROCm 10.2 YAML | CPC UTCL2 interface Stalled waiting on Free, Tags or Translation. |
| `CPC_GCRIU_BUSY` | `35` | LIVE | Inferred (AMD naming + live) | Compute Command Processor Graphics Cache Rinse Interface Unit busy cycles. |
| `CPC_GUS_READ_REQUEST_SENT` | `51` | ZERO (unexcited) | Inferred (AMD naming) | CPC GUS read requests sent (zero on tested compute workloads). |
| `CPC_GUS_WRITE_REQUEST_SENT` | `50` | ZERO (unexcited) | Inferred (AMD naming) | CPC GUS write requests sent (zero on tested compute workloads). |
| `CPC_ME1_BUSY_FOR_PACKET_DECODE` | `13` | LIVE | ROCm 10.2 YAML | Me1 busy for packet decode. |
| `CPC_ME1_DC0_SPI_BUSY` | `33` | LIVE | ROCm 10.2 YAML | CPC Me1 Processor Busy. |
| `CPC_ME1_STALL_ON_DATA_FROM_ROQ` | `11` | LIVE | Inferred (AMD naming + live) | CPC Micro-Engine 1 stall cycles waiting on Read-Order Queue data. |
| `CPC_ME1_STALL_WAIT_ON_MEM_READ` | `9` | ZERO (unexcited) | Inferred (AMD naming) | CPC ME1 stall cycles waiting on memory read completion. |
| `CPC_ME1_STALL_WAIT_ON_MEM_WRITE` | `10` | ZERO (unexcited) | Inferred (AMD naming) | CPC ME1 stall cycles waiting on memory write completion. |
| `CPC_ME1_STALL_WAIT_ON_RCIU_READY` | `6` | ZERO (unexcited) | Inferred (AMD naming) | CPC ME1 stall cycles waiting on Register Command Interface Unit ready. |
| `CPC_MEC_INSTR_CACHE_HIT` | `43` | LIVE | Inferred (AMD naming + live) | CPC Micro-Engine Compute firmware instruction cache hits. |
| `CPC_MEC_INSTR_CACHE_MISS` | `44` | ZERO (unexcited) | Inferred (AMD naming) | CPC Micro-Engine Compute firmware instruction cache misses. |
| `CPC_TCIU_READ_REQUEST_SENT` | `49` | LIVE | Inferred (AMD naming + live) | CPC Texture Cache Interface Unit read requests sent. |
| `CPC_TCIU_WRITE_REQUEST_SENT` | `48` | LIVE | Inferred (AMD naming + live) | CPC Texture Cache Interface Unit write requests sent. |
| `CPC_UTCL1_STALL_ON_TRANSLATION` | `24` | LIVE | ROCm 10.2 YAML | One of the UTCL1s is stalled waiting on translation, XNACK or PENDING response. |

## CPF

Stage: **Command Processor Fetcher** | Hardware slots per pass: **`1`** | Verified live: **`1 / 1`**.

| Counter | HW Event | Status | Provenance | Description / Calibrated Meaning |
|---|---:|---|---|---|
| `CPF_CPF_STAT_BUSY` | `24` | LIVE | ROCm 10.2 YAML | CPF Busy. |

## GRBM

Stage: **Graphics Register Bus Manager** | Hardware slots per pass: **`2`** | Verified live: **`10 / 11`**.

| Counter | HW Event | Status | Provenance | Description / Calibrated Meaning |
|---|---:|---|---|---|
| `GRBM_COUNT` | `0` | LIVE | ROCm 10.2 YAML | Tie High - Count Number of Clocks |
| `GRBM_CPC_BUSY` | `30` | LIVE | ROCm 10.2 YAML | The Command Processor Compute (CPC) is busy. |
| `GRBM_CPF_BUSY` | `31` | LIVE | ROCm 10.2 YAML | The Command Processor Fetchers (CPF) is busy. |
| `GRBM_CP_BUSY` | `3` | LIVE | ROCm 10.2 YAML | Any of the Command Processor (CPG/CPC/CPF) blocks are busy. |
| `GRBM_EA_BUSY` | `35` | LIVE | ROCm 10.2 YAML | The Efficiency Arbiter (EA) block is busy. |
| `GRBM_GDS_BUSY` | `25` | ZERO (graphics/RT/GDS) | ROCm 10.2 YAML | The Global Data Share (GDS) is busy. |
| `GRBM_GL2C_BUSY` | `40` | LIVE | ROCm 10.2 YAML | The GL2C block is busy. |
| `GRBM_GUI_ACTIVE` | `2` | LIVE | ROCm 10.2 YAML | The GUI is Active |
| `GRBM_SPI_BUSY` | `11` | LIVE | ROCm 10.2 YAML | Any of the Shader Pipe Interpolators (SPI) are busy in the shader engine(s). |
| `GRBM_TA_BUSY` | `13` | LIVE | ROCm 10.2 YAML | Any of the Texture Pipes (TA) are busy in the shader engine(s). |
| `GRBM_UTCL2_BUSY` | `34` | LIVE | ROCm 10.2 YAML | The Unified Translation Cache Level-2 (UTCL2) block is busy. |

## TA

Stage: **Texture Addressing** | Hardware slots per pass: **`2`** | Verified live: **`12 / 15`**.

| Counter | HW Event | Status | Provenance | Description / Calibrated Meaning |
|---|---:|---|---|---|
| `TA_ADDRESSER_BUSY` | `11` | ZERO (unexcited) | ROCm 10.2 YAML | Cycles addresser subblock is busy. Perf_Windowing not supported for this counter. |
| `TA_ADDRESSER_FIFO_BUSY` | `12` | LIVE | ROCm 10.2 YAML | Cycles sampler addresser ping-ping buffer, non-sampler balancing RAM, or aligner state machine are busy. Perf_Windowing not supported for this counter. |
| `TA_ADDRESSER_STALLED_CYCLES` | `58` | ZERO (unexcited) | ROCm 10.2 YAML | Cycles Addresser stalled. Perf_Windowing not supported for this counter. |
| `TA_ADDR_STALLED_BY_TC_CYCLES` | `54` | LIVE | ROCm 10.2 YAML | Number of cycles addr path stalled by TC. Perf_Windowing not supported for this counter. |
| `TA_ADDR_STALLED_BY_TD_CYCLES` | `55` | ZERO (unexcited) | ROCm 10.2 YAML | Number of cycles addr path stalled by TD. Perf_Windowing not supported for this counter. |
| `TA_ALIGNER_BUSY` | `13` | LIVE | ROCm 10.2 YAML | Cycles aligner subblock is busy. Perf_Windowing not supported for this counter. |
| `TA_ALIGNER_CYCLES` | `35` | LIVE | ROCm 10.2 YAML | Cycles issued by the aligner state machine. |
| `TA_BUFFER_TOTAL_CYCLES` | `49` | LIVE | ROCm 10.2 YAML | Number of buffer cycles issued to TC. |
| `TA_FLAT_TOTAL_CYCLES` | `42` | LIVE | ROCm 10.2 YAML | Flat cycles issued to TC. |
| `TA_STORE_WRITE_DATA_INPUT_CYCLES` | `98` | LIVE | ROCm 10.2 YAML | Cycles received by write datapath from ta_input for store ops. |
| `TA_STORE_WRITE_DATA_OUTPUT_CYCLES` | `99` | LIVE | ROCm 10.2 YAML | Cycles sent from write datapath to TC for store ops. |
| `TA_TA_BUSY` | `15` | LIVE | ROCm 10.2 YAML | TA block is busy. Perf_Windowing not supported for this counter. |
| `TA_VMEMCMD_CYCLES` | `144` | LIVE | ROCm 10.2 YAML | Vmemcmd cycles destined for TA. Perf_Windowing not supported for this counter. |
| `TA_VMEMREQ_CYCLES` | `145` | LIVE | ROCm 10.2 YAML | Vmemreq cycles destined for TA. Perf_Windowing not supported for this counter. |
| `TA_WRITE_PATH_BUSY` | `14` | LIVE | ROCm 10.2 YAML | Cycles write datapath subblock is busy. Perf_Windowing not supported for this counter. |

## TD

Stage: **Texture Data Return** | Hardware slots per pass: **`2`** | Verified live: **`6 / 10`**.

| Counter | HW Event | Status | Provenance | Description / Calibrated Meaning |
|---|---:|---|---|---|
| `TD_INPUT_BUSY` | `2` | LIVE | ROCm 10.2 YAML | TD input subblock is busy or waiting for data. This means the instruction, state or TC data fifos may not be empty or the TD is processing a wave. Perf_Windowing not supported for this counter. |
| `TD_LDS_STALL` | `43` | LIVE | ROCm 10.2 YAML | TD is stalled because it has run out of credits and it has data waiting to be sent out to the LDS. Perf_Windowing not supported for this counter. |
| `TD_NOFILTER_BUSY` | `5` | LIVE | ROCm 10.2 YAML | TD no_filter subblock is busy. This means the TD's no_filter pipeline (decode, format, data swizzle, data packing) could be processing non-sampler data. Perf_Windowing not supported for this counter. |
| `TD_RAY_TRACING_BVH4_BUSY` | `6` | ZERO (graphics/RT/GDS) | ROCm 10.2 YAML | TD ray tracing subblock is busy. This means the TD's raytracing pipeline (box and triangle test pipeline) could be processing a thread. Perf_Windowing not supported for this counter. |
| `TD_SAMPLER_LERP_BUSY` | `3` | ZERO (graphics/RT/GDS) | ROCm 10.2 YAML | TD filter subblock is busy, which means any of the four lerps has pixel data flowing down its pipeline (blend, accumulation, format). Perf_Windowing not supported for this counter. |
| `TD_SAMPLER_OUT_BUSY` | `4` | ZERO (graphics/RT/GDS) | ROCm 10.2 YAML | TD sampler output subblock is busy. This means the TD's sampler output pipeline (accumulation, data swizzle, data packing) could be processing pixel data. Perf_Windowing not supported for this counter. |
| `TD_TA_DATA_STALL` | `40` | ZERO (unexcited) | ROCm 10.2 YAML | TD is stalled waiting for TA data. Perf_Windowing not supported for this counter. |
| `TD_TC_RAM_STALL` | `42` | LIVE | ROCm 10.2 YAML | TD is stalled waiting for a TC ram request. Perf_Windowing not supported for this counter. |
| `TD_TC_STALL` | `41` | LIVE | ROCm 10.2 YAML | TD is stalled waiting for TC data. |
| `TD_TD_BUSY` | `1` | LIVE | ROCm 10.2 YAML | TD is processing or waiting for data. Perf_Windowing not supported for this counter. |

*Generated deterministically by `scripts/generate_counter_catalog.py` from `results/pmu_rocm102_audit.json` and ROCm `10.2` `config.yaml`.*
