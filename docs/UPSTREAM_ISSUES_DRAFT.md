# Upstream Issue and PR Drafts (`ROCm/rocm-systems` & Strix Halo Community Docs)

This file packages concise, evidence-backed upstream contributions derived from the measurements in `results/`.

---

## 1. PR Draft for `ROCm/rocm-systems` (`counter_defs.yaml` `gfx1151` Documentation & Units)

- **Target file:** `projects/rocprofiler-sdk/source/share/rocprofiler-sdk/counter_defs.yaml`
- **Summary of verified findings on `gfx1151` (`ROCm 10.2`):**
  1. **Populate empty descriptions for calibrated `gfx1151` counters (77 raw counters currently carry `description: ''`):**
     - `GL2C_EA_RDREQ_DRAM` (`GL2C ev=110`): Number of GL2C/EA read requests destined for DRAM address space (upstream of MALL on APU targets; equals `GL2C_MC_RDREQ` on unified memory).
     - `GCEA_RDRAM_SIZE_REQ` (`GCEA ev=77`): Number of 32-byte read data beats requested toward DRAM/Data Fabric (`4.003 x GL2C_EA_RDREQ_128B`).
     - `GCEA_RRET_VLD` (`GCEA ev=66`): Number of 64-byte valid read-return beats from Data Fabric (`2.0004 x GL2C_EA_RDREQ_128B`).
     - `GCEA_WDRAM_SIZE_REQ` (`GCEA ev=78`): Number of 32-byte write data beats requested toward DRAM/Data Fabric (`2.0006 x GL2C_EA_WRREQ_64B`).
     - `GCEA_WRET_VLD` (`GCEA ev=67`): Number of 64-byte valid write-return beats (`1.0005 x GL2C_EA_WRREQ_64B`).
     - `GCEA_SARB_STALLED` (`GCEA ev=63`): System Arbiter stalled cycles due to downstream backpressure from Data Fabric/MALL/memory controllers.
  2. **Clarify `gfx11` / `gfx1151` unit scaling and fix `ALUStalledByLDS` (`400*` legacy formula):**
     - Current descriptions inherit `gfx9` text stating *"Units in quad-cycles (4 cycles)"*.
     - On `gfx1151`, live sweeps prove `SQ_WAVE_CYCLES`, `SQ_WAIT_ANY`, and `SQ_WAIT_INST_LDS` all report in **1-cycle** units (`SQ_WAIT_ANY / SQ_WAVE_CYCLES = 0.997`, `SQ_WAIT_ANY / SQ_WAIT_CNT_VMVS = 1.005`, and `4 * SQ_WAIT_INST_LDS / SQ_WAVE_CYCLES` exceeds `100%` reaching `263%` on LDS-bound microkernels while `1x` yields `65.8%`).
     - In `config.yaml`, the built-in derived metric `ALUStalledByLDS` (`400*reduce(SQ_WAIT_INST_LDS,sum)/reduce(SQ_WAVES,sum)/reduce(GRBM_GUI_ACTIVE,max)`) scales as `(4 / B) * true_stall%` where `B` is the number of sequential workgroup batches: it accidentally matches true stall% when `B = 4` (`59.37%` vs. `62.23%`), but overreports `4x` at `B = 1` and underreports `10x` at `B = 40`. Replacing it with `100 * reduce(SQ_WAIT_INST_LDS,sum) / reduce(SQ_WAVE_CYCLES,sum)` makes it exact and grid-size invariant.
  3. **Confirm Issue `#2352` resolution:** `GL2C_EA_RDREQ_128B * 128 B` now matches exact `64.000 MiB`, `128.000 MiB`, and `256.000 MiB` reads to `100.00%` on `ROCm 10.2`.

---

## 2. Bug Report Draft for `ROCm/rocm-systems` (`gfx1151` `rocprofv3` / `aqlprofile` Gaps)

- **Environment:** AMD Ryzen AI Max+ 395 / Radeon 8060S (`gfx1151`), Linux `7.3.9-1-MANJARO`, ROCm `10.2`, `librocprof-trace-decoder.so.0.2.2`.
- **Reproducible defects (each verified with minimal reproducers in `probes/`):**
  1. **All 14 `SPI_*_CSN` / `SPI_RA_*_FULL_CSN` counters (plus `SPI_RA_REQ_NO_ALLOC`) return `0` on compute workloads:** Per `config.yaml`, `CSN` counters require `SPI_DEBUG_CNTL.DEBUG_PIPE_SEL` selection. `aqlprofile` does not program `DEBUG_PIPE_SEL` on `gfx1151`, leaving `SPI_RA_{VGPR,LDS,BAR,WAVE}_*_FULL_CSN` permanently `0` (only `SPI_BUSY` counts).
  2. **KFD GPU Hang (`rc=-6`) combining HIP Graph replay with heavy `--pmc` passes:** Collecting `GCEA_SARB_STALLED`, `TD_TC_RAM_STALL`, and `GL2C_MC_WRREQ_STALL` during `llama-bench` HIP-Graph decode triggers a KFD hang (`rc=-6`). Disabling graphs (`GGML_CUDA_DISABLE_GRAPHS=1`) makes the identical pass succeed cleanly (`rc=0`).
  3. **`--replay-mode kernel --kernel-replay-beta-enabled` and `--spm-beta-enabled` abort with `SIGABRT` (`rc=-6`)** in `correlation_id.cpp` on minimal single-kernel HIP binaries (`probes/probe_uma_and_gaps.py`).
  4. **ATT (`--att`) works cleanly (`rc=0`),** but `librocprof-trace-decoder.so.0.2.2` decodes one RDNA 3.5 instruction inside a wave32 compute kernel as `v_illegal`. (Note: `LdsLatency` works live at `517.48 cycles` via `accumulate(..., HIGH_RES)` even though raw `SQ_INST_LEVEL_LDS` alone reads `0`.)

---

## 3. Community Wiki Contribution (`strixhalo.wiki` / `strix-halo-guide`)

- **Proposed section:** *Silicon Microarchitecture & ROCm 10.2 Profiling Cheat Sheet (`gfx1151`)* linking back to this repository.
- **High-value takeaways for Strix Halo developers:**
  - Direct 32 MiB MALL hit/miss measurement without `rocprofv3`: load `amd-uncore`, read `amd_df` `ev=0x005+k*0x40` (`um=0x20` total CS vs. `um=0x08` LPDDR5X miss).
  - Use `__builtin_nontemporal_load` / `dlc` (not `slc`) for cold streaming reads and `__builtin_nontemporal_store` for large temporary writes to keep hot KV cache and experts resident in the `900 GB/s` MALL.
  - `hipMalloc` gets true `2 MiB` GPU PTEs (`UTCL1 = 256 MiB`, `UTCL2 = 2 GiB`); avoid `hipHostRegister` for multi-GB buffers if random/strided access matters.
  - True `2.90 GHz` WMMA peaks are `59.4 TFLOPS` (`FP16`/`BF16`/`IU8`, measured `56.5`) and `118.8 TOPS` (`IU4`, measured `109.0`), completely flat up to `176 VGPRs` with zero 15 s STAPM droop at `131 W`.
