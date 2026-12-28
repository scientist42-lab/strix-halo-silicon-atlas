# Upstream issues, PR comments, and community notes

Concrete, reproducible reports derived from the measurements in `results/`,
linked to their live upstream ROCm threads.

## Live upstream links (2026-12-28)

- **Counter units & `ALUStalledByLDS` analysis:** [ROCm/rocm-systems#17298](https://github.com/ROCm/rocm-systems/pull/17298#issuecomment-8150424971)
- **`gfx1151` `rocprofv3` / `aqlprofile` bug report (`SPI_*_CSN`, HIP-Graph KFD hang, `SIGABRT`):** [ROCm/rocm-systems#19226](https://github.com/ROCm/rocm-systems/issues/19226)
- **ROCm/TheRock community summary & second-board replication thread:** [ROCm/TheRock#10979](https://github.com/ROCm/TheRock/discussions/10979)
- **Note on `config.yaml` descriptions:** Live `ROCm/rocm-systems` `develop` now populates all 410 `gfx1151` descriptions (`0` empty descriptions), so item 1 below is archived for historical reference against ROCm 10.2 packages.

## 1. Reference notes for `ROCm/rocm-systems` (`counter_defs.yaml` for `gfx1151`)

Target file: `projects/rocprofiler-sdk/source/share/rocprofiler-sdk/counter_defs.yaml`

1. **Populate empty descriptions for calibrated `gfx1151` counters (77 raw counters currently have `description: ''`):**
   - `GL2C_EA_RDREQ_DRAM` (`GL2C`, event 110): GL2/EA read requests targeting DRAM address space (upstream of MALL on APU targets; equals `GL2C_MC_RDREQ` on unified memory).
   - `GCEA_RDRAM_SIZE_REQ` (`GCEA`, event 77): 32-byte read data beats sent from GCEA to Data Fabric (`4.003 x GL2C_EA_RDREQ_128B`).
   - `GCEA_RRET_VLD` (`GCEA`, event 66): 64-byte valid read-return beats from Data Fabric (`2.0004 x GL2C_EA_RDREQ_128B`).
   - `GCEA_WDRAM_SIZE_REQ` (`GCEA`, event 78): 32-byte write data beats sent from GCEA to Data Fabric (`2.0006 x GL2C_EA_WRREQ_64B`).
   - `GCEA_WRET_VLD` (`GCEA`, event 67): 64-byte valid write-return beats (`1.0005 x GL2C_EA_WRREQ_64B`).
   - `GCEA_SARB_STALLED` (`GCEA`, event 63): System Arbiter stalled cycles caused by downstream backpressure from Data Fabric, MALL, or memory controllers.
2. **Correct `gfx11` / `gfx1151` unit descriptions and fix `ALUStalledByLDS`:**
   - Current descriptions inherit `gfx9` text stating "Units in quad-cycles (4 cycles)".
   - On `gfx1151`, live sweeps establish that `SQ_WAVE_CYCLES`, `SQ_WAIT_ANY`, and `SQ_WAIT_INST_LDS` report in 1-cycle units (`SQ_WAIT_ANY / SQ_WAVE_CYCLES = 0.997`; multiplying `SQ_WAIT_INST_LDS / SQ_WAVE_CYCLES` by 4 reaches 263% on LDS microkernels, while 1x sits in 48.3% to 65.8%).
   - The built-in derived metric `ALUStalledByLDS` (`400*reduce(SQ_WAIT_INST_LDS,sum)/reduce(SQ_WAVES,sum)/reduce(GRBM_GUI_ACTIVE,max)`) scales as `(4 / B) * true_stall%`, where `B` is the number of sequential workgroup batches. It reads 59.37% (vs. 62.23%) only when `B = 4`, overreports 4x at `B = 1`, and underreports 10x at `B = 40`. Replacing it with `100 * reduce(SQ_WAIT_INST_LDS,sum) / reduce(SQ_WAVE_CYCLES,sum)` removes the grid-size bias.
3. **Confirm Issue #2352 resolution:** `GL2C_EA_RDREQ_128B * 128 B` matches 64.000 MiB, 128.000 MiB, and 256.000 MiB reads to 100.00% on ROCm 10.2.

## 2. Bug report draft for `ROCm/rocm-systems` (`gfx1151` `rocprofv3` / `aqlprofile`)

Environment: AMD Ryzen AI Max+ 395 / Radeon 8060S (`gfx1151`), Linux `7.3.9-1-MANJARO`, ROCm 10.2, `librocprof-trace-decoder.so.0.2.2`. Minimal reproducers live in `probes/`.

1. **All 14 `SPI_*_CSN` / `SPI_RA_*_FULL_CSN` counters (plus `SPI_RA_REQ_NO_ALLOC`) return 0 on compute workloads:** Per `config.yaml`, `CSN` counters require `SPI_DEBUG_CNTL.DEBUG_PIPE_SEL`. `aqlprofile` does not program `DEBUG_PIPE_SEL` on `gfx1151`, leaving only `SPI_BUSY` active.
2. **KFD GPU hang (`rc=-6`) combining HIP Graph replay with heavy `--pmc` passes:** Collecting `GCEA_SARB_STALLED`, `TD_TC_RAM_STALL`, and `GL2C_MC_WRREQ_STALL` during `llama-bench` HIP-Graph decode triggers a KFD hang (`rc=-6`). Disabling graphs (`GGML_CUDA_DISABLE_GRAPHS=1`) makes the same pass succeed (`rc=0`).
3. **`--replay-mode kernel --kernel-replay-beta-enabled` and `--spm-beta-enabled` abort with `SIGABRT` (`rc=-6`)** in `correlation_id.cpp` on minimal single-kernel HIP binaries (`probes/probe_uma_and_gaps.py`).
4. **ATT (`--att`) runs (`rc=0`),** but `librocprof-trace-decoder.so.0.2.2` decodes one RDNA 3.5 instruction in `gated_delta_net_cuda_hh3` as `v_illegal`. (`LdsLatency` does work live at 517.48 cycles via `accumulate(..., HIGH_RES)` even though raw `SQ_INST_LEVEL_LDS` alone reads 0.)

## 3. Community documentation note (`strixhalo.wiki` / `strix-halo-guide`)

Concise operational findings for Strix Halo developers:

- Measure 32 MiB MALL hit rate directly without `rocprofv3`: load `amd-uncore` and read `amd_df` `ev=0x005+k*0x40` (`um=0x20` pre-MALL total CS vs. `um=0x08` LPDDR5X miss) alongside `0x01F+k*0x40, um=0xFFF` for DRAM writes (8 PMCs/pass at `rr=1.00`).
- Use `__builtin_nontemporal_load` (`slc dlc`) and `__builtin_nontemporal_store` (`glc slc dlc`) for cold streaming buffers so hot KV cache and active weights stay in the 32 MiB MALL (`dlc` bypasses MALL; `slc` alone does not).
- Prefer `hipMalloc` for multi-GB GPU buffers (`UTCL1` = 256 MiB, `UTCL2` = 2 GiB at 83.2 ns). If using `hipHostRegister`, 2 MiB-aligned `mmap` with verified `MADV_HUGEPAGE` cuts `UTCL2` busy 24.7x (98.8% to 4.0%), cuts IOMMU misses 33x, and raises coalesced scatter +26%, though `hipMalloc` still leads on 2 GiB pointer chasing (83.2 vs. 140.7 ns).
- At 2.90 GHz, WMMA reaches 56.5 TFLOPS (`BF16`) and 109.0 TOPS (`IU4`), staying flat through 176 VGPRs before spilling 228 B (-50.5%) at 192 VGPRs.
