# References

Entries record what was actually read or inspected and distinguish primary
installed files from issue-tracker entries and unread leads.

## ROCm 10.2 and `rocprofiler-sdk`

- Installed `rocprofiler-sdk` counter definitions,
  `/opt/rocm/share/rocprofiler-sdk/config.yaml` (ROCm 10.2, `gfx1151` entries:
  255 raw counters across 13 blocks, 155 derived expressions, 77 blank
  descriptions, `SPI_DEBUG_CNTL.DEBUG_PIPE_SEL` note on `SPI_CSN_*`,
  `accumulate(SQ_INST_LEVEL_LDS, HIGH_RES)` on `LdsLatency`, and the `400*`
  formula on `ALUStalledByLDS`). (checked, primary installed file)
- `librocprof-trace-decoder.so.0.2.2` (ROCm 10.2 ATT/SQTT decoder tested live
  with `rocprofv3 --att`). (checked, live execution)
- `ROCm/rocm-systems` Issue `#2352` (`GL2C_EA_RDREQ_128B` 50% underreport on
  older ROCm builds). Verified fixed to 100.00% exact byte counts on ROCm 10.2
  in `results/pmu_rocm102_audit.json`. (checked, issue reference + live
  verification)
- `ROCm/rocm-systems` Issue `#3428` (PC sampling unsupported on `gfx1151`).
  Confirmed live via `rocprofv3-avail info --pc-sampling` returning empty and
  `--pc-sampling-beta-enabled` exiting with `rc=1`. (checked, issue reference +
  live verification)

## Linux kernel (`7.3.9-1-MANJARO`) and uncore drivers

- `arch/x86/events/amd/uncore.c` (`amd-uncore.ko.zst`, Linux 7.3.9-1-MANJARO):
  exposes `amd_df` (Data Fabric 4.5, 8 GP PMCs), `amd_l3`, and `amd_umc_0..15`.
  (checked, live kernel module + sysfs `format/` and `events/` trees)
- `drivers/gpu/drm/amd/include/kgd_pp_interface.h` (`struct gpu_metrics_v3_0`,
  264 bytes, `format_revision = 3`, `content_revision = 0`, unpacked with
  `<HBB49H2xQIH2x4I45H2x8I4x`). Verified against live
  `/sys/class/drm/card1/device/gpu_metrics` and `rocm-smi`. (checked, live
  binary decode + struct size verification)
- Linux `amd_iommu_0` sysfs PMU (`/sys/bus/event_source/devices/amd_iommu_0`,
  24 events). (checked, live sysfs + `perf_event_open`)

## AMD architecture manuals and community leads

- AMD RDNA 3.5 (`gfx1151`) ISA and cache-policy modifiers (`glc`, `slc`, `dlc`):
  verified directly on silicon via `hipcc -O3 -S --cuda-device-only` assembly
  output and the 15-arm MALL retention matrix in
  `results/mall_bypass_and_gpu_tlb.json`. (checked, live silicon + compiler ISA)
- AMD Processor Programming Reference (PPR) for Family 1Ah Model 70h (Data
  Fabric 4.5 Coherent Slave / `GCM` / `CCM` event encodings): event codes
  `0x005`, `0x01F`, `0x41F`, `0x61E`, `0x65E` were verified by live sweep and
  kernel-bandwidth parity on silicon; the unpublished NDA PPR itself was not
  opened. (verified empirically on silicon; vendor NDA manual not opened)
- `ggml-org/llama.cpp` (`llama-bench`, ROCm 10.2 build) and
  `NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL` (54 GB GGUF): used as the
  real-world workload for [Findings, Section 9](findings.md#9-what-does-the-telemetry-stack-find-on-a-54-gb-moe-llm-nemochonk-95b).
  (checked, local execution; weights not redistributed in this repository)
