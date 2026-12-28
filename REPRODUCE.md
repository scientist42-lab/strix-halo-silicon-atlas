# Reproducing the measurements

## 1. Offline verification (no GPU required)

From the repository root with Git and Python 3.10+ (standard library only):

```bash
python3 -I tools/check_project.py
```

This verifies relative file links across all tracked guides, rebuilds the fifteen
published tables in [docs/findings.md](docs/findings.md) verbatim from
`results/*.json`, cross-checks the 255-counter catalog against the raw audit,
runs the positive and negative unit tests in `tests/`, and checks GFM tables,
SVG integrity, and Python syntax.

## 2. Live-silicon prerequisites

All probes in `probes/` compile standalone with `hipcc`
(`--offload-arch=gfx1151`) and `g++` (`-O3 -march=native`), write JSON files to
`results/`, and require no changes to system libraries.

- **Hardware:** AMD Ryzen AI Max+ 395 / Radeon 8060S (`gfx1151`, 128 GiB
  LPDDR5X-8000 unified memory).
- **Linux kernel:** 6.14+ / 7.3.x. The archived runs used `7.3.9-1-MANJARO`
  with `iommu=pt ttm.pages_limit=32505856` (2 GiB VRAM carveout + 123.5 GiB
  GTT) and `power_dpm_force_performance_level=auto`.
- **ROCm:** ROCm 10.2 (`/opt/rocm/bin/hipcc`, `/opt/rocm/bin/rocprofv3`,
  `librocprof-trace-decoder.so.0.2.2`).
- **System PMU access:**

```bash
export HSA_ENABLE_COREDUMP=0
sudo sysctl -w kernel.perf_event_paranoid=-1
sudo modprobe amd-uncore
```

## 3. Run the standardized replication bundle (recommended)

To collect a single, sanitized, machine-comparable `atlas_bundle_v1` JSON file
with automatic hardware/BIOS/ROCm provenance without overwriting archived
`results/*.json` files, run:

```bash
# Quick 3-probe core replication bundle (~1-2 min)
python3 tools/collect_bundle.py --profile quick --out submissions/my_board.json

# Validate schema, SHA-256 payload bindings, and zero path/UUID leaks
python3 -I tools/validate_bundle.py submissions/my_board.json

# Compare invariants vs. board-dependent deltas against the single-board baseline
python3 -I tools/compare_bundles.py submissions/baseline_bios107_rocm102.json submissions/my_board.json --format md

# Export tidy CSV or JSONL for notebooks, plotting, or DuckDB
python3 -I tools/compare_bundles.py submissions/baseline_bios107_rocm102.json submissions/my_board.json --format csv --out boards.csv
```

Use `--profile full` for all 9 standalone probes, or attach future/custom probe
scripts with `--extra-probe id=path/to/probe.py`. See
[docs/bundle-schema.md](docs/bundle-schema.md) for the full schema contract.

## 4. Run individual standalone probes

Run from the repository root while the GPU is idle (`gpu_busy_percent <= 2%`):

```bash
# 1. Direct 32 MiB MALL hit/miss sweep and 8-PMC R/W + GCM/CCM check (amd_df)
python3 probes/probe_df_mall_counters.py

# 2. Selective MALL bypass (dlc/slc/glc/NT/CPU), compiled ISA, GPU TLB, and 4 GTT allocators
python3 probes/probe_mall_and_tlb.py

# 3. LDS bank-conflict cost model (b32/b64/b128), WMMA/SUDOT4/VOPD peaks, VGPR cliff, 15 s soak
python3 probes/probe_lds_and_wmma.py

# 4. Coherent UMA ping-pong, warm/cold Zen 5 AVX-512 vs. GPU crossover, special PMU counters
python3 probes/probe_uma_and_gaps.py

# 5. All 13 ROCm 10.2 GPU PMU blocks (slot limits, 255-counter sweep, 8 tiers, ATT, gpu_metrics_v3_0)
python3 probes/probe_pmu_rocm102.py

# 6. GTT coherence vs. TLB span sweep (5 allocators including hipHostMallocNonCoherent + GL1/GL2/UTCL2 PMCs)
python3 probes/probe_gtt_coherence_gap.py

# 7. LDS-tiled WMMA-IU8 vs. SUDOT4 vs. rocBLAS (INT8/BF16/FP16) and hipBLASLt (M = 1..256)
python3 probes/probe_tiled_gemm_crossover.py

# 8. Interleaved AB/BA DPM=auto vs. high sweep (restores auto on exit; optional ATLAS_LLAMA_BENCH + ATLAS_DPM_MODELS)
python3 probes/probe_dpm_abba.py

# 9. ROCm 10.2 coherence escape hatches (ReadOnly / CoarseGrain / NonCoherent) and L0 vs. GL2 slc dlc vs. ISA dlc-only
python3 probes/probe_coherence_escape_and_slc_refetch.py
```

## 5. Optional LLM profiling (`NemoChonk-95B` / `llama-bench`)

Requires a local `llama.cpp` ROCm build and GGUF weights (not included in this
repository):

```bash
export HSA_ENABLE_COREDUMP=0

# Unperturbed kernel durations, dispatch gaps, VGPR/LDS/scratch, and HIP Graph launches
rocprofv3 --kernel-trace --hip-graph-trace --output-format csv json -- <llama-bench cmd>

# Heavy multi-block PMC pass (disable HIP Graphs to avoid KFD rc=-6 hang on gfx1151)
GGML_CUDA_DISABLE_GRAPHS=1 rocprofv3 --pmc GRBM_COUNT GRBM_GUI_ACTIVE GRBM_UTCL2_BUSY \
  GL2C_HIT GL2C_MISS GL2C_EA_RDREQ_128B GCEA_SARB_BUSY GCEA_SARB_STALLED \
  SQ_WAVE_CYCLES SQ_WAIT_ANY SQ_WAIT_CNT_VMVS SQC_LDS_BANK_CONFLICT -- <llama-bench cmd>

# Per-instruction stall trace via ATT/SQTT
rocprofv3 --att --att-target-cu 0 --kernel-include-regex "mul_mat_vec_q" \
  --kernel-iteration-range "[2-2]" -- <llama-bench cmd>
```

## 6. Regenerate figures and counter catalog

```bash
python3 scripts/generate_figures.py
python3 scripts/generate_counter_catalog.py
python3 -I tools/check_project.py
```
