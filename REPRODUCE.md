# Reproducing the Strix Halo Silicon Atlas

All probes compile standalone with `hipcc` (`--offload-arch=gfx1151`) and `g++` (`-O3 -march=native`), write JSON results to `results/`, and require zero modifications to system libraries.

## Prerequisites

- **Hardware:** AMD Ryzen AI Max+ 395 / Radeon 8060S (`gfx1151`, RDNA 3.5, 128 GiB LPDDR5X-8000 UMA).
- **OS & Kernel:** Linux `6.14+` / `7.3.x` with `iommu=pt amdgpu.gttsize=126976 ttm.pages_limit=32505856 amdgpu.cwsr_enable=0`.
- **ROCm:** ROCm `10.2` (`/opt/rocm/bin/hipcc`, `/opt/rocm/bin/rocprofv3`, `librocprof-trace-decoder.so`).
- **Non-root Host/DF PMUs:**
  ```bash
  sudo sysctl -w kernel.perf_event_paranoid=-1
  sudo modprobe amd-uncore
  ```
- **Recommended safety flag:** `export HSA_ENABLE_COREDUMP=0`.

## Running the Standalone Probes

Run each probe from the repository root while the GPU is idle (`gpu_busy_percent <= 2%`):

```bash
# 1. All 13 ROCm 10.2 GPU PMU blocks (slot limits, 255-counter liveness, 8-tier memory calibration, ATT check)
python3 probes/probe_pmu_rocm102.py

# 2. Selective 32 MiB MALL bypass (dlc/slc/glc/NT/CPU sharing) and GPU TLB (UTCL1/UTCL2 & 4 allocators)
python3 probes/probe_mall_and_tlb.py

# 3. LDS bank-conflict cost model (b32/b64/b128) and WMMA/SUDOT4/VOPD roofline + 15 s STAPM soak
python3 probes/probe_lds_and_wmma.py

# 4. Fine-grain coherent CPU-GPU atomic ping-pong, Zen 5 AVX-512 crossover, and special PMU counters
python3 probes/probe_uma_and_gaps.py

# 5. Direct hardware 32 MiB MALL hit/miss proof via amd_df (requires `sudo modprobe amd-uncore`)
python3 probes/probe_df_mall_counters.py
```

## Regenerating Figures, Counter Catalog, and Running Integrity Checks

```bash
# Regenerate all 5 journal SVGs directly from results/*.json
python3 scripts/generate_figures.py

# Regenerate the 255-counter catalog (docs/ALL_255_COUNTERS.md + results/pmu_255_catalog.json)
python3 scripts/generate_counter_catalog.py

# Regenerate the interactive GitHub Pages Web Atlas (docs/index.html)
python3 scripts/build_web_atlas.py

# Verify GFM tables, prose hygiene, SVG integrity, HTML, and JSON consistency
python3 scripts/verify_repo.py
```
