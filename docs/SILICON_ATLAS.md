# AMD Strix Halo (`gfx1151`) Live-Silicon Microarchitecture Atlas

This document organizes measured microarchitectural laws for AMD Strix Halo (Ryzen AI Max+ 395, 16 Zen 5 cores, 2x 32 MiB CPU L3, Radeon 8060S `gfx1151` with 20 WGPs / 40 CUs / 80 SIMD32, 2 MiB GL2, 32 MiB MALL, 128 GiB LPDDR5X-8000 unified memory at 256.0 GB/s wire peak) in logical dependency order from memory fabric up to shader execution and CPU-GPU cooperation.

Test environment: Linux `7.3.9-1-MANJARO` (`iommu=pt amdgpu.gttsize=126976 ttm.pages_limit=32505856 amdgpu.cwsr_enable=0`, `kernel.perf_event_paranoid=-1`, `amd-uncore` loaded), ROCm `10.2` (`rocprofv3`, `librocprof-trace-decoder.so.0.2.2`), sustained 2.90 GHz GFX clock.

---

## 1. Memory Hierarchy and Direct 32 MiB MALL Hardware Characterization

### 1.1 Direct Data Fabric MALL Hit and Miss Counters

On Strix Halo, the 32 MiB Memory-Attached Last-Level (MALL) cache is physically partitioned across the 16 Data Fabric Coherent Slaves (2 MiB slice per Coherent Slave, `CS 0..15`). Because GPU cache blocks (`GL2C`, `GCEA`) sit upstream of the Data Fabric, `GL2C_EA_RDREQ_DRAM` counts all transactions targeting unified DRAM address space regardless of whether they later hit or miss in MALL.

Sweeping `amd_df` Coherent Slave events (`0x01..0x3F`) across MALL-resident and MALL-bypass workloads reveals a direct hardware MALL hit/miss counter pair at `event = 0x005 + k * 0x40` (`k = 0..15`, 64-byte beat granularity, zero multiplexing up to 8 simultaneous PMCs per pass on DF 4.5):

- `amd_df` `event = 0x005 + k * 0x40, umask = 0x20`: Pre-MALL total Coherent Slave read beats across all masters (MALL hits plus LPDDR5X misses).
- `amd_df` `event = 0x005 + k * 0x40, umask = 0x08`: Post-MALL LPDDR5X DRAM read miss beats only.
- `amd_df` `event = 0x01F + k * 0x40, umask = 0xFFF`: LPDDR5X DRAM write beats across all masters (`64 B/beat`; combines with `0x005:0x08` and `0x005:0x20` in one 8-PMC `rr = 1.00` pass).
- Exact hardware MALL hit rate: `1 - sum(um=0x08) / sum(um=0x20)`.
- For per-master isolation (GPU `GCM0..7` vs. Zen 5 `CCM0`/`CCM1`), see [`PMU_REFERENCE_ROCM102.md`](PMU_REFERENCE_ROCM102.md#41-complete-strix-halo-data-fabric-amd_df-df-45-event-map).

| Working Set / Mode | Kernel BW (GB/s) | CS Total `um=0x20` (GB/s) | LPDDR5X Miss `um=0x08` (GB/s) | MALL Hit BW (GB/s) | MALL Hit Rate | Running Ratio |
|---|---:|---:|---:|---:|---:|---:|
| `8 MiB` cached | `1107.89` | `828.69` | `10.46` | `818.23` | `98.74%` | `1.00` |
| `16 MiB` cached | `986.77` | `892.85` | `10.86` | `881.98` | `98.78%` | `1.00` |
| `24 MiB` cached | `986.98` | `940.58` | `10.27` | `930.30` | `98.91%` | `1.00` |
| `32 MiB` cached | `952.12` | `908.33` | `10.68` | `897.65` | `98.82%` | `1.00` |
| `40 MiB` cached | `729.26` | `665.00` | `87.04` | `577.96` | `86.91%` | `1.00` |
| `48 MiB` cached | `685.10` | `637.57` | `96.23` | `541.34` | `84.91%` | `1.00` |
| `64 MiB` cached | `579.11` | `555.33` | `173.76` | `381.57` | `68.71%` | `1.00` |
| `128 MiB` cached | `219.55` | `225.63` | `224.16` | `1.47` | `0.65%` | `1.00` |
| `16 MiB` non-temporal (`NT`) | `240.21` | `216.76` | `215.69` | `1.06` | `0.49%` | `1.00` |
| `128 MiB` non-temporal (`NT`) | `217.64` | `222.11` | `221.19` | `0.92` | `0.41%` | `1.00` |

Two architectural findings follow directly from this table:

1. **Thrash-resistant MALL replacement:** Sequential scans at `40 MiB`, `48 MiB`, and `64 MiB` retain `86.9%`, `84.9%`, and `68.7%` hit rates (`579` to `729 GB/s`) rather than collapsing to `0%` as LRU would. Only at `128 MiB` does the hit rate fall to `0.65%`.
2. **Direct non-temporal bypass proof:** On the exact same `16 MiB` buffer, switching from normal cached loads (`98.78%` MALL hit, `10.86 GB/s` DRAM) to `__builtin_nontemporal_load` drops the hardware MALL hit rate to `0.49%` (`215.69 GB/s` DRAM).
3. **Live 8-PMC R/W and Per-Master `GCM`/`CCM` verification (`rr = 1.00`):** In two 8-PMC passes on DF 4.5, `GPU_READ_16M_MALL` measures `845.0 GB/s` Pre-MALL CS vs. `2.1 GB/s` DRAM RD (`99.8%` MALL hit) and `841.9 GB/s` GPU `GCM_R` (`0.4%` parity, CPU `CCM_R = 1.2 GB/s`); `GPU_READ_128M_DRAM` measures `235.3 GB/s` DRAM RD vs. `234.3 GB/s` `GCM_R` (`0.2%` hit); and `GPU_WRITE_128M_DRAM` (`205.2 GB/s` kernel) measures **`211.8 GB/s` DRAM WR (`0x01F:0xFFF`)** and **`205.7 GB/s` GPU `GCM_W`** (`0.2%` parity).

*Artifact:* `results/df_mall_direct_counters.json`, `probes/probe_df_mall_counters.py`.

### 1.2 Selective MALL Bypass, Dirty-Store Collapse, and CPU-GPU MALL Sharing

To isolate which GFX11 cache modifier prevents streaming traffic from evicting hot data (such as KV cache or active MoE experts) out of the 32 MiB MALL, we prime a `16 MiB` hot buffer into MALL, run a `64 MiB` interferer, and then re-read the `16 MiB` hot buffer (median of 5 runs per arm).

| Interferer (`64 MiB` over `16 MiB` Hot Buffer) | Interferer BW (GB/s) | Hot Probe BW (GB/s) | MALL Retention | Hot `GL1_Lat` (ns) | Hot `EA_Stl/Bsy` |
|---|---:|---:|---:|---:|---:|
| Control (no interferer) | `0.0` | `732.6` | `100.0%` | `145.0` | `3.60` |
| Cached read (`64 MiB`) | `221.2` | `216.7` | `0.0%` | `1272.9` | `11.51` |
| `__builtin_nontemporal_load` | `256.4` | `697.2` | `93.1%` | `202.2` | `1.89` |
| ISA `global_load_b128 off dlc` | `270.1` | `708.9` | `95.4%` | n/a | n/a |
| ISA `global_load_b128 off slc dlc` | `266.4` | `739.3` | `101.3%` | n/a | n/a |
| ISA `global_load_b128 off glc slc dlc` | `256.7` | `749.0` | `103.2%` | `167.6` | `1.90` |
| ISA `global_load_b128 off glc` (no `dlc`) | `197.4` | `208.5` | `-1.6%` | n/a | n/a |
| ISA `global_load_b128 off slc` (no `dlc`) | `208.6` | `208.5` | `-1.6%` | `1392.3` | `12.38` |
| ISA `global_load_b128 off glc slc` (no `dlc`) | `207.6` | `207.8` | `-1.7%` | `1288.2` | `12.28` |
| Cached write (`64 MiB`) | `302.1` | `95.4` | `-23.5%` | `2926.4` | `26.78` |
| `__builtin_nontemporal_store` | `184.5` | `770.4` | `107.3%` | `230.2` | `1.89` |
| ISA `global_store_b128 off slc` (no `dlc`) | `298.0` | `92.8` | `-24.0%` | `2606.0` | `28.98` |
| CPU 16-thread stream (`128 MiB` host RAM) | host | `211.4` | `-1.0%` | n/a | n/a |

Key hardware laws for `gfx1151`:

1. **`dlc` is the hardware MALL-bypass bit, not `slc` (confirmed via compiled `gfx1151` ISA):** `hipcc -O3 -S --cuda-device-only` emits `global_load_b128 ... off slc dlc` for `__builtin_nontemporal_load` and `global_store_b128 ... off glc slc dlc` for `__builtin_nontemporal_store`. `slc` and `glc+slc` without `dlc` evict `100%` of the hot buffer from MALL (`208 GB/s`), whereas adding `dlc` retains `93%` to `103%` (`697` to `749 GB/s`).
2. **Normal cached stores pollute MALL with dirty writebacks:** A `64 MiB` cached write leaves `32 MiB` of dirty lines in MALL, cutting the subsequent `16 MiB` read down to `95.4 GB/s` (`2926 ns` GL1 read latency, `26.78` EA stall-to-busy). `__builtin_nontemporal_store` leaves the hot buffer completely intact at `770.4 GB/s`.
3. **The 32 MiB MALL is physically shared with the Zen 5 CPU:** A `128 MiB` 16-thread CPU memory stream completely evicts the GPU's `16 MiB` hot buffer (`732.6` down to `211.4 GB/s`). Background CPU RAM activity during GPU inference therefore evicts GPU MALL residency in addition to sharing LPDDR5X bandwidth.

*Artifact:* `results/mall_bypass_and_gpu_tlb.json`, `probes/probe_mall_and_tlb.py`.

### 1.3 GPU-Side Latency Separation Across All Cache Tiers (Without `amd_df`)

When `amd-uncore` is unavailable, normalizing `GL1C_GL2_REQ_READ_LATENCY / GL1C_REQ_MISS` by effective GFX clock (`eff_SCLK = GRBM_COUNT / kernel_us`) removes `DPM=auto` SCLK scaling (which dropped SCLK to `1368 MHz` on the `128 MiB` cached tier) and separates every memory level cleanly:

| Working Set Tier | Bare BW (GB/s) | Eff. SCLK (MHz) | `GL1` Hit Rate | `GL2` Hit Rate | `GL1->GL2` Lat (ns) | `EA_Stl/Bsy` | `UTCL2` Busy |
|---|---:|---:|---:|---:|---:|---:|---:|
| `256 KiB` (40 WG) | `532.3` | `2549` | `87.9%` | `75.04%` | `301.7` | `13.46` | `11.3%` |
| `1 MiB` (GL2 hit) | `1106.0` | `2580` | `61.0%` | `94.98%` | `138.1` | `16.43` | `17.0%` |
| `2 MiB` (GL2 edge) | `961.5` | `2451` | `20.5%` | `95.93%` | `130.1` | `11.82` | `20.9%` |
| `8 MiB` (32M MALL) | `453.4` | `2852` | `0.0%` | `0.01%` | `514.9` | `4.63` | `54.8%` |
| `16 MiB` (32M MALL) | `402.9` | `2819` | `0.0%` | `0.01%` | `596.8` | `5.65` | `88.1%` |
| `64 MiB` (LPDDR5X) | `208.8` | `2849` | `0.0%` | `0.00%` | `901.1` | `10.28` | `97.4%` |
| `128 MiB` (LPDDR5X) | `220.7` | `1368` | `0.0%` | `0.00%` | `825.6` | `7.66` | `98.8%` |
| `128 MiB NT` (bypass) | `245.2` | `2829` | `0.0%` | `0.51%` | `762.6` | `7.87` | `98.8%` |

*Artifact:* `results/pmu_rocm102_audit.json`, `probes/probe_pmu_rocm102.py`.

---

## 2. GPU TLB (`UTCL1` / `UTCL2`) Geometry and GTT Page-Size Behavior

Large models (50 to 100 GB) reside almost entirely in GTT on Strix Halo (2 GiB carveout VRAM plus 123.5 GiB GTT). A single-thread randomized pointer chase at `2 MiB` stride touches at most `2048 * 128 B = 256 KiB` of data across a `4 GiB` virtual address span, keeping 100% of data lines inside the `2 MiB` GL2 cache so every latency step reflects pure GPU address translation.

### 2.1 Exact `UTCL1` and `UTCL2` Capacities on `hipMalloc` (`4 GiB` GTT)

| Stride | VA Span | Distinct Pages | Data Footprint | Hop Latency (ns) | Translation Regime |
|---:|---:|---:|---:|---:|---|
| `2 MiB` | `16..256 MiB` | `8..128` | `1..16 KiB` | `34.8..49.0` | `UTCL1` hit (`128` entries = `256 MiB` reach) |
| `2 MiB` | `512..2048 MiB` | `256..1024` | `32..128 KiB` | `71.1..87.0` | `UTCL1` miss, `UTCL2` hit (`1024` entries = `2 GiB` reach) |
| `2 MiB` | `4096 MiB` | `2048` | `256 KiB` | `149.3` | `UTCL2` miss -> GPU page-table walk (`+74 ns`) |
| `64 KiB` | `4..16 MiB` | `64..256` | `8..32 KiB` | `44.8..49.0` | `UTCL1` hit |
| `64 KiB` | `64..512 MiB` | `1024..8192` | `128..1024 KiB` | `170.1..567.7` | Multi-level TLB miss and page walk |
| `4 KiB` | `1..2 MiB` | `256..512` | `32..64 KiB` | `40.7..47.2` | Coalesced `2 MiB` PTE hit |
| `4 KiB` | `16..64 MiB` | `4096..16384` | `512..2048 KiB` | `323.0..468.5` | Heavy TLB pressure |

### 2.2 Allocator Comparison at `2 GiB` GTT (`hipMalloc` vs. `hipHostMalloc` vs. Verified `2 MiB THP` vs. `4 KiB` `hipHostRegister`)

| Allocator (`2 GiB` GTT) | Verified Host THP | Stream (GB/s) | Stream `UTCL2` | Coalesced `720K` Scatter | Uncoalesced `16B/thr` | `512M` @ `64K` (ns) | `2G` @ `2M` (ns) | `amd_iommu_0` PTE Misses |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `hipMalloc(2 GiB)` | n/a (GPU) | `233.4` | `1.0%` | `70.1 GB/s` (`0.0%` UTCL2) | `19.9 GB/s` | `232.5` | `83.2` | `16109` |
| `hipHostMalloc(2 GiB)` | pinned | `231.1` | `5.1%` | `70.4 GB/s` (`0.0%` UTCL2) | `18.2 GB/s` | `223.6` | `141.5` | `511` |
| `mmap(2M aligned, THP) + reg` | `2048 MiB` | `229.0` | `4.0%` | `68.7 GB/s` (`4.1%` UTCL2) | `20.2 GB/s` | `227.6` | `140.7` | `243` |
| `mmap(4K NOHUGEPAGE) + reg` | `0 MiB` | `230.8` | `98.8%` | `54.6 GB/s` (`94.0%` UTCL2) | `13.3 GB/s` | `315.1` | `146.2` | `8126` |

Three practical conclusions hold for large-model inference:

1. **2 MiB alignment + THP dramatically lowers `UTCL2` and `IOMMU` overhead on `hipHostRegister`:** Aligning `mmap` to `2 MiB` with `MADV_HUGEPAGE` (confirmed `2048.0 MiB` in `/proc/self/smaps`) drops `GRBM_UTCL2_BUSY` from `98.8%` to `4.0%` (`24.7x`) on streaming and from `94.0%` to `4.1%` (`22.9x`) on coalesced scatter, lifts coalesced scatter throughput `+26%` (`54.6` to `68.7 GB/s`), and reduces `amd_iommu_0` PTE misses `33x` (`8126` to `243`).
2. **`hipMalloc` still uniquely achieves `UTCL2` hit latency at `2 GiB` (`83.2 ns`):** Both `hipHostMalloc` (`141.5 ns`) and verified 2 MiB THP `hipHostRegister` (`140.7 ns`) match `hipMalloc` at `512 MiB` (`224` to `232 ns`), yet incur an extra translation step at `2 GiB` compared to `hipMalloc`.
3. **Uncoalesced write amplification vs. pure TLB cost separated cleanly:** On `hipMalloc`, contiguous streaming hits `233.4 GB/s`, pure coalesced `512 B/wave` `720 KiB` scatter hits `70.1 GB/s` (`54.6 GB/s` on `4 KiB` pages), and uncoalesced `16 B/thread` scatter drops to `19.9 GB/s` (`13.3 GB/s` on `4 KiB`).

*Artifact:* `results/mall_bypass_and_gpu_tlb.json`, `probes/probe_mall_and_tlb.py`.

---

## 3. LDS Bank-Conflict Cost Model (`32` Banks x `4 B`)

Measured across 40 CUs (`640` workgroups x `256` threads, `16 KiB` LDS per workgroup) with `SQC_LDS_BANK_CONFLICT` and `SQC_LDS_IDX_ACTIVE`:

| Instruction & Access Pattern | Bandwidth (TB/s) | Conflict Ratio (`BC/Idx`) | Conflict Cyc / LDS Inst | `SQ_WAIT_INST_LDS` % |
|---|---:|---:|---:|---:|
| `ds_read_b32` clean (stride `1`) | `4.065` | `0.0%` | `0.00` | `24.8%` |
| `ds_read_b32` 4-way (stride `4`) | `2.090` | `74.9%` | `3.96` | `52.9%` |
| `ds_read_b32` 16-way (stride `16`) | `0.530` | `93.7%` | `19.79` | `56.7%` |
| `ds_read_b32` 32-way (stride `32`) | `0.265` | `96.9%` | `40.91` | `50.0%` |
| `ds_read_b32` padded `+4 B` (stride `33`) | `4.380` | `0.0%` | `0.00` | `0.6%` |
| `ds_read_b64` clean (stride `1`) | `8.258` | `0.0%` | `0.00` | `48.3%` |
| `ds_read_b64` 2-way (stride `2`) | `4.149` | `49.9%` | `1.99` | `58.5%` |
| `ds_read_b64` 4-way (stride `4`) | `2.099` | `74.9%` | `5.98` | `57.8%` |
| `ds_read_b64` 8-way (stride `8`) | `1.058` | `87.5%` | `13.95` | `64.6%` |
| `ds_read_b64` padded `+8 B` (stride `17`) | `8.253` | `0.0%` | `0.00` | `48.3%` |
| `ds_read_b128` clean (stride `1`) | `7.471` | `0.0%` | `0.00` | `56.5%` |
| `ds_read_b128` 2-way (stride `2`) | `4.202` | `50.0%` | `3.99` | `60.0%` |
| `ds_read_b128` 4-way (stride `4`) | `2.118` | `75.0%` | `11.98` | `62.6%` |
| `ds_read_b128` padded `+16 B` (stride `9`) | `7.476` | `0.0%` | `0.00` | `56.5%` |

`ds_read_b64` achieves the highest LDS read bandwidth on `gfx1151` (`8.258 TB/s`), exceeding both `ds_read_b128` (`7.471 TB/s`) and `ds_read_b32` (`4.380 TB/s`). Minimal stride padding (`+4 B` for `b32`, `+8 B` for `b64`, `+16 B` for `b128`) drives bank conflicts to `0.0%` without exceeding the `64 KiB` per-CU LDS occupancy ceiling.

*Artifact:* `results/lds_and_wmma_roofline.json`, `probes/probe_lds_and_wmma.py`.

---

## 4. Compute Roofline (`WMMA`, `SUDOT4`, `VOPD`) and VGPR Occupancy Cliff

### 4.1 Verified Architectural Peaks at `2.90 GHz`

On 40-CU RDNA 3.5 (`gfx1151`), each CU executes `512` FLOPs/cycle for `FP16`/`BF16`/`IU8` `16x16x16` WMMA (`59.39 TFLOPS` theoretical at `2.90 GHz`) and `1024` OPs/cycle for `IU4` WMMA (`118.78 TOPS` theoretical at `2.90 GHz`). In a 15-second sustained `BF16 WMMA` soak, GFX clock held `2899 MHz` with zero STAPM droop (`55.37` at `0.07 s` -> `56.29` at `5.6 s` -> `55.86 TFLOPS` at `14.8 s`, `131.1 W` max socket PPT, `75.0 C` max).

| Compute Kernel (`gfx1151`) | Measured Throughput | Silicon Peak % | VGPRs | Scratch (B) | Waves / CU | Dual-Issue (`VOPD`) % |
|---|---:|---:|---:|---:|---:|---:|
| `WMMA_IU4` (`16x16x16 -> i32`) | `109.03 TOPS` | `91.8%` | `40` | `0` | `31.66` | `11.1%` |
| `WMMA_BF16` (`16x16x16 -> f32`) | `56.49 TFLOPS` | `95.1%` | `48` | `0` | `31.65` | `19.9%` |
| `WMMA_IU8` (`16x16x16 -> i32`) | `54.88 TOPS` | `92.4%` | `48` | `0` | `31.71` | `19.9%` |
| `WMMA_FP16` (`16x16x16 -> f32`) | `54.54 TFLOPS` | `91.8%` | `56` | `0` | `31.66` | `33.2%` |
| `SUDOT4` (`v_dot4_i32_iu8`) | `29.18 TOPS` | n/a | `16` | `0` | `31.70` | `0.0%` |
| `VOPD` Dual-Issue FP32 FMA | `22.77 TFLOPS` | n/a | `24` | `0` | `31.05` | `100.0%` |

### 4.2 VGPR Occupancy Plateau and Spill Cliff (`BF16 WMMA`)

Sweeping live register pressure from `24` to `192` VGPRs shows that `BF16 WMMA` throughput remains flat (`55.09` to `56.53 TFLOPS`, `>= 97.5%` of peak) all the way up to `176` VGPRs (`13.77 waves/CU`, `0 B` scratch). Crossing into `192` VGPRs triggers a `228 B` scratch spill (`9.74 waves/CU`) and immediately halves throughput to `27.35 TFLOPS` (`-50.5%`).

### 4.3 Small-Batch GEMM Crossover (`N = 3072, K = 3072`)

For untiled small-batch GEMMs (`M = 2..32`), `SUDOT4` avoids `16`-row WMMA tile padding waste at `M = 2` (`0.023` vs `0.037 ms`) and `M = 4` (`0.026` vs `0.036 ms`). At **`M = 8`**, `WMMA-IU8` crosses over (`0.037` vs `0.039 ms`), reaching `1.65x` speedup at `M = 16` (`0.037` vs `0.061 ms`) and `2.13x` at `M = 32` (`0.052` vs `0.111 ms`).

*Artifact:* `results/lds_and_wmma_roofline.json`, `probes/probe_lds_and_wmma.py`.

---

## 5. Fine-Grain UMA Coherence and Zen 5 AVX-512 vs. GPU Crossover

Using `hipHostMalloc(..., hipHostMallocCoherent)` with system-scope atomics (`__hip_atomic_load/store` with `__HIP_MEMORY_SCOPE_SYSTEM`), a persistent GPU thread and a Zen 5 CPU thread completed `2000` coherent ping-pong rounds with zero `hipMemcpy` and zero `hipDeviceSynchronize`:

- **Coherent atomic round-trip latency:** `846.3 ns` (`423.2 ns` one-way, `19x` faster than `hipDeviceSynchronize` at `8.0` to `8.5 us`).

Comparing a single Zen 5 AVX-512 core (both warm in CPU L1/L2/L3 and cold from a rotating `192 MiB` DRAM pool, with compiler barrier) against a Radeon 8060S kernel performing the same complete scalar reduction (`RMSNorm` + `atomicAdd` reduction) establishes the exact offload thresholds:

| Tensor Size | Zen 5 Warm (1T) | Zen 5 Cold DRAM (1T) | GPU Sync (`hipDeviceSynchronize`) | GPU Async (Stream) | Warm Winner (Async) | Cold Winner (Async) |
|---:|---:|---:|---:|---:|---|---|
| `1 KiB` | `0.004 us` | `0.034 us` | `7.80 us` | `2.19 us` | CPU (`548x`) | CPU (`64x`) |
| `4 KiB` | `0.013 us` | `0.102 us` | `8.13 us` | `2.61 us` | CPU (`201x`) | CPU (`26x`) |
| `16 KiB` | `0.051 us` | `0.422 us` | `9.58 us` | `3.94 us` | CPU (`77x`) | CPU (`9.3x`) |
| `64 KiB` | `0.288 us` | `1.547 us` | `14.80 us` | `9.12 us` | CPU (`32x`) | CPU (`5.9x`) |
| `256 KiB` | `1.137 us` | `6.454 us` | `27.32 us` | `19.66 us` | CPU (`17x`) | CPU (`3.05x`) |
| `1 MiB` | `4.718 us` | `24.942 us` | `32.94 us` | `20.07 us` | CPU (`4.25x`) | GPU (`1.24x`) |
| `4 MiB` | `28.945 us` | `107.158 us` | `35.64 us` | `24.69 us` | GPU (`1.17x`) | GPU (`4.34x`) |

Even cold from LPDDR5X DRAM, a single Zen 5 core beats GPU async full reduction up to `256 KiB` (`6.45` vs. `19.66 us`) and GPU sync up to `1 MiB` (`24.94` vs. `32.94 us`). Note that multi-block GPU `atomicAdd` contention adds ~`15 us` at `>= 256 KiB` compared to partial block-sum kernels (`3.7 us` without cross-block reduction).

*Artifact:* `results/uma_coherence_and_special_pmus.json`, `probes/probe_uma_and_gaps.py`.

---

## 6. Case Study: 13-Block ROCm 10.2 & Live ATT Forensics on a 54 GB MoE LLM (`NemoChonk-95B`)

Applying the 13-block hardware counter suite and live ATT (`--att`) to `llama.cpp` running `NemoChonk-Nano-95B-A7B` (`54 GB` GGUF, MXFP4 MoE + Q8_0 dense/GDN) yields four concrete hardware diagnostics:

1. **Quantified AQL/CPC dispatch gap ceiling on Decode (`tg16`):** Across `19981` dispatches (`518.2 ms` active GPU time, `0 B` scratch, `150` `hipGraphLaunch` calls covering `84.5%` of dispatches), `19297` inter-kernel gaps fall in `2` to `10 us` (`48.18 ms` total, `9.3%` of active GPU time, mean `2.47 us` per gap). Lowering graph segments to retained PM4 indirect buffers directly targets this `9.3%` gap budget.
2. **Eager non-graph gap bottleneck in Multi-Token Prediction (`MTP dmax=2`):** `115` `hipGraphLaunch` calls cover only `49.3%` of `21011` dispatches (`49`-kernel draft graph plus `7` reused target verify graphs), leaving `10089` eager gaps in `10` to `50 us` totaling `327.0 ms` (`20.1%` of `1623.2 ms` active GPU time), with `CPC_ME1_BUSY_FOR_PACKET_DECODE = 29.7%`.
3. **2.00 billion LDS bank-conflict cycles in Prefill (`pp512`):** `SQC_LDS_BANK_CONFLICT` isolates `1.996 billion` stall cycles across `pp512`, `99.8%` inside two kernels: `mul_mat_q<MXFP4, J=32>` (`1.553 billion`, `77.8%`, `0.45` conflict cycles per LDS instruction) and `mul_mat_q<Q8_0, J=128>` (`438.9 million`, `22.0%`, `0.24` cycles per LDS instruction). Decode `tg16` records `0` LDS bank conflicts.
4. **GPU TLB (`UTCL2`) and EA backpressure on 54 GB GTT weights + Live ATT ISA stalls:** `GRBM_UTCL2_BUSY` reaches `52.2%` globally on `tg16` (`65.8%` to `72.9%` in `mul_mat_vec_q`), `67.5%` on MTP (`83.8%` to `85.9%` in `mmvq`), and `93.9%` on MoE `quantize_mmq_q8_1` (`GCEA_SARB_STALLED/BUSY = 11.37`, `VMVS = 83.5%`). Live `--att` instruction traces on `mul_mat_vec_q<Q8_0>` show `96.6%` to `97.5%` stall latency with `98.8%` to `99.4%` concentrated on a single `s_waitcnt vmcnt(2)` instruction (`90.4%` on `s_waitcnt vmcnt(3)` for `MXFP4`).

*Artifact:* `results/nemochonk_95b_forensics.json`.

---

## 7. Methodological Notes and Audit Resolutions

An audit of the initial probes identified five methodological caveats; three were resolved directly via follow-up live-silicon runs and two remain explicit scope boundaries:

1. **Resolved (`E2b` 2 MiB THP + `smaps` VMA parser):** The initial `/proc/self/smaps` parser rejected VMA header lines containing `:` (`00:00`), and `mmap(nullptr, ...)` was unaligned. Fixing both verified `2048.0 MiB` (`100%`) 2 MiB THP backing and exposed the `24.7x` `UTCL2` drop (`98.8%` to `4.0%`) and `33x` IOMMU miss drop in Section 2.2.
2. **Resolved (`E2b` coalesced vs. uncoalesced scatter):** Adding `k_coalesced_tlb_scatter` (`512 B/wave` coalesced per page) cleanly separated pure `4 KiB` vs. `2 MiB` PTE fragmentation (`70.1` vs. `54.6 GB/s`, `-26%`) from uncoalesced `16 B/thread` write amplification (`19.9` vs. `13.3 GB/s`).
3. **Resolved (`E5b` warm/cold CPU barrier + full GPU reduction):** Adding `__attribute__((noinline))` + compiler barrier, a `192 MiB` cold-DRAM arm, and full GPU `atomicAdd` scalar reduction updated Section 5 (cold CPU wins `<= 256 KiB` async / `<= 1 MiB` sync; warm CPU wins `<= 1 MiB` async).
4. **Scope boundary (`E4b` small-batch GEMM crossover `M = 8`):** Measured with untiled global-memory kernels (`k_gemm_wmma_iu8` vs. `k_gemm_sdot4`); LDS-tiled `MMQ` or `rocBLAS` implementations may shift the exact crossover batch size.
5. **Scope boundary (`3C` `DPM=auto` SCLK scaling on `T6_128M_x2`):** Effective SCLK dropped to `1368 MHz` under `DPM=auto` (`2849 MHz` on `64M`, `2829 MHz` on `128M NT`). Normalizing `GL1C_GL2_REQ_READ_LATENCY / GL1C_REQ_MISS` by `eff_SCLK` removes clock distortion from nanosecond latency; controlled throughput sweeps should record `gpu_metrics_v3_0` clocks alongside `amd_df`.
