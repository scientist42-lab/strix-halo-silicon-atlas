# Standardized measurement bundle schema (`atlas_bundle_v1`)

Every standalone probe in [`probes/`](../probes/) emits its own probe-specific JSON
payload into `ATLAS_OUT_DIR`. To make second-board replications, newer ROCm
checks, and future hardware domains (such as XDNA 2 NPU, Curve Optimizer / SVI3
rails, PPT Pareto sweeps, or long-context KV matrices) directly comparable
without breaking old readers, this repository defines a three-layer JSON bundle
format (`atlas_bundle_v1`) implemented with Python 3.10+ standard library only.

## 1. Core structure and worked example

A bundle has three layers:

1. **Envelope and provenance (`schema_version`, `bundle_id`, `provenance`, `hygiene`):**
   Records hardware, BIOS/AGESA, kernel, sanitized kernel command line, ROCm/Mesa
   versions, memory geometry, PPT limit, PMU availability, and `VmSwap` pre/post.
2. **Extensible probe map (`probes["<probe_id>"]`):**
   Each probe entry contains:
   - `metrics[]`: flat, typed list of `{name, value, unit, kind}` records where
     `kind` is one of `invariant`, `board_dependent`, or `diagnostic`.
   - `controls[]`: explicit positive and negative control booleans (`{name, passed}`).
   - `raw` (self-contained single-file submission) or `raw_ref` (repo-relative path
     for archived runs), cryptographically bound by `raw_sha256`.
3. **Forward-extensible fields:**
   Any future probe ID, new metric name, or optional `extensions` object passes
   validation and flows straight into comparisons and CSV/JSONL exports without
   changing `schema_version`.

Minimal example combining one existing probe (`df_mall_counters`) and one future
NPU probe (`xdna2_mall_contention`):

```json
{
  "schema_version": "atlas_bundle_v1",
  "bundle_id": "framework-desktop_bios-1.09_rocm-10.2_20261228",
  "provenance": {
    "schema_version": "strix_provenance_v1",
    "timestamp_utc": "2026-12-28T12:00:00Z",
    "board_product": "Framework Desktop",
    "bios_version": "1.09",
    "rocm_version": "10.2",
    "kernel_release": "6.14.0-generic",
    "ppt_limit_w": 95.0,
    "vmswap_kb_pre": 0,
    "vmswap_kb_post": 0
  },
  "hygiene": {
    "sanitized": true,
    "privacy_leaks": 0
  },
  "probes": {
    "df_mall_counters": {
      "probe_version": "1.0",
      "status": "ok",
      "metrics": [
        {"name": "mall.hit_rate_16mib", "value": 98.6, "unit": "pct", "kind": "invariant"},
        {"name": "mall.bw_16mib_cached", "value": 910.4, "unit": "GB/s", "kind": "board_dependent"}
      ],
      "controls": [
        {"name": "df_running_ratio_1_0", "passed": true},
        {"name": "nt_bypasses_mall", "passed": true}
      ],
      "raw_sha256": "<64-hex-sha256>",
      "raw": {}
    },
    "xdna2_mall_contention": {
      "probe_version": "1.0",
      "status": "ok",
      "metrics": [
        {"name": "npu.mall_hit_16mib", "value": 92.4, "unit": "pct", "kind": "invariant"}
      ],
      "controls": [
        {"name": "accel0_present", "passed": true}
      ],
      "raw_sha256": "<64-hex-sha256>",
      "raw": {}
    }
  }
}
```

## 2. One-command collection, validation, and comparison

List built-in profiles and probe IDs:

```bash
python3 tools/collect_bundle.py --list-profiles
```

Run the quick 3-probe replication profile on a Strix Halo host (executes probes
in an isolated temporary `ATLAS_OUT_DIR` so archived `results/*.json` files are
never overwritten):

```bash
python3 tools/collect_bundle.py --profile quick --out submissions/my_board.json
```

Run the full 9-probe suite, or attach a custom future probe script:

```bash
python3 tools/collect_bundle.py --profile full \
  --extra-probe xdna2_mall=path/to/probe_xdna2.py \
  --out submissions/my_board.json
```

Validate any bundle offline (checks schema, finite numbers, SHA-256 bindings,
and zero local user-path or disk-UUID leaks):

```bash
python3 -I tools/validate_bundle.py submissions/my_board.json
```

Compare a second board against the reference single-board baseline
([`submissions/baseline_bios107_rocm102.json`](../submissions/baseline_bios107_rocm102.json))
as a Markdown diff table or tidy CSV / JSONL for notebooks and DuckDB:

```bash
python3 -I tools/compare_bundles.py submissions/baseline_bios107_rocm102.json submissions/my_board.json --format md
python3 -I tools/compare_bundles.py submissions/baseline_bios107_rocm102.json submissions/my_board.json --format csv --out boards.csv
python3 -I tools/compare_bundles.py submissions/baseline_bios107_rocm102.json submissions/my_board.json --format jsonl --out boards.jsonl
```

## 3. Extending with new probes without changing the schema

Any new or external probe can plug into `atlas_bundle_v1` in two ways:

1. **Self-describing JSON output (zero core edits):** Write a top-level
   `"metrics"` (or `"atlas_metrics"`) list of `{name, value, unit, kind}` dicts
   and an optional `"controls"` (or `"atlas_controls"`) list of `{name, passed}`
   dicts into the probe's JSON output. `collect_bundle.py --extra-probe` and
   `--extra-json` adopt them automatically.
2. **Built-in registry entry:** Add a `ProbeSpec` entry and extractor function
   in [`tools/atlas_bundle.py`](../tools/atlas_bundle.py) when promoting a new
   probe into `probes/`.

## 4. Metric classification and tolerance rules

| Kind | Meaning | Cross-board comparison output |
| --- | --- | --- |
| `invariant` | Hardware, ISA, cache-policy, TLB, or PMU property expected to hold across boards on the same silicon and ROCm line. | `MATCH` or `DIFF` using metric `tol_abs` (defaults: `pct` +/-3.0, `x` +/-0.15, `ns` +/-8.0, `count`/`B`/`MiB` exact). |
| `board_dependent` | Bandwidth, latency, throughput, power, temperature, or crossover size that varies with PPT limit, cooling, LPDDR5X speed, or BIOS. | Signed absolute and relative (`%`) delta against baseline. |
| `diagnostic` | Environment or counter-inventory indicator (such as `amd_umc` device count). | Signed delta against baseline. |
