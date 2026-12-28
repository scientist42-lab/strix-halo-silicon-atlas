# Contributing to strix-halo-silicon-atlas

This repository collects reproducible hardware measurements and performance
counter checks for AMD Strix Halo (`gfx1151` + Zen 5). Every number published
in `docs/` traces back to a standalone probe in `probes/` and an archived JSON
artifact in `results/`.

Work on one question per branch. Use plain English, define each hardware term
when first needed, and report negative or slower results alongside positive
ones.

## 1. Check what already exists

Read [docs/findings.md](docs/findings.md), [docs/status.md](docs/status.md),
and [docs/next.md](docs/next.md) before starting a new measurement. State the
exact question your change answers and which status row it updates or adds.

## 2. State the claim, status, controls, and weakest link

Record the machine, BIOS, kernel version, kernel command line, ROCm version,
DPM level, and number of rounds. Assign every claim one status:

| Status | What belongs in it |
| --- | --- |
| **Established** | An exact hardware counter calibration, compiled ISA output, kernel struct check, or arithmetic invariant verified by `tools/check_project.py`, backed by both a positive and a negative control. |
| **Observed** | A timing, bandwidth, clock, power, or workload profile measured on a specific machine. State the hardware and software environment; do not generalize single-machine timings to all boards. |
| **Open** | An unmeasured question, an isolated residual without a root cause, or a single-machine finding awaiting second-machine replication. Name what is missing. |

Choose two controls before running a probe: one case where the claimed hardware
effect must appear (positive control) and one where it must disappear or fail
(negative control). Name the weakest link and any scope limit. If a counter
assumption or probe fails on recheck, downgrade every dependent row in
[docs/status.md](docs/status.md) in the same change.

## 3. Make measurements reproducible

- Place standalone microbenchmark harnesses in `probes/`, offline table and
  integrity verifiers in `tools/`, figure/catalog generators in `scripts/`, and
  regression plus negative-control tests in `tests/`.
- Save compact machine-readable outputs in `results/`. Strip local user paths
  (`/home/<user>/`), disk UUIDs, and machine secrets before committing.
- Never alter an archived JSON output or weaken a verifier check just to make a
  test pass.
- When replicating an existing probe on a second Strix Halo board or newer ROCm
  release, keep the original `results/` dataset intact. Run
  `python3 tools/collect_bundle.py --profile quick --out submissions/<board>.json`
  (or `--profile full`), verify with `python3 -I tools/validate_bundle.py`, and
  compare against `submissions/baseline_bios107_rocm102.json` via
  `tools/compare_bundles.py`. See [docs/bundle-schema.md](docs/bundle-schema.md)
  for adding new probe domains without changing the schema.

## 4. Run the offline project check before opening a PR

Stage new or renamed files so Git tracks them, then run:

```bash
python3 -I tools/check_project.py
git diff --cached --check
```

This checks relative file links across all tracked Markdown guides, rebuilds
the fifteen published measurement tables in `docs/findings.md` verbatim from
`results/*.json`, verifies the 255-counter catalog against the raw audit, runs
all positive and negative unit tests in `tests/`, and checks GFM tables, SVGs,
and Python syntax.

Report which probes were executed on live silicon and which checks ran offline
only. In the commit message, state what ran and what did not, and disclose
AI assistance plainly.
