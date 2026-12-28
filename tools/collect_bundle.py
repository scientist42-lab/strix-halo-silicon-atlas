#!/usr/bin/env python3
"""Collect or package a standardized, validated atlas_bundle_v1 JSON artifact.

Examples:
  # Run the 3-probe quick replication profile on a live Strix Halo host (never overwrites results/)
  python3 tools/collect_bundle.py --profile quick --out submissions/my_board.json

  # Run all 9 standalone probes plus a custom future probe (e.g. XDNA 2 NPU)
  python3 tools/collect_bundle.py --profile full --extra-probe xdna2=path/to/probe_xdna2.py --out my_board.json

  # Pack already-archived JSON files offline into a reference bundle
  python3 tools/collect_bundle.py --pack-dir results --ref-relative --out submissions/baseline_bios107_rocm102.json
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

TOOLS_DIR = Path(__file__).resolve().parent
ROOT = TOOLS_DIR.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from atlas_bundle import (  # noqa: E402
    PROBE_REGISTRY,
    PROFILES,
    build_bundle,
    build_probe_entry,
    collect_provenance,
    finalize_provenance,
    slugify,
    validate_bundle,
)


def _git_info(root: Path) -> tuple[str | None, bool | None]:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, stderr=subprocess.DEVNULL, text=True).strip()
        dirty = bool(
            subprocess.check_output(["git", "status", "--porcelain"], cwd=root, stderr=subprocess.DEVNULL, text=True).strip()
        )
        return sha, dirty
    except (OSError, subprocess.SubprocessError):
        return None, None


def _parse_extra_spec(spec: str) -> tuple[str, Path, str | None]:
    if "=" not in spec:
        raise ValueError(f"Expected id=path[:output.json], got {spec!r}")
    probe_id, rhs = spec.split("=", 1)
    probe_id = probe_id.strip()
    if ":" in rhs:
        path_s, out_name = rhs.rsplit(":", 1)
        return probe_id, Path(path_s), out_name.strip() or None
    return probe_id, Path(rhs), None


def _run_probe_script(script_path: Path, out_dir: Path, expected_filename: str | None, timeout_s: float) -> tuple[str, dict[str, Any] | None, float, str | None]:
    env = os.environ.copy()
    env["ATLAS_OUT_DIR"] = str(out_dir)
    before = {p.name for p in out_dir.glob("*.json")}
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            [sys.executable, str(script_path)],
            cwd=ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return "error", None, time.monotonic() - t0, f"timeout after {timeout_s:.0f}s"
    except OSError as exc:
        return "error", None, time.monotonic() - t0, str(exc)

    elapsed = time.monotonic() - t0
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-3:]
        return "error", None, elapsed, f"rc={proc.returncode}: {' | '.join(tail)}"

    target: Path | None = None
    if expected_filename and (out_dir / expected_filename).is_file():
        target = out_dir / expected_filename
    else:
        created = sorted(p for p in out_dir.glob("*.json") if p.name not in before)
        if len(created) == 1:
            target = created[0]
        elif created:
            target = max(created, key=lambda p: p.stat().st_mtime)

    if target is None:
        # Allow a custom probe that prints pure JSON to stdout.
        stdout_s = (proc.stdout or "").strip()
        if stdout_s.startswith("{"):
            try:
                parsed = json.loads(stdout_s)
                if isinstance(parsed, dict):
                    return "ok", parsed, elapsed, None
            except json.JSONDecodeError:
                pass
        return "error", None, elapsed, "probe exited 0 but emitted no JSON file in ATLAS_OUT_DIR or stdout"

    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return "error", None, elapsed, f"invalid JSON in {target.name}: {exc}"
    if not isinstance(raw, dict):
        return "error", None, elapsed, f"probe output root in {target.name} is not a JSON object"
    return "ok", raw, elapsed, None


def _pack_from_dir(
    pack_dir: Path,
    selected_probes: list[str] | None,
    extra_jsons: list[str],
    ref_relative: bool,
) -> dict[str, dict[str, Any]]:
    probes_out: dict[str, dict[str, Any]] = {}
    targets = selected_probes if selected_probes else list(PROBE_REGISTRY.keys())
    for pid in targets:
        if pid not in PROBE_REGISTRY:
            raise ValueError(f"Unknown probe id in --probes: {pid!r}")
        spec = PROBE_REGISTRY[pid]
        fpath = pack_dir / spec.output_filename
        if not fpath.is_file():
            continue
        raw = json.loads(fpath.read_text(encoding="utf-8"))
        raw_ref: str | None = None
        if ref_relative:
            raw_ref = fpath.resolve().relative_to(ROOT.resolve()).as_posix()
        probes_out[pid] = build_probe_entry(
            probe_id=pid,
            raw=raw,
            status="ok",
            raw_ref=raw_ref,
            embed_raw=not ref_relative,
        )

    for item in extra_jsons:
        pid, fpath, _ = _parse_extra_spec(item)
        raw = json.loads(fpath.read_text(encoding="utf-8"))
        raw_ref = fpath.resolve().relative_to(ROOT.resolve()).as_posix() if ref_relative else None
        probes_out[pid] = build_probe_entry(
            probe_id=pid,
            raw=raw,
            status="ok",
            script=None,
            raw_ref=raw_ref,
            embed_raw=not ref_relative,
        )
    return probes_out


def _apply_provenance_overrides(prov: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    out = dict(prov)
    if args.board_label:
        out["board_product"] = args.board_label
    if args.board_vendor:
        out["board_vendor"] = args.board_vendor
    if args.bios:
        out["bios_version"] = args.bios
    if args.rocm:
        out["rocm_version"] = args.rocm
    if args.kernel:
        out["kernel_release"] = args.kernel
    if args.ppt_w is not None:
        out["ppt_limit_w"] = float(args.ppt_w)
    if args.dram_mts is not None:
        out["dram_trained_mts"] = int(args.dram_mts)
    if args.dpm:
        out["dpm_force_level"] = args.dpm
    return out


def _default_bundle_id(prov: dict[str, Any]) -> str:
    board = slugify(str(prov.get("board_product") or "strix-halo"), "strix-halo")
    bios = slugify(str(prov.get("bios_version") or "bios"), "bios")
    rocm = slugify(str(prov.get("rocm_version") or "rocm"), "rocm")
    day = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d")
    return f"{board}_{bios}_rocm-{rocm}_{day}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Collect or package a standardized atlas_bundle_v1 JSON measurement bundle.")
    ap.add_argument("--list-profiles", action="store_true", help="Print available profiles and registered probe IDs")
    ap.add_argument("--profile", choices=sorted(PROFILES.keys()), default="quick", help="Built-in probe profile to run (default: quick)")
    ap.add_argument("--probes", type=str, default=None, help="Comma-separated probe IDs overriding --profile")
    ap.add_argument("--extra-probe", action="append", default=[], help="Custom probe script as id=path.py[:output.json]")
    ap.add_argument("--pack-dir", type=Path, default=None, help="Offline mode: package existing JSONs from this directory instead of running probes")
    ap.add_argument("--extra-json", action="append", default=[], help="Offline mode: include extra JSON file as id=path.json")
    ap.add_argument("--ref-relative", action="store_true", help="Store repo-relative raw_ref + SHA-256 instead of embedding raw JSON")
    ap.add_argument("--timeout-s", type=float, default=600.0, help="Per-probe timeout in seconds (default: 600)")
    ap.add_argument("--no-external-prov", action="store_true", help="Skip external CLI queries during provenance collection")
    ap.add_argument("--use-host-provenance", action="store_true", help="In --pack-dir mode, collect provenance from the local host")
    ap.add_argument("--timestamp-utc", type=str, default=None, help="Explicit ISO-8601 UTC timestamp override")
    ap.add_argument("--bundle-id", type=str, default=None, help="Explicit bundle_id slug")
    ap.add_argument("--atlas-git-sha", type=str, default=None, help="Explicit atlas git SHA override (marks atlas_git_dirty=false)")
    ap.add_argument("--board-label", type=str, default=None, help="Override provenance.board_product")
    ap.add_argument("--board-vendor", type=str, default=None, help="Override provenance.board_vendor")
    ap.add_argument("--bios", type=str, default=None, help="Override provenance.bios_version")
    ap.add_argument("--rocm", type=str, default=None, help="Override provenance.rocm_version")
    ap.add_argument("--kernel", type=str, default=None, help="Override provenance.kernel_release")
    ap.add_argument("--ppt-w", type=float, default=None, help="Override provenance.ppt_limit_w")
    ap.add_argument("--dram-mts", type=int, default=None, help="Override provenance.dram_trained_mts")
    ap.add_argument("--dram-gib", type=float, default=None, help="Override provenance.dram_total_gib")
    ap.add_argument("--dpm", type=str, default=None, help="Override provenance.dpm_force_level")
    ap.add_argument("--notes", type=str, default=None, help="Optional free-text notes recorded in the bundle")
    ap.add_argument("--out", type=Path, default=None, help="Output bundle JSON path (prints to stdout if omitted)")
    args = ap.parse_args(argv)

    if args.list_profiles:
        payload = {
            "profiles": {k: list(v) for k, v in PROFILES.items()},
            "probes": {
                pid: {"script": s.script, "output_filename": s.output_filename, "description": s.description}
                for pid, s in PROBE_REGISTRY.items()
            },
        }
        print(json.dumps(payload, indent=2))
        return 0

    if args.probes is not None:
        raw_list = [p.strip() for p in args.probes.split(",") if p.strip()]
        selected: list[str] | None = [] if raw_list == ["none"] else raw_list
    else:
        selected = None

    if args.pack_dir is not None:
        probes_out = _pack_from_dir(args.pack_dir, selected, args.extra_json, args.ref_relative)
        if not probes_out:
            print(f"ERROR: no matching probe JSON files found in {args.pack_dir}", file=sys.stderr)
            return 1
        if args.use_host_provenance:
            prov = collect_provenance(run_external=not args.no_external_prov)
        else:
            prov = {
                "schema_version": "strix_provenance_v1",
                "timestamp_utc": args.timestamp_utc or dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "board_vendor": None,
                "board_product": None,
                "bios_version": None,
                "bios_date": None,
                "agesa_string": None,
                "os_pretty_name": None,
                "kernel_release": None,
                "kernel_cmdline": None,
                "linux_firmware_pkg": None,
                "rocm_version": None,
                "mesa_version": None,
                "gpu_pci_device": None,
                "ttm_pages_limit": None,
                "ttm_page_pool_size": None,
                "bios_uma_vram_mib": None,
                "gtt_total_mib": None,
                "dram_total_gib": None,
                "dram_trained_mts": None,
                "vm_swappiness": None,
                "vm_watermark_boost_factor": None,
                "platform_profile": None,
                "dpm_force_level": None,
                "ppt_limit_w": None,
                "pmu_availability": None,
                "xdna_accel_nodes": [],
                "amdnpu_firmware_present": None,
                "vmswap_kb_pre": None,
                "vmswap_kb_post": None,
            }
        # Adopt kernel/cmdline/PMU availability from archived artifacts unless overridden.
        pmu_entry = probes_out.get("pmu_rocm102")
        if pmu_entry:
            p_raw = pmu_entry.get("raw")
            if p_raw is None and pmu_entry.get("raw_ref"):
                p_raw = json.loads((ROOT / pmu_entry["raw_ref"]).read_text(encoding="utf-8"))
            if isinstance(p_raw, dict):
                hp = p_raw.get("host_pmus", {})
                if hp.get("uname") and not args.kernel:
                    prov["kernel_release"] = hp["uname"]
                if hp.get("cmdline"):
                    prov["kernel_cmdline"] = hp["cmdline"]
                    m_ttm = re.search(r"\bttm\.pages_limit=(\d+)\b", str(hp["cmdline"]))
                    if m_ttm:
                        prov["ttm_pages_limit"] = int(m_ttm.group(1))
                ev_devs = hp.get("event_source_devices", {})
                if isinstance(ev_devs, dict) and prov.get("pmu_availability") is None:
                    prov["pmu_availability"] = {
                        "amd_df": ("amd_df" in ev_devs) or ("df_mall_counters" in probes_out),
                        "amd_l3": "amd_l3" in ev_devs,
                        "amd_iommu": any(str(k).startswith("amd_iommu") for k in ev_devs),
                        "amd_umc_count": sum(1 for k in ev_devs if str(k).startswith("amd_umc_")),
                        "rapl_power": "power" in ev_devs,
                        "gpu_metrics_bytes": 264,
                    }
        elif "df_mall_counters" in probes_out and prov.get("pmu_availability") is None:
            prov["pmu_availability"] = {"amd_df": True}
        coh_entry = probes_out.get("coherence_escape_and_slc_refetch")
        if coh_entry and not args.rocm:
            c_raw = coh_entry.get("raw")
            if c_raw is None and coh_entry.get("raw_ref"):
                c_raw = json.loads((ROOT / coh_entry["raw_ref"]).read_text(encoding="utf-8"))
            if isinstance(c_raw, dict) and isinstance(c_raw.get("meta"), dict) and c_raw["meta"].get("rocm"):
                prov["rocm_version"] = str(c_raw["meta"]["rocm"])
        prov = _apply_provenance_overrides(prov, args)
        if args.dram_gib is not None:
            prov["dram_total_gib"] = float(args.dram_gib)
        if args.timestamp_utc:
            prov["timestamp_utc"] = args.timestamp_utc
        prov["vmswap_kb_post"] = prov.get("vmswap_kb_pre")
    else:
        prov = collect_provenance(run_external=not args.no_external_prov)
        run_ids = selected if selected is not None else list(PROFILES[args.profile])
        probes_out = {}
        with tempfile.TemporaryDirectory(prefix="atlas_bundle_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            for pid in run_ids:
                if pid not in PROBE_REGISTRY or PROBE_REGISTRY[pid].script is None:
                    print(f"ERROR: unknown or non-runnable probe id: {pid!r}", file=sys.stderr)
                    return 2
                spec = PROBE_REGISTRY[pid]
                print(f"[RUN] {pid} ({spec.script}) ...", file=sys.stderr, flush=True)
                status, raw, elapsed, err = _run_probe_script(
                    ROOT / spec.script, tmp_path, spec.output_filename, args.timeout_s
                )
                probes_out[pid] = build_probe_entry(
                    probe_id=pid,
                    raw=raw,
                    status=status,
                    elapsed_s=elapsed,
                    embed_raw=True,
                    error_message=err,
                )
            for item in args.extra_probe:
                pid, script_p, out_name = _parse_extra_spec(item)
                print(f"[RUN] {pid} ({script_p}) ...", file=sys.stderr, flush=True)
                status, raw, elapsed, err = _run_probe_script(script_p, tmp_path, out_name, args.timeout_s)
                probes_out[pid] = build_probe_entry(
                    probe_id=pid,
                    raw=raw,
                    status=status,
                    script=script_p.name,
                    elapsed_s=elapsed,
                    embed_raw=True,
                    error_message=err,
                )
        prov = finalize_provenance(_apply_provenance_overrides(prov, args))
        if args.dram_gib is not None:
            prov["dram_total_gib"] = float(args.dram_gib)
        if args.timestamp_utc:
            prov["timestamp_utc"] = args.timestamp_utc

    if args.atlas_git_sha:
        git_sha, git_dirty = args.atlas_git_sha, False
    else:
        git_sha, git_dirty = _git_info(ROOT)
    bundle_id = args.bundle_id or _default_bundle_id(prov)
    bundle = build_bundle(
        bundle_id=bundle_id,
        provenance=prov,
        probes=probes_out,
        atlas_git_sha=git_sha,
        atlas_git_dirty=git_dirty,
        notes=args.notes,
    )

    errs = validate_bundle(bundle, repo_root=ROOT, check_hashes=True)
    if errs:
        print("ERROR: generated bundle failed validation:", file=sys.stderr)
        for e in errs:
            print(f"  - {e}", file=sys.stderr)
        return 1

    rendered = json.dumps(bundle, indent=2) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
        print(f"Wrote validated bundle {args.out} ({len(probes_out)} probes)", file=sys.stderr)
    else:
        print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
