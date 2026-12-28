#!/usr/bin/env python3
"""Validate one or more atlas_bundle_v1 JSON files offline.

When invoked with no paths, validates every JSON file under submissions/.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
ROOT = TOOLS_DIR.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from atlas_bundle import validate_bundle  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Validate atlas_bundle_v1 JSON files.")
    ap.add_argument("paths", nargs="*", type=Path, help="Bundle JSON files (defaults to submissions/*.json)")
    ap.add_argument("--strict-controls", action="store_true", help="Fail if any probe control has passed=false")
    ap.add_argument("--no-hash-check", action="store_true", help="Skip raw_sha256 verification")
    ap.add_argument("--json", action="store_true", help="Emit machine-readable validation summary")
    args = ap.parse_args(argv)

    targets = list(args.paths)
    if not targets:
        sub_dir = ROOT / "submissions"
        targets = sorted(sub_dir.glob("*.json")) if sub_dir.exists() else []
    if not targets:
        print("No bundle JSON files found to validate.", file=sys.stderr)
        return 1

    results: list[dict[str, object]] = []
    failed = False
    for path in targets:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            errs = [f"failed to load JSON: {exc}"]
        else:
            errs = validate_bundle(
                data,
                repo_root=ROOT,
                check_hashes=not args.no_hash_check,
                strict_controls=args.strict_controls,
            )
        ok = not errs
        if not ok:
            failed = True
        results.append({
            "path": str(path),
            "ok": ok,
            "errors": errs,
        })

    if args.json:
        print(json.dumps({"ok": not failed, "results": results}, indent=2))
    else:
        for r in results:
            if r["ok"]:
                print(f"PASS bundle {r['path']}")
            else:
                print(f"FAIL bundle {r['path']}:", file=sys.stderr)
                for err in r["errors"]:  # type: ignore[union-attr]
                    print(f"  - {err}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
