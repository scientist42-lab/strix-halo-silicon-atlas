#!/usr/bin/env python3
"""Compare one or more atlas_bundle_v1 files and export Markdown, tidy CSV, or JSONL."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
ROOT = TOOLS_DIR.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from atlas_bundle import (  # noqa: E402
    VALID_KINDS,
    render_comparison_markdown,
    render_tidy_csv,
    render_tidy_jsonl,
    validate_bundle,
)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Compare atlas_bundle_v1 JSON files or export tidy CSV/JSONL.")
    ap.add_argument("bundles", nargs="+", type=Path, help="Bundle JSON paths (first is baseline reference)")
    ap.add_argument("--format", choices=("md", "csv", "jsonl"), default="md", help="Output format (default: md)")
    ap.add_argument("--kind", choices=("all", *VALID_KINDS), default="all", help="Metric kind filter")
    ap.add_argument("--skip-validate", action="store_true", help="Skip bundle validation before comparing")
    ap.add_argument("--out", type=Path, default=None, help="Optional output file path")
    args = ap.parse_args(argv)

    loaded: list[dict[str, object]] = []
    for path in args.bundles:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not args.skip_validate:
            errs = validate_bundle(data, repo_root=ROOT, check_hashes=True)
            if errs:
                print(f"ERROR: invalid bundle {path}:", file=sys.stderr)
                for e in errs:
                    print(f"  - {e}", file=sys.stderr)
                return 1
        loaded.append(data)

    if args.format == "md":
        output = render_comparison_markdown(loaded, kind_filter=args.kind)
    elif args.format == "csv":
        output = render_tidy_csv(loaded, kind_filter=args.kind)
    else:
        output = render_tidy_jsonl(loaded, kind_filter=args.kind)

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(output, encoding="utf-8")
    else:
        print(output, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
