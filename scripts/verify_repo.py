#!/usr/bin/env python3
"""Repository integrity, GFM table, prose hygiene, and artifact verifier for strix-halo-silicon-atlas."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

AI_CLICHES = [
    "delve", "crucial", "crucially", "robust", "comprehensive", "nuanced",
    "multifaceted", "furthermore", "moreover", "pivotal", "landscape",
    "tapestry", "underscore", "foster", "showcase",
]

FORBIDDEN_PRIVATE = [
    "Wave 1",
    "Wave 2",
    "Phase P1",
    "Phase P2",
    "Phase P3",
    "Phase P4",
]
HOME_PATH_RE = re.compile(r"/home/[a-zA-Z0-9_-]+/")


def check_gfm_tables(md_path: Path) -> list[str]:
    errs: list[str] = []
    lines = md_path.read_text(encoding="utf-8").splitlines()
    in_code = False
    expected_cols: int | None = None
    for idx, raw in enumerate(lines, 1):
        s = raw.strip()
        if s.startswith("```"):
            in_code = not in_code
            expected_cols = None
            continue
        if in_code:
            continue
        if s.startswith("|") and s.endswith("|"):
            # Count unescaped pipes
            unesc = re.findall(r"(?<!\\)\|", s)
            ncols = len(unesc) - 1
            if expected_cols is None:
                expected_cols = ncols
            elif ncols != expected_cols:
                errs.append(f"{md_path.relative_to(ROOT)}:{idx}: GFM table column mismatch ({ncols} vs {expected_cols})")
        else:
            expected_cols = None
    return errs


def check_prose_hygiene(md_path: Path) -> list[str]:
    errs: list[str] = []
    lines = md_path.read_text(encoding="utf-8").splitlines()
    in_code = False
    for idx, raw in enumerate(lines, 1):
        s = raw.strip()
        if s.startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            continue
        # No prose em-dashes
        if "\u2014" in raw:
            errs.append(f"{md_path.relative_to(ROOT)}:{idx}: contains em-dash")
        # No AI cliches (word-boundary case-insensitive)
        low = raw.lower()
        for word in AI_CLICHES:
            if re.search(rf"\b{word}\b", low):
                errs.append(f"{md_path.relative_to(ROOT)}:{idx}: contains forbidden cliche '{word}'")
        for priv in FORBIDDEN_PRIVATE:
            if priv in raw:
                errs.append(f"{md_path.relative_to(ROOT)}:{idx}: contains internal/private string '{priv}'")
        if HOME_PATH_RE.search(raw):
            errs.append(f"{md_path.relative_to(ROOT)}:{idx}: contains local /home/<user>/ path")
    return errs


def check_json_artifacts() -> list[str]:
    errs: list[str] = []
    res_dir = ROOT / "results"
    if not res_dir.exists():
        return ["results/ directory missing"]
    jsons = sorted(res_dir.glob("*.json"))
    if not jsons:
        return ["no JSON artifacts in results/"]
    for jp in jsons:
        txt = jp.read_text(encoding="utf-8")
        try:
            json.loads(txt)
        except json.JSONDecodeError as e:
            errs.append(f"{jp.relative_to(ROOT)}: invalid JSON: {e}")
        if HOME_PATH_RE.search(txt):
            errs.append(f"{jp.relative_to(ROOT)}: contains local /home/<user>/ path")
    return errs


def check_svgs() -> list[str]:
    errs: list[str] = []
    for sp in sorted((ROOT / "assets").glob("*.svg")):
        txt = sp.read_text(encoding="utf-8")
        if "<svg" not in txt or "</svg>" not in txt:
            errs.append(f"{sp.relative_to(ROOT)}: malformed SVG")
        if HOME_PATH_RE.search(txt):
            errs.append(f"{sp.relative_to(ROOT)}: contains local /home/<user>/ path")
    return errs


def main() -> int:
    errors: list[str] = []
    md_files = sorted(list(ROOT.glob("*.md")) + list((ROOT / "docs").glob("*.md")))
    for md in md_files:
        errors.extend(check_gfm_tables(md))
        errors.extend(check_prose_hygiene(md))
    errors.extend(check_json_artifacts())
    errors.extend(check_svgs())
    if errors:
        print("VERIFY FAILED:")
        for e in errors:
            print("  -", e)
        return 1
    print(f"VERIFY OK: {len(md_files)} markdown docs, {len(list((ROOT / 'results').glob('*.json')))} JSON artifacts, {len(list((ROOT / 'assets').glob('*.svg')))} SVGs passed all checks.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
