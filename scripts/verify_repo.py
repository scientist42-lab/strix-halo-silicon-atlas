#!/usr/bin/env python3
"""Repository integrity, GFM table, prose hygiene, SVG, JSON, and Python syntax verifier."""
from __future__ import annotations

import ast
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
    "173/255",
    "173 / 255",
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
        if "\u2014" in raw:
            errs.append(f"{md_path.relative_to(ROOT)}:{idx}: contains em-dash")
        low = raw.lower()
        for word in AI_CLICHES:
            if re.search(rf"\b{word}\b", low):
                errs.append(f"{md_path.relative_to(ROOT)}:{idx}: contains forbidden cliche '{word}'")
        for priv in FORBIDDEN_PRIVATE:
            if priv in raw:
                errs.append(f"{md_path.relative_to(ROOT)}:{idx}: contains internal/stale string '{priv}'")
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

    audit_p = res_dir / "pmu_rocm102_audit.json"
    cat_p = res_dir / "pmu_255_catalog.json"
    if audit_p.exists() and cat_p.exists():
        audit = json.loads(audit_p.read_text(encoding="utf-8"))
        cat = json.loads(cat_p.read_text(encoding="utf-8"))
        bl_total = sum(v["total"] for v in audit["block_liveness"].values())
        bl_live = sum(v["live_count"] for v in audit["block_liveness"].values())
        if cat.get("total_raw_counters") != bl_total or len(cat.get("counters", [])) != bl_total:
            errs.append(f"pmu_255_catalog.json total mismatch ({cat.get('total_raw_counters')} vs {bl_total})")
        if cat.get("base_sweep_live") != bl_live:
            errs.append(f"pmu_255_catalog.json base_sweep_live mismatch ({cat.get('base_sweep_live')} vs {bl_live})")

    sub_dir = ROOT / "submissions"
    if sub_dir.exists():
        for jp in sorted(sub_dir.glob("*.json")):
            txt = jp.read_text(encoding="utf-8")
            try:
                json.loads(txt)
            except json.JSONDecodeError as e:
                errs.append(f"{jp.relative_to(ROOT)}: invalid JSON: {e}")
            if HOME_PATH_RE.search(txt):
                errs.append(f"{jp.relative_to(ROOT)}: contains local /home/<user>/ path")

    zenodo = ROOT / ".zenodo.json"
    if zenodo.exists():
        try:
            json.loads(zenodo.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            errs.append(f".zenodo.json: invalid JSON: {e}")
    return errs


def check_svgs() -> list[str]:
    errs: list[str] = []
    svgs = sorted((ROOT / "assets").glob("*.svg"))
    if len(svgs) < 6:
        errs.append(f"expected at least 6 SVGs in assets/, found {len(svgs)}")
    for sp in svgs:
        txt = sp.read_text(encoding="utf-8")
        if "<svg" not in txt or "</svg>" not in txt:
            errs.append(f"{sp.relative_to(ROOT)}: malformed SVG")
        if HOME_PATH_RE.search(txt):
            errs.append(f"{sp.relative_to(ROOT)}: contains local /home/<user>/ path")
        for stale in ("173/255", "173 / 255"):
            if stale in txt:
                errs.append(f"{sp.relative_to(ROOT)}: contains stale counter count '{stale}'")
    return errs


def check_python_scripts() -> list[str]:
    errs: list[str] = []
    py_dirs = ("probes", "scripts", "tools", "tests")
    py_files: list[Path] = []
    for d in py_dirs:
        p = ROOT / d
        if p.exists():
            py_files.extend(sorted(p.glob("*.py")))
    for py in py_files:
        txt = py.read_text(encoding="utf-8")
        try:
            ast.parse(txt, filename=str(py))
        except SyntaxError as e:
            errs.append(f"{py.relative_to(ROOT)}: Python syntax error: {e}")
        if HOME_PATH_RE.search(txt):
            errs.append(f"{py.relative_to(ROOT)}: contains local /home/<user>/ path")
        if py.parent.name == "probes":
            for priv in ("Phase P1", "Phase P2", "Phase P3", "Phase P4", "Step 3 Comprehensive"):
                if priv in txt:
                    errs.append(f"{py.relative_to(ROOT)}: contains internal sprint string '{priv}'")
            if "OUT_JSON.parent.mkdir" not in txt:
                errs.append(f"{py.relative_to(ROOT)}: missing OUT_JSON.parent.mkdir(parents=True, exist_ok=True)")
    return errs


def main() -> int:
    errors: list[str] = []
    md_files = sorted(list(ROOT.glob("*.md")) + list((ROOT / "docs").glob("*.md")))
    for md in md_files:
        errors.extend(check_gfm_tables(md))
        errors.extend(check_prose_hygiene(md))
    errors.extend(check_json_artifacts())
    errors.extend(check_svgs())
    errors.extend(check_python_scripts())
    if errors:
        print("VERIFY FAILED:")
        for e in errors:
            print("  -", e)
        return 1
    n_json = len(list((ROOT / "results").glob("*.json")))
    n_svg = len(list((ROOT / "assets").glob("*.svg")))
    n_py = sum(len(list((ROOT / d).glob("*.py"))) for d in ("probes", "scripts", "tools", "tests") if (ROOT / d).exists())
    print(f"VERIFY OK: {len(md_files)} markdown docs, {n_json} JSON artifacts, {n_svg} SVGs, and {n_py} Python files passed all checks.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
