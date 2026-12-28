#!/usr/bin/env python3
"""Run the common offline checks from the repository root. See CONTRIBUTING.md."""
from __future__ import annotations

import argparse
from pathlib import Path
import posixpath
import re
import subprocess
import sys
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
GUIDES = (
    "README.md",
    "CONTRIBUTING.md",
    "REPRODUCE.md",
    "docs/background.md",
    "docs/findings.md",
    "docs/status.md",
    "docs/next.md",
    "docs/references.md",
    "docs/pmu-reference.md",
    "docs/counter-catalog.md",
    "docs/upstream-issues.md",
    "docs/bundle-schema.md",
)
LINK = re.compile(r"\[[^\]\n]*\]\(([^)\s]+)\)")


def missing_links(path: str, source: str, tracked: set[str]):
    """Check relative file links in Markdown guides. Skip URLs and same-page anchors."""
    in_code = False
    for line in source.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            continue
        for target in LINK.findall(line):
            url = urlsplit(target)
            if url.scheme or url.netloc or not url.path:
                continue
            dest = posixpath.normpath(posixpath.join(posixpath.dirname(path), unquote(url.path)))
            if dest not in tracked and not any(f.startswith(dest + "/") for f in tracked):
                yield f"{path} links to missing file {dest}"


def checks():
    yield ["tools/check_measurements.py"]
    yield ["tools/validate_bundle.py"]
    yield ["scripts/verify_repo.py"]
    yield ["-m", "unittest", "discover", "-s", "tests"]


def run(root: Path = ROOT) -> int:
    def git(*args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=root).decode("utf-8")

    tracked = set(f for f in git("ls-files", "-z").split("\0") if f)
    errors: list[str] = []
    for path in GUIDES:
        if path not in tracked:
            errors.append(f"{path} is missing from git index")
            continue
        errors.extend(missing_links(path, (root / path).read_text(encoding="utf-8"), tracked))
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    print(f"PASS relative links in {len(GUIDES)} guides", flush=True)
    for args in checks():
        print("+", sys.executable, "-I", *args, flush=True)
        status = subprocess.run([sys.executable, "-I", *args], cwd=root).returncode
        if status:
            return status
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    try:
        return run(ROOT)
    except (OSError, subprocess.CalledProcessError) as error:
        print(f"Project check could not run: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
