"""Controls for the common project check."""
from __future__ import annotations

import importlib.util
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
MOD_PATH = ROOT / "tools" / "check_project.py"
spec = importlib.util.spec_from_file_location("check_project", MOD_PATH)
project = importlib.util.module_from_spec(spec)
spec.loader.exec_module(project)


class ProjectTests(unittest.TestCase):
    def test_links_relative_to_each_guide(self):
        source = "[local](findings.md#1) [up](../results/a.json) [site](https://example.org) [here](#top)"
        tracked = {"docs/findings.md", "results/a.json"}
        self.assertEqual(list(project.missing_links("docs/a.md", source, tracked)), [])

    def test_wrong_directory_is_caught_even_if_basename_exists(self):
        errors = list(project.missing_links("docs/a.md", "[bad](verify_repo.py)", {"scripts/verify_repo.py"}))
        self.assertEqual(errors, ["docs/a.md links to missing file docs/verify_repo.py"])

    def test_fenced_code_blocks_are_ignored(self):
        source = "```markdown\n[example](missing.md)\n```\n"
        self.assertEqual(list(project.missing_links("README.md", source, set())), [])

    def test_child_failure_stops_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in project.GUIDES:
                target = root / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text("# Guide\n", encoding="utf-8")
            listing = "\0".join(project.GUIDES).encode("utf-8")
            with patch.object(subprocess, "check_output", return_value=listing), \
                 patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 7)) as child:
                self.assertEqual(project.run(root), 7)
                child.assert_called_once()


if __name__ == "__main__":
    unittest.main()
