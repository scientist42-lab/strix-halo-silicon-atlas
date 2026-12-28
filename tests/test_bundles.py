"""Positive and negative controls for standardized, extensible atlas_bundle_v1 artifacts."""
from __future__ import annotations

import copy
import csv
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import atlas_bundle as ab  # noqa: E402


class BundleTests(unittest.TestCase):
    def _load_baseline(self) -> dict:
        path = ROOT / "submissions" / "baseline_bios107_rocm102.json"
        return json.loads(path.read_text(encoding="utf-8"))

    def test_baseline_submission_validates_strictly_with_sha256_refs(self):
        bundle = self._load_baseline()
        errs = ab.validate_bundle(bundle, repo_root=ROOT, check_hashes=True, strict_controls=True)
        self.assertEqual(errs, [])
        self.assertEqual(bundle["schema_version"], ab.SCHEMA_VERSION)
        self.assertEqual(len(bundle["probes"]), 10)
        self.assertTrue(bundle["provenance"]["pmu_availability"]["amd_df"])
        self.assertEqual(bundle["provenance"]["ttm_pages_limit"], 32505856)

    def test_forward_extensible_unknown_future_probe_and_comparison(self):
        baseline = self._load_baseline()
        # Simulate a second Strix Halo board with both an existing probe and two brand-new
        # future probes (XDNA 2 NPU MALL sharing + Curve Optimizer SVI3 rails) not in PROBE_REGISTRY.
        second_df_raw = json.loads((ROOT / "results" / "df_mall_direct_counters.json").read_text(encoding="utf-8"))
        second_df_raw["cliff_sweep"][1]["kernel_gbs"] = 910.0  # lower PPT board bandwidth
        second_df_raw["cliff_sweep"][1]["mall_hit_pct"] = 98.50  # invariant matches within tolerance

        future_npu_raw = {
            "schema_version": "strix_xdna2_mall_v1",
            "verdict": "SHARED_MALL",
            "metrics": [
                {"name": "npu.mall_hit_16mib", "value": 92.4, "unit": "pct", "kind": "invariant"},
                {"name": "npu.read_bw_16mib", "value": 188.5, "unit": "GB/s", "kind": "board_dependent"},
            ],
            "controls": [
                {"name": "accel0_present", "passed": True},
                {"name": "npu_128mib_miss_control", "passed": True},
            ],
        }
        future_co_raw = {
            "schema_version": "strix_co_rails_v1",
            "atlas_metrics": [
                {"name": "co.safe_gfx_offset_counts", "value": -15, "unit": "count", "kind": "board_dependent"},
                {"name": "co.sdc_bit_diffs", "value": 0, "unit": "count", "kind": "invariant"},
            ],
            "atlas_controls": [
                {"name": "zero_mce_in_dmesg", "passed": True},
            ],
        }

        second_bundle = ab.build_bundle(
            bundle_id="framework_desktop_bios109_rocm102",
            provenance={
                "schema_version": "strix_provenance_v1",
                "timestamp_utc": "2026-12-28T12:00:00Z",
                "board_product": "Framework Desktop",
                "bios_version": "1.09",
                "rocm_version": "10.2",
                "kernel_release": "6.14.0-generic",
                "ppt_limit_w": 95.0,
                "vmswap_kb_pre": 0,
                "vmswap_kb_post": 0,
            },
            probes={
                "df_mall_counters": ab.build_probe_entry(probe_id="df_mall_counters", raw=second_df_raw),
                "xdna2_mall_contention": ab.build_probe_entry(probe_id="xdna2_mall_contention", raw=future_npu_raw),
                "co_rails_sdc": ab.build_probe_entry(probe_id="co_rails_sdc", raw=future_co_raw),
            },
            extensions={"custom_collector_tag": "second-board-pilot"},
        )
        self.assertEqual(ab.validate_bundle(second_bundle, repo_root=ROOT, check_hashes=True, strict_controls=True), [])

        md = ab.render_comparison_markdown([baseline, second_bundle])
        self.assertIn("MATCH (-0.28)", md)
        self.assertIn("`xdna2_mall_contention`", md)
        self.assertIn("`npu.mall_hit_16mib`", md)
        self.assertIn("`co.safe_gfx_offset_counts`", md)

        csv_text = ab.render_tidy_csv([baseline, second_bundle])
        rows = list(csv.DictReader(io.StringIO(csv_text)))
        npu_rows = [r for r in rows if r["probe_id"] == "xdna2_mall_contention"]
        self.assertEqual(len(npu_rows), 2)

        jsonl_lines = [json.loads(line) for line in ab.render_tidy_jsonl([second_bundle]).splitlines()]
        self.assertTrue(any(r["metric"] == "co.sdc_bit_diffs" and r["value"] == 0 for r in jsonl_lines))

    def test_invariant_divergence_flagged_as_diff(self):
        baseline = self._load_baseline()
        diverged = copy.deepcopy(baseline)
        diverged["bundle_id"] = "diverged_board"
        for m in diverged["probes"]["df_mall_counters"]["metrics"]:
            if m["name"] == "mall.hit_rate_16mib":
                m["value"] = 50.0
        md = ab.render_comparison_markdown([baseline, diverged], kind_filter="invariant")
        self.assertIn("DIFF (-48.78)", md)

    def test_negative_controls_reject_tampered_hash_bad_numbers_and_privacy_leaks(self):
        baseline = self._load_baseline()

        # 1. Tampered raw_sha256 rejected
        bad_hash = copy.deepcopy(baseline)
        bad_hash["probes"]["df_mall_counters"]["raw_sha256"] = "0" * 64
        errs = ab.validate_bundle(bad_hash, repo_root=ROOT, check_hashes=True)
        self.assertTrue(any("disagrees" in e for e in errs))

        # 2. Path traversal in raw_ref rejected
        bad_ref = copy.deepcopy(baseline)
        bad_ref["probes"]["df_mall_counters"]["raw_ref"] = "../../etc/passwd"
        errs = ab.validate_bundle(bad_ref, repo_root=ROOT, check_hashes=True)
        self.assertTrue(any("escapes repository root" in e for e in errs))

        # 3. Non-finite and boolean values rejected
        for bad_val in (float("nan"), float("inf"), True):
            bad_num = copy.deepcopy(baseline)
            bad_num["probes"]["df_mall_counters"]["metrics"][0]["value"] = bad_val
            errs = ab.validate_bundle(bad_num, repo_root=ROOT, check_hashes=False)
            self.assertTrue(any("finite number" in e for e in errs), f"Expected failure for {bad_val!r}")

        # 4. Duplicate metric name rejected
        dup_m = copy.deepcopy(baseline)
        dup_m["probes"]["df_mall_counters"]["metrics"].append(
            copy.deepcopy(dup_m["probes"]["df_mall_counters"]["metrics"][0])
        )
        errs = ab.validate_bundle(dup_m, repo_root=ROOT, check_hashes=False)
        self.assertTrue(any("duplicate metric name" in e for e in errs))

        # 5. Unsanitized home path & disk UUID rejected, and sanitize_value fixes them
        leaked_path = "/" + "home" + "/alice/models/weights.gguf"
        leaked_uuid = "root=UUID=12345678-9abc-def0-1234-56789abcdef0"
        leaked = copy.deepcopy(baseline)
        leaked["notes"] = f"model={leaked_path} {leaked_uuid}"
        errs = ab.validate_bundle(leaked, repo_root=ROOT, check_hashes=False)
        self.assertTrue(any("home path" in e for e in errs))
        self.assertTrue(any("disk UUID" in e for e in errs))

        cleaned = ab.sanitize_value(leaked)
        self.assertEqual(ab.validate_bundle(cleaned, repo_root=ROOT, check_hashes=False), [])

        # 6. Failed control passes non-strict (honest board report) but fails strict_controls
        failed_ctrl = copy.deepcopy(baseline)
        failed_ctrl["probes"]["df_mall_counters"]["controls"][0]["passed"] = False
        self.assertEqual(ab.validate_bundle(failed_ctrl, repo_root=ROOT, check_hashes=False, strict_controls=False), [])
        strict_errs = ab.validate_bundle(failed_ctrl, repo_root=ROOT, check_hashes=False, strict_controls=True)
        self.assertTrue(any("failed" in e for e in strict_errs))

    def test_collect_bundle_cli_runs_custom_extra_probe_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            mock_probe = tmp_path / "probe_custom_npu.py"
            mock_probe.write_text(
                "import json, os\n"
                "from pathlib import Path\n"
                "out = Path(os.environ['ATLAS_OUT_DIR']) / 'custom_npu.json'\n"
                "out.write_text(json.dumps({\n"
                "  'metrics': [{'name': 'npu.bw_16mib', 'value': 195.25, 'unit': 'GB/s', 'kind': 'board_dependent'}],\n"
                "  'controls': [{'name': 'npu_alive', 'passed': True}],\n"
                "}))\n",
                encoding="utf-8",
            )
            out_bundle = tmp_path / "custom_bundle.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    str(ROOT / "tools" / "collect_bundle.py"),
                    "--probes",
                    "none",
                    "--extra-probe",
                    f"custom_npu={mock_probe}:custom_npu.json",
                    "--no-external-prov",
                    "--bundle-id",
                    "mock_npu_test_bundle",
                    "--board-label",
                    "Test Board",
                    "--out",
                    str(out_bundle),
                ],
                cwd=ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            bundle = json.loads(out_bundle.read_text(encoding="utf-8"))
            self.assertEqual(ab.validate_bundle(bundle, repo_root=ROOT, check_hashes=True, strict_controls=True), [])
            self.assertEqual(bundle["probes"]["custom_npu"]["metrics"][0]["value"], 195.25)


if __name__ == "__main__":
    unittest.main()
