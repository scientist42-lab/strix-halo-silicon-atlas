"""Positive and negative controls for published Strix Halo measurement tables."""
from __future__ import annotations

import copy
import importlib.util
import json
import struct
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MOD_PATH = ROOT / "tools" / "check_measurements.py"
spec = importlib.util.spec_from_file_location("check_measurements", MOD_PATH)
meas = importlib.util.module_from_spec(spec)
spec.loader.exec_module(meas)


class MeasurementTests(unittest.TestCase):
    def test_published_tables_match_archived_json(self):
        note = meas.FINDINGS.read_text(encoding="utf-8")
        tables = meas.all_tables()
        self.assertEqual(len(tables), 15)
        for name, tbl in tables.items():
            self.assertEqual(
                note.count("\n\n" + tbl + "\n\n"),
                1,
                f"Table '{name}' missing or duplicated in docs/findings.md",
            )

    def test_mall_hit_rate_positive_and_negative_controls(self):
        self.assertAlmostEqual(meas.mall_hit_rate(892.85, 10.86, 98.78), 98.78, places=2)
        self.assertAlmostEqual(meas.mall_hit_rate(216.76, 215.69, 0.49), 0.49, places=2)
        with self.assertRaisesRegex(ValueError, "disagrees"):
            meas.mall_hit_rate(892.85, 10.86, 50.0)
        with self.assertRaises(ValueError):
            meas.mall_hit_rate(100.0, 200.0, 0.0)
        for bad in (0.0, -5.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                meas.mall_hit_rate(bad, 1.0, 99.0)

    def test_retention_detects_swapped_baselines(self):
        self.assertAlmostEqual(meas.retention_pct(697.25, 732.63, 216.65, 93.1), 93.1, delta=0.1)
        with self.assertRaisesRegex(ValueError, "must exceed"):
            meas.retention_pct(500.0, 216.65, 732.63, 50.0)
        with self.assertRaisesRegex(ValueError, "disagrees"):
            meas.retention_pct(216.65, 732.63, 216.65, 93.1)

    def test_allocator_check_rejects_unverified_thp(self):
        mt = json.loads((ROOT / "results" / "mall_bypass_and_gpu_tlb.json").read_text(encoding="utf-8"))
        broken = copy.deepcopy(mt)
        for a in broken["e2b_allocators"]:
            if a["name"] == "mmap_2M_THP_reg_2G":
                a["anon_huge_mb"] = 0.0
                a["thp_verified"] = False
        with self.assertRaisesRegex(ValueError, "2048.0 MiB"):
            meas.table_allocators(broken)

    def test_uma_crossover_rejects_flipped_winner_and_invalid_times(self):
        uma = json.loads((ROOT / "results" / "uma_coherence_and_special_pmus.json").read_text(encoding="utf-8"))
        broken = copy.deepcopy(uma)
        broken["e5b_cpu_gpu_crossover"][4]["winner_cold_vs_async"] = "GPU"
        with self.assertRaisesRegex(ValueError, "Cold winner mismatch"):
            meas.table_uma_crossover(broken)
        for bad in (0.0, -1.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                meas.speedup_ratio(1.0, bad)

    def test_gpu_metrics_v3_0_struct_is_264_bytes(self):
        self.assertEqual(struct.calcsize(meas.GPU_METRICS_V3_0_FMT), 264)

    def test_dlc_flush_control_rejects_above_wire_ceiling(self):
        mt = json.loads((ROOT / "results" / "mall_bypass_and_gpu_tlb.json").read_text(encoding="utf-8"))
        broken = copy.deepcopy(mt)
        for r in broken["e1_flush_control_and_dlc_hit_policy"]["rows"]:
            if r["case"] == "clean_flush_128m_nt":
                r["bw_med_gbs"] = 270.0
        with self.assertRaisesRegex(ValueError, "256.0 GB/s"):
            meas.table_dlc_hit_control(broken)

    def test_gtt_coherence_rejects_broken_noncoherent_control(self):
        gtt = json.loads((ROOT / "results" / "gtt_coherence_gap.json").read_text(encoding="utf-8"))
        broken = copy.deepcopy(gtt)
        for a in broken["allocators"]:
            if a["name"] == "hipHostMalloc_NonCoherent":
                a["pmc_2048m"]["gl2_hit_pct"] = 0.0
        with self.assertRaisesRegex(ValueError, "restore GL2 caching"):
            meas.table_gtt_coherence(broken)

    def test_tiled_gemm_rejects_missing_negative_control_or_nonzero_err(self):
        tg = json.loads((ROOT / "results" / "tiled_gemm_crossover.json").read_text(encoding="utf-8"))
        b1 = copy.deepcopy(tg)
        b1["verification"][0]["max_abs_err"] = 1.0
        with self.assertRaisesRegex(ValueError, "Exact INT8"):
            meas.table_tiled_gemm(b1)
        b2 = copy.deepcopy(tg)
        for v in b2["verification"]:
            if v["name"] == "neg_control_corrupt_1_weight":
                v["max_abs_err"] = 0.0
        with self.assertRaisesRegex(ValueError, "Negative control"):
            meas.table_tiled_gemm(b2)

    def test_dpm_abba_rejects_reordered_arms_unsettled_idle_or_wrong_tok_per_j(self):
        dpm = json.loads((ROOT / "results" / "dpm_abba_sweep.json").read_text(encoding="utf-8"))
        b1 = copy.deepcopy(dpm)
        b1["order"] = ["A1", "A2", "B1", "B2"]
        with self.assertRaisesRegex(ValueError, "AB/BA order"):
            meas.table_dpm_abba(b1)
        b2 = copy.deepcopy(dpm)
        b2["llm_workloads"][0]["tg_tok_per_j"] = 9.999
        with self.assertRaisesRegex(ValueError, "tok/J mismatch"):
            meas.table_dpm_abba(b2)
        b3 = copy.deepcopy(dpm)
        b3["idle_samples"][1]["gfx_act_pct"] = 18.0
        with self.assertRaisesRegex(ValueError, "Unsettled idle"):
            meas.table_dpm_abba(b3)

    def test_coherence_escape_rejects_broken_escape_or_coherent_arms(self):
        coh = json.loads((ROOT / "results" / "coherence_escape_and_slc_refetch.json").read_text(encoding="utf-8"))
        b1 = copy.deepcopy(coh)
        for r in b1["exp_a_coherence_escape_512kib"]:
            if r["name"] == "hipHostRegister_ReadOnly":
                r["gl2_hit_pct"] = 0.0
        with self.assertRaisesRegex(ValueError, "restore GL2 caching"):
            meas.table_coherence_escape(b1)
        b2 = copy.deepcopy(coh)
        for r in b2["exp_a_coherence_escape_512kib"]:
            if r["name"] == "hipHostRegister_Default":
                r["gl2_hit_pct"] = 95.0
        with self.assertRaisesRegex(ValueError, "bypass GL2"):
            meas.table_coherence_escape(b2)

    def test_slc_vs_dlc_rejects_checksum_mismatch_or_broken_gl2_isolation(self):
        coh = json.loads((ROOT / "results" / "coherence_escape_and_slc_refetch.json").read_text(encoding="utf-8"))
        b1 = copy.deepcopy(coh)
        for r in b1["exp_b_slc_vs_dlc_l0_gl2"]:
            if r["name"] == "gl2_halfline_dlc":
                r["xor_checksum"] = "deadbeef"
        with self.assertRaisesRegex(ValueError, "XOR checksum mismatch"):
            meas.table_slc_vs_dlc_l0_gl2(b1)
        b2 = copy.deepcopy(coh)
        for r in b2["exp_b_slc_vs_dlc_l0_gl2"]:
            if r["name"] == "gl2_halfline_nt":
                r["ea_amp_factor"] = 1.05
        with self.assertRaisesRegex(ValueError, "bypass GL2"):
            meas.table_slc_vs_dlc_l0_gl2(b2)
        b3 = copy.deepcopy(coh)
        for r in b3["exp_b_slc_vs_dlc_l0_gl2"]:
            if r["name"] == "gl2_halfline_dlc":
                r["hot_probe_gbs_med"] = 210.0
        with self.assertRaisesRegex(ValueError, "protect hot 16 MiB MALL"):
            meas.table_slc_vs_dlc_l0_gl2(b3)

    def test_counter_catalog_matches_raw_audit(self):
        audit = json.loads((ROOT / "results" / "pmu_rocm102_audit.json").read_text(encoding="utf-8"))
        cat = json.loads((ROOT / "results" / "pmu_255_catalog.json").read_text(encoding="utf-8"))
        self.assertEqual(cat["total_raw_counters"], 255)
        self.assertEqual(cat["base_sweep_live"], sum(v["live_count"] for v in audit["block_liveness"].values()))
        self.assertEqual(cat["verified_live_with_targeted"], 185)
        self.assertEqual(cat["zero_count"], 70)


if __name__ == "__main__":
    unittest.main()
