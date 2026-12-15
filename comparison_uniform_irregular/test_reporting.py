"""Tests use small synthetic arrays only; they do not run training."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from report_results import ALGORITHMS, STEM, final_statistics, main


class ReportingTests(unittest.TestCase):
    def test_sample_sd_is_not_population_variance_or_population_sd(self):
        curves = np.array([[0.0, 1.0], [0.0, 3.0], [0.0, 5.0]])
        result = final_statistics(curves)
        self.assertEqual(result["mean"], 3.0)
        self.assertEqual(result["sample_sd"], 2.0)
        self.assertAlmostEqual(result["population_variance"], 8.0 / 3.0)
        self.assertNotAlmostEqual(result["sample_sd"], curves[:, -1].std(ddof=0))
        self.assertNotAlmostEqual(result["sample_sd"], result["population_variance"])

    def test_single_seed_sd_is_unavailable_and_json_is_finite(self):
        result = final_statistics(np.array([[0.0, 0.25]]))
        self.assertIsNone(result["sample_sd"])
        self.assertEqual(result["mean"], 0.25)
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False))["sample_sd"], None)

    def test_reporting_reads_outputs_without_changing_them(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            arrays = {"eval_times": np.array([0.0, 1.0])}
            summaries = {"uniform": {}}
            for algorithm in ALGORITHMS:
                values = np.array([[0.0, 0.25]])
                arrays[f"uniform_{algorithm}"] = values
                summaries["uniform"][algorithm] = {"mean_final_average_reward": 0.25}
            np.savez_compressed(root / f"{STEM}.npz", **arrays)
            (root / f"{STEM}_summary.json").write_text(
                json.dumps({"config": {"n_seeds": 1}, "summaries": summaries}), encoding="utf-8")
            paths = [root / f"{STEM}.npz", root / f"{STEM}_summary.json"]
            before = [hashlib.sha256(path.read_bytes()).hexdigest() for path in paths]
            main(["--input-dir", str(root), "--no-plot"])
            after = [hashlib.sha256(path.read_bytes()).hexdigest() for path in paths]
            self.assertEqual(before, after)
            report = json.loads((root / "paper_report/final_results_sample_sd.json").read_text(encoding="utf-8"))
            self.assertIsNone(report["groups"]["uniform"]["BQFS"]["sample_sd"])
            self.assertTrue((root / "paper_report/final_results_sample_sd.csv").exists())

    def test_nonfinite_or_wrong_shape_is_rejected(self):
        for values in (np.array([1.0, 2.0]), np.empty((0, 2)), np.array([[0.0, np.nan]])):
            with self.subTest(values=values), self.assertRaises(ValueError):
                final_statistics(values)


if __name__ == "__main__":
    unittest.main()
