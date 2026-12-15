"""Reporting tests use explicit artificial fixtures, never training results."""
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from run_experiments import Config, run_job
from summarize import summarize_output, _record


def artificial_completed_run(root, algorithm, seed, reward):
    """Three arbitrary fixture checkpoints; these are not measured results."""
    path = root / "runs" / "uniform" / algorithm / f"seed_{seed}"
    path.mkdir(parents=True)
    record = {
        "scheme": "uniform", "algorithm": algorithm, "seed": seed,
        "status": "completed", "config_hash": "fixture", "steps": 4,
        "physical_time": 10.0,
        "diagnostics": {"floor_active_steps": 1, "critic_updates": 4,
                        "critic_grad_clipped_updates": 2, "actor_updates": 4,
                        "actor_grad_clipped_updates": 1},
    }
    (path / "run.json").write_text(json.dumps(record), encoding="utf-8")
    np.savez(path / "trace.npz", checkpoint_times=[0., 5., 10.], actual_times=[0., 5., 10.],
             average_reward=[np.nan, reward, reward], legacy_average_reward=[np.nan, reward, reward],
             q_mse=[2., 1., 0.], gradient_mse=[1., .5, 0.], valid=[True, True, True])
    np.savez(path / "evaluation.npz", checkpoint_indices=[1, 2], schemes=["matched", "uniform"],
             rewards=np.full((2, 2, 2), reward), episode_times=np.ones((2, 2, 2)),
             episode_steps=np.ones((2, 2, 2)))
    return path


class ReportingTests(unittest.TestCase):
    def test_missing_failed_and_seed_level_aggregation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest = {"schemes": ["uniform"], "algorithms": ["BQFS", "QFS"],
                        "seeds": [0, 1, 2], "config_hash": "fixture",
                        "config": {"eval_tail_fraction": .2}}
            (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            artificial_completed_run(root, "BQFS", 0, 2.)
            artificial_completed_run(root, "BQFS", 1, 4.)
            artificial_completed_run(root, "QFS", 0, 1.)
            failed = root / "runs" / "uniform" / "QFS" / "seed_1"
            failed.mkdir(parents=True)
            (failed / "run.json").write_text(json.dumps({
                "scheme": "uniform", "algorithm": "QFS", "seed": 1,
                "config_hash": "fixture", "status": "failed", "failure": "artificial fixture failure",
            }), encoding="utf-8")
            # This renders only artificial fixture charts in a temporary directory.
            summarize_output(root)
            report = json.loads((root / "reports" / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(report["planned_runs"], 6)
            self.assertEqual(report["eligible_runs"], 3)
            self.assertEqual(report["failed_runs"], 1)
            self.assertEqual(report["missing_runs"], 2)
            bqfs = next(g for g in report["groups"] if g["algorithm"] == "BQFS")
            qfs = next(g for g in report["groups"] if g["algorithm"] == "QFS")
            self.assertEqual(bqfs["final_matched_reward_n"], 2)  # not 4 evaluation episodes
            self.assertEqual(bqfs["final_matched_reward_mean"], 3.)
            self.assertAlmostEqual(bqfs["final_matched_reward_std"], np.sqrt(2.))
            self.assertIsNone(qfs["final_matched_reward_std"])
            paired = next(g for g in report["paired_groups"] if g["metric"] == "final_matched_reward")
            self.assertEqual(paired["n"], 1)
            self.assertEqual(paired["mean"], 1.)
            record = next(r for r in report["runs"] if r["algorithm"] == "BQFS" and r["seed"] == 0)
            self.assertEqual(record["diagnostics_floor_active_steps_fraction"], .25)
            self.assertEqual(record["diagnostics_critic_grad_clipped_updates_fraction"], .5)
            with (root / "reports" / "curve_summary.csv").open(encoding="utf-8-sig", newline="") as f:
                curves = list(csv.DictReader(f))
            q_initial = next(r for r in curves if r["metric"] == "q_mse" and
                             r["algorithm"] == "BQFS" and float(r["requested_time"]) == 0.)
            self.assertEqual(int(q_initial["n"]), 2)
            self.assertEqual(float(q_initial["mean"]), 2.)
            for stem in ("final_metrics", "training_curves"):
                for suffix in (".png", ".pdf"):
                    self.assertGreater((root / "reports" / (stem + suffix)).stat().st_size, 100)

    def test_incomplete_evaluation_cannot_become_eligible(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            directory = artificial_completed_run(root, "BQFS", 0, 1.)
            (directory / "evaluation.npz").unlink()
            record = _record(directory, "uniform", "BQFS", 0, "fixture", .2)
            self.assertFalse(record["eligible"])
            self.assertEqual(record["summary_status"], "incomplete")
            self.assertEqual(record["final_q_mse"], 0.)

    def test_training_failure_persists_partial_files(self):
        # train is mocked: this exercises only result persistence, not learning.
        with tempfile.TemporaryDirectory() as temp:
            with patch("run_experiments.train", side_effect=FloatingPointError("fixture overflow")):
                result = run_job({"config": Config().__dict__, "scheme": "uniform", "algorithm": "BQFS",
                                  "seed": 0, "config_hash": "fixture", "directory": temp})
            self.assertEqual(result["status"], "failed")
            self.assertEqual(result["failure_stage"], "training")
            self.assertTrue((Path(temp) / "trace.npz").is_file())
            self.assertTrue((Path(temp) / "evaluation.npz").is_file())
            self.assertIn("fixture overflow", json.loads((Path(temp) / "run.json").read_text())["failure"])


if __name__ == "__main__":
    unittest.main()
