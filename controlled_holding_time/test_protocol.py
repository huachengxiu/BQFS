"""Pure protocol/integrity checks. No training or policy evaluation is run."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from run_experiments import (
    Config, SCHEMES, can_skip, describe_distributions, distribution, evaluation_indices,
)


class ProtocolTests(unittest.TestCase):
    def test_all_distributions_have_equal_mean_and_feasible_ticks(self):
        for scheme in SCHEMES:
            with self.subTest(scheme=scheme):
                ticks, probability = distribution(scheme)
                self.assertTrue(np.all(ticks > 0))
                self.assertEqual(len(np.unique(ticks)), len(ticks))
                self.assertTrue(np.all(probability > 0))
                self.assertAlmostEqual(float(probability.sum()), 1.0, places=14)
                self.assertAlmostEqual(float(ticks @ probability), 5.0, places=13)
        descriptions = describe_distributions(0.1)
        self.assertAlmostEqual(descriptions["short_time_dominant"]["probability_at_or_below_0.2_dt"], 0.8)
        self.assertAlmostEqual(descriptions["rare_long"]["max"], 0.66)

    def test_final_evaluation_is_always_included(self):
        for checkpoints in (2, 3, 11, 101):
            cfg = Config(checkpoints=checkpoints)
            indices = evaluation_indices(cfg)
            self.assertEqual(indices[-1], checkpoints - 1)
            self.assertTrue(np.all(np.diff(indices) > 0))
            self.assertLessEqual(len(indices), cfg.eval_snapshots)
            self.assertGreaterEqual(indices[0], np.ceil(0.8 * (checkpoints - 1)))

    def test_invalid_scientific_config_is_rejected(self):
        for settings in ({"dt": 0}, {"sigma_q_floor": 0}, {"total_time": float("nan")},
                         {"ema_decay": 1}, {"beta": 2}, {"checkpoints": 1}):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                Config(**settings).validate()

    def test_resume_rejects_config_mismatch_and_incomplete_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "run.json").write_text(json.dumps({"status": "completed", "config_hash": "abc"}))
            self.assertFalse(can_skip(path, "abc"))
            with self.assertRaises(ValueError):
                can_skip(path, "different")
            np.savez(path / "trace.npz", valid=np.asarray([True]))
            np.savez(path / "evaluation.npz", rewards=np.asarray([float("nan")]))
            self.assertFalse(can_skip(path, "abc"))
            np.savez(path / "evaluation.npz", rewards=np.asarray([1.0]))
            self.assertTrue(can_skip(path, "abc"))


if __name__ == "__main__":
    unittest.main()
