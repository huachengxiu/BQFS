"""Integration tests use actual optimizers and DMC physics for all eight algorithms."""

import contextlib
import csv
from importlib import import_module
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from algorithms.registry import ALGORITHMS, get_algorithm
from benchmarks.train import parse_args
from benchmarks.evaluate import evaluate
from common.logger import CSVOutputFormat
from runners.config import load_config
from runners.envs import make_native_env, make_sb3_env


class TestTraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def test_qsm_is_discrete_but_uses_native_backend(self):
        self.assertEqual(get_algorithm("qsm").backend, "native")
        self.assertEqual(get_algorithm("qsm").time_formulation, "discrete")
        self.assertEqual(set(ALGORITHMS), {"bqfs", "qfs", "q_learning", "cppo", "qsm", "ppo", "sac", "td3"})

    def test_every_csv_configuration_is_supported(self):
        for name in ALGORITHMS:
            args = parse_args(["--algo", name, "--device", "cpu"])
            with (Path(args.hyperparams_dir) / f"{name}.csv").open() as f:
                rows = list(csv.DictReader(f))
            for row in rows:
                with self.subTest(algo=name, env=row["env_id"], mode=row["mode"]):
                    args.env_id, args.mode = row["env_id"], row["mode"]
                    config = load_config(args, name)
                    self.assertGreater(config.total_timesteps, 0)
                    if name == "cppo":
                        self.assertIsInstance(config.algo_kwargs["do_clip_ratio"], bool)
                    if name == "sac":
                        self.assertIn("log_std_init", config.model_kwargs)

    def test_all_algorithms_update_evaluate_save_and_reload(self):
        for name, spec in ALGORITHMS.items():
            with self.subTest(algo=name), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                args = parse_args(["--algo", name, "--smoke", "--device", "cpu", "--n-envs", "2",
                                   "--log-root", str(root / "logs"), "--save-root", str(root / "models")])
                config = load_config(args, name)
                with contextlib.redirect_stdout(io.StringIO()):
                    result = import_module(f"runners.{spec.backend}").run(config)
                self.assertEqual(result["timesteps"], 32)
                log_dir, save_dir = Path(result["log_dir"]), Path(result["save_dir"])
                suffix = "pth" if spec.backend == "native" else "zip"
                self.assertTrue((save_dir / f"final_model.{suffix}").exists())
                self.assertTrue((save_dir / "best_model" / f"best_model.{suffix}").exists())
                for step in (16, 32):
                    self.assertTrue((save_dir / f"{name}_{step}_steps.{suffix}").exists())
                # The native historical format uses object arrays for episode records.
                with np.load(log_dir / "eval/evaluations.npz", allow_pickle=True) as records:
                    np.testing.assert_array_equal(records["timesteps"], [16, 32])
                    self.assertTrue(np.isfinite(np.asarray(records["results"], dtype=float)).all())
                with (log_dir / "progress.csv").open() as f:
                    rows = list(csv.DictReader(f))
                losses = [float(value) for row in rows for key, value in row.items()
                          if key.startswith("train/") and "loss" in key and value]
                self.assertTrue(losses, "Optimizer losses must be logged after learning starts")
                self.assertTrue(np.isfinite(losses).all())
                metadata = json.loads((save_dir / "run.json").read_text())
                self.assertEqual(metadata["backend"], spec.backend)
                inference = evaluate(save_dir, episodes=2, device="cpu")
                self.assertTrue(np.isfinite(inference["mean_reward"]))
                self.assertEqual(inference["episode_lengths"], [4, 4])

    def test_seed_controls_network_initialization(self):
        args = parse_args(["--algo", "bqfs", "--smoke", "--device", "cpu", "--seed", "73"])
        config = load_config(args, "bqfs")
        spec = get_algorithm("bqfs")
        parameters = []
        for _ in range(2):
            env = make_native_env(config.env_id, config.train_env, config.seed, config.train_data)
            try:
                model = spec.resolve_algorithm()(env, model=spec.resolve_model(), model_kwargs=dict(config.model_kwargs),
                                                 seed=config.seed, device="cpu", **config.algo_kwargs)
                parameters.append(torch.cat([p.detach().flatten() for p in model.model.parameters]))
            finally:
                env.close()
        torch.testing.assert_close(*parameters, rtol=0, atol=0)

    def test_replay_preserves_autoreset_observations(self):
        args = parse_args(["--algo", "qsm", "--smoke", "--device", "cpu", "--n-envs", "2"])
        config = load_config(args, "qsm")
        spec = get_algorithm("qsm")
        env = make_native_env(config.env_id, config.train_env, config.seed, config.train_data)
        try:
            algorithm = spec.resolve_algorithm()(env, model=spec.resolve_model(), model_kwargs=config.model_kwargs,
                                                seed=0, device="cpu", **config.algo_kwargs)
            env.reset()
            actions = np.zeros((2, *env.action_space.shape))
            for _ in range(4):
                obs, times, _, rewards, next_obs, next_times, terminated, truncated, infos = env.step_dt(actions)
            before_obs, before_times = next_obs.copy(), next_times.copy()
            algorithm._store_transition(obs, actions, rewards, np.logical_or(terminated, truncated),
                                        next_obs, times, next_times, infos)
            np.testing.assert_array_equal(next_obs, before_obs)
            np.testing.assert_array_equal(next_times, before_times)
            batch = algorithm.replay_buffer.sample(8)
            self.assertTrue(torch.all(batch.dt > 0))
        finally:
            env.close()

    def test_csv_keeps_fields_added_after_first_log(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "progress.csv"
            writer = CSVOutputFormat(str(path))
            writer.write({"eval/mean_reward": 1.0}, 1)
            writer.write({"train/loss": 0.5}, 2)
            writer.close()
            with path.open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(rows[0]["eval/mean_reward"], "1.0")
            self.assertEqual(rows[1]["train/loss"], "0.5")

    def test_sb3_slots_have_independent_seeds_and_one_monitor(self):
        from stable_baselines3.common.monitor import Monitor
        with tempfile.TemporaryDirectory() as temp:
            env = make_sb3_env("cheetah-run", {"dt": 0.01, "n_envs": 2, "max_steps": 4}, 17, None, Path(temp))
            try:
                obs = env.reset()
                self.assertFalse(np.array_equal(obs[0], obs[1]))
                self.assertIsInstance(env.envs[0], Monitor)
                self.assertNotIsInstance(env.envs[0].env, Monitor)
            finally:
                env.close()


if __name__ == "__main__":
    unittest.main()
