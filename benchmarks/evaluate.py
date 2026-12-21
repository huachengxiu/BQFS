"""Evaluate saved inference weights using the adjacent run.json configuration."""

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from algorithms.registry import get_algorithm
from common.utils import _normalize_activation_fn, set_seed
from runners.envs import make_native_env, make_sb3_env


def evaluate(run_dir, episodes=10, device="auto", checkpoint=None, seed=10000, eval_data=None):
    if episodes <= 0:
        raise ValueError("episodes must be positive")
    run_dir = Path(run_dir)
    metadata = json.loads((run_dir / "run.json").read_text())
    spec = get_algorithm(metadata["algo"])
    set_seed(seed)
    dataset = eval_data or metadata["eval_data"]
    with tempfile.TemporaryDirectory(prefix="bqfs-evaluation-") as temporary:
        if spec.backend == "native":
            from evaluations.evaluation_helpers import evaluate_policy_per_episode
            env = make_native_env(metadata["env_id"], metadata["eval_env"], seed, dataset)
            try:
                model_kwargs = dict(metadata["model_kwargs"])
                activation = model_kwargs.get("activation_fn")
                if activation:
                    model_kwargs["activation_fn"] = _normalize_activation_fn(activation.rsplit(".", 1)[-1])
                algorithm = spec.resolve_algorithm()(
                    env=env, model=spec.resolve_model(), model_kwargs=model_kwargs,
                    device=device, seed=seed, **metadata["algo_kwargs"],
                )
                algorithm.load(str(checkpoint or run_dir / "final_model.pth"))
                rewards, lengths = evaluate_policy_per_episode(algorithm.model, env, episodes, deterministic=True)
            finally:
                env.close()
        else:
            from stable_baselines3.common.evaluation import evaluate_policy
            env = make_sb3_env(metadata["env_id"], metadata["eval_env"], seed, dataset, Path(temporary))
            try:
                model = spec.resolve_algorithm().load(str(checkpoint or run_dir / "final_model.zip"), env=env, device=device)
                rewards, lengths = evaluate_policy(model, env, n_eval_episodes=episodes, deterministic=True, return_episode_rewards=True)
            finally:
                env.close()
    return {
        "algo": spec.name, "backend": spec.backend, "episodes": len(rewards),
        "mean_reward": float(np.mean(rewards)), "std_reward": float(np.std(rewards)),
        "episode_rewards": list(map(float, rewards)), "episode_lengths": list(map(int, lengths)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, help="Model directory containing run.json.")
    parser.add_argument("--checkpoint", help="Optional checkpoint path; default is final_model.")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=10000)
    parser.add_argument("--eval-data", help="Override the Trading NPZ path when moving a run to another machine.")
    args = parser.parse_args()
    print(json.dumps(evaluate(args.run_dir, args.episodes, args.device, args.checkpoint, args.seed, args.eval_data), indent=2))


if __name__ == "__main__":
    main()
