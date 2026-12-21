"""Unified entry point: python -m benchmarks.train --algo bqfs."""

import argparse
from importlib import import_module
import json
from pathlib import Path

from algorithms.registry import ALGORITHMS, get_algorithm


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algo", "--algos", default="bqfs", help="One algorithm or a comma-separated list; use --list-algorithms.")
    parser.add_argument("--list-algorithms", action="store_true")
    parser.add_argument("--env-id", "--env_id", default="cheetah-run")
    parser.add_argument("--mode", default="top")
    parser.add_argument("--eval-mode", "--eval_mode")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--total-timesteps", "--total_timesteps", type=int)
    parser.add_argument("--n-envs", type=int)
    parser.add_argument("--n-eval-episodes", "--n_eval_episodes", type=int, default=10)
    parser.add_argument("--hyperparams-dir", "--hyperparams_dir", default=str(Path(__file__).resolve().parent / "hyperparams"))
    parser.add_argument("--log-root", "--log_root", default="outputs/logs")
    parser.add_argument("--save-root", "--save_root", default="outputs/models")
    parser.add_argument("--desc", default="")
    parser.add_argument("--train-data", help="Trading training NPZ path.")
    parser.add_argument("--eval-data", help="Trading evaluation NPZ path.")
    parser.add_argument("--eval-range", "--eval_range", default="Q3_2025")
    parser.add_argument("--increment-modeling", "--increment_modeling", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Use small networks and short episodes; exercises updates, evaluation and saving.")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.list_algorithms:
        for spec in ALGORITHMS.values():
            print(f"{spec.name:12} backend={spec.backend:6} time={spec.time_formulation}")
        return
    from runners.config import load_config
    names = [name.strip().lower() for name in args.algo.split(",") if name.strip()]
    if not names:
        raise ValueError("Specify at least one algorithm.")
    # Validate every requested configuration before starting a batch.
    configs = [load_config(args, name) for name in names]
    for config in configs:
        backend = get_algorithm(config.algo).backend
        print(f"Training {config.algo} with {backend} on {config.env_id}, seed={config.seed}", flush=True)
        result = import_module(f"runners.{backend}").run(config)
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
