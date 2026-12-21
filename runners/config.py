"""Shared configuration and output layout for both training backends."""

from dataclasses import dataclass, asdict
import inspect
import json
from pathlib import Path

from algorithms.registry import get_algorithm
from common.utils import (
    build_save_path, load_native_hyperparams_from_table,
    load_sb3_hyperparams_from_table, normalize_eval_range, get_eval_episode_count,
)
from data.trading.config import GROUPS, TRAIN_NPZ, EVAL_NPZ


ROOT = Path(__file__).resolve().parents[1]


@dataclass
class RunConfig:
    algo: str
    env_id: str
    mode: str
    seed: int
    device: str
    total_timesteps: int
    train_env: dict
    eval_env: dict
    model_kwargs: dict
    algo_kwargs: dict
    log_kwargs: dict
    n_eval_episodes: int
    train_data: str
    eval_data: str
    log_root: str
    save_root: str
    desc: str = ""


def load_config(args, algo: str) -> RunConfig:
    spec = get_algorithm(algo)
    loader = load_native_hyperparams_from_table if spec.backend == "native" else load_sb3_hyperparams_from_table
    total, train, model, kwargs, logs = loader(algo, args.env_id, args.mode, args.hyperparams_dir)
    evaluation = dict(train)
    if args.eval_mode:
        _, evaluation, _, _, _ = loader(algo, args.env_id, args.eval_mode, args.hyperparams_dir)
    n_eval = args.n_eval_episodes
    if args.env_id.startswith("trading") and args.eval_range:
        evaluation["eval_range"] = normalize_eval_range(args.eval_range)
        evaluation["eval_cycle_tickers"] = True
        n_eval = get_eval_episode_count(evaluation["eval_range"]) * max(map(len, GROUPS.values()))
    if args.total_timesteps is not None:
        total = args.total_timesteps
    if args.n_envs is not None:
        train["n_envs"] = args.n_envs
    if args.increment_modeling:
        if spec.backend != "sb3":
            raise ValueError("--increment-modeling applies only to SB3 baselines.")
        train["return_reward_increment"] = True
    if args.smoke:
        total = 32 if args.total_timesteps is None else total
        n_eval = 2
        for env in (train, evaluation):
            env["max_steps"] = 4
            env["episode_duration"] = None
            env["time_sampling"] = "uniform"
        train["n_envs"] = args.n_envs or 1
        evaluation["n_envs"] = 1
        for key in model:
            if key.endswith("net_arch"):
                model[key] = [16, 16]
        kwargs["batch_size"] = 8
        if algo in {"ppo", "cppo"}:
            kwargs.update(n_steps=8, n_epochs=1)
        else:
            kwargs.update(buffer_size=64, learning_starts=0, train_freq=1, gradient_steps=1)
        logs.update(interval=8, eval_freq=16, save_freq=16)
    if total <= 0 or n_eval <= 0:
        raise ValueError("total_timesteps and n_eval_episodes must be positive.")
    if any(int(env.get("n_envs", 1)) <= 0 for env in (train, evaluation)):
        raise ValueError("n_envs must be positive.")
    if any(int(logs.get(key, 1)) <= 0 for key in ("interval", "eval_freq", "save_freq")):
        raise ValueError("Logging, evaluation and save intervals must be positive.")
    # Catch unused CSV settings even when legacy algorithms accept **kwargs.
    parameters = inspect.signature(spec.resolve_algorithm()).parameters
    unknown = set(kwargs) - set(parameters)
    if unknown:
        raise ValueError(f"Unsupported {algo} settings: {sorted(unknown)}")
    return RunConfig(
        algo, args.env_id, args.mode, args.seed, args.device, total,
        train, evaluation, model, kwargs, logs, n_eval,
        args.train_data or str(ROOT / TRAIN_NPZ),
        args.eval_data or str(ROOT / EVAL_NPZ),
        args.log_root, args.save_root, args.desc,
    )


def prepare_output(config: RunConfig):
    import importlib.metadata
    spec = get_algorithm(config.algo)
    log_dir = build_save_path(config.log_root, config.algo, config.env_id, config.mode, config.seed, config.train_env, config.desc)
    # Reuse the exact run identifier for logs and models.
    save_dir = Path(config.save_root) / log_dir.relative_to(config.log_root)
    save_dir.mkdir(parents=True, exist_ok=True)
    metadata = asdict(config)
    metadata.update(backend=spec.backend, time_formulation=spec.time_formulation)
    metadata["versions"] = {name: importlib.metadata.version(name) for name in ("torch", "numpy", "gymnasium", "stable-baselines3", "dm-control", "mujoco")}

    def encode(value):
        if isinstance(value, type):
            return f"{value.__module__}.{value.__name__}"
        raise TypeError(f"Cannot encode {type(value)}")

    manifest = json.dumps(metadata, indent=2, default=encode) + "\n"
    (log_dir / "run.json").write_text(manifest)
    (save_dir / "run.json").write_text(manifest)
    return log_dir, save_dir
