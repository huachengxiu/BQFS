"""Environment construction with backend-specific monitoring and vectorization."""

from functools import partial

from environment.dmc import DMCContinuousEnv


def make_env(env_id, metadata, seed, dataset_path=None):
    kwargs = {key: value for key, value in metadata.items()
              if key not in {"id", "n_envs"} and value is not None}
    if "dt" in kwargs and "physics_dt" not in kwargs:
        kwargs["physics_dt"] = kwargs["dt"]
    if env_id.startswith("trading"):
        from environment.trading_env import TradingContinuousEnv
        return TradingContinuousEnv(npz_path=dataset_path, seed=seed, **kwargs)
    domain, task = env_id.split("-", 1)
    return DMCContinuousEnv(domain, task, seed=seed, **kwargs)


def make_native_env(env_id, metadata, seed, dataset_path):
    from environment.monitor import Monitor
    from environment.vec_env import VecContinuousEnv

    def create(rank):
        return Monitor(make_env(env_id, metadata, seed + rank, dataset_path))

    n_envs = int(metadata.get("n_envs", 1))
    if n_envs == 1:
        return create(0)
    return VecContinuousEnv([partial(create, rank) for rank in range(n_envs)])


def make_sb3_env(env_id, metadata, seed, dataset_path, monitor_dir):
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv

    def create(rank):
        env = make_env(env_id, metadata, seed + rank, dataset_path)
        env.action_space.seed(seed + rank)
        return Monitor(env, str(monitor_dir / f"{rank}.monitor.csv"))

    n_envs = int(metadata.get("n_envs", 1))
    env = DummyVecEnv([partial(create, rank) for rank in range(n_envs)])
    env.seed(seed)
    return env
