"""Train the PPO/SAC/TD3 baselines through Stable-Baselines3."""

from contextlib import ExitStack

from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback, EvalCallback, LogEveryNTimesteps
from stable_baselines3.common.logger import configure

from algorithms.registry import get_algorithm
from runners.config import prepare_output
from runners.envs import make_sb3_env


def run(config):
    spec = get_algorithm(config.algo)
    log_dir, save_dir = prepare_output(config)
    with ExitStack() as resources:
        train_env = make_sb3_env(config.env_id, config.train_env, config.seed, config.train_data, log_dir / "train")
        resources.callback(train_env.close)
        eval_env = make_sb3_env(config.env_id, config.eval_env, config.seed + 1000, config.eval_data, log_dir / "eval")
        resources.callback(eval_env.close)
        kwargs = dict(config.algo_kwargs)
        dt = config.train_env.get("dt")
        if dt is not None and "gamma" in kwargs:
            kwargs["gamma"] **= dt / train_env.get_attr("dt_default", indices=0)[0]
        model = spec.resolve_algorithm()(
            "MlpPolicy", train_env, policy_kwargs=config.model_kwargs,
            seed=config.seed, device=config.device, **kwargs,
        )
        logger = configure(str(log_dir), ["csv", "json", "tensorboard"])
        resources.callback(logger.close)
        model.set_logger(logger)
        n_envs = train_env.num_envs
        callbacks = CallbackList([
            CheckpointCallback(max(config.log_kwargs.get("save_freq", 100000) // n_envs, 1), str(save_dir), config.algo),
            EvalCallback(
                eval_env, n_eval_episodes=config.n_eval_episodes,
                eval_freq=max(config.log_kwargs.get("eval_freq", 10000) // n_envs, 1),
                best_model_save_path=str(save_dir / "best_model"), log_path=str(log_dir / "eval"),
                deterministic=True,
            ),
            LogEveryNTimesteps(config.log_kwargs.get("interval", 1000)),
        ])
        model.learn(config.total_timesteps, callback=callbacks, log_interval=10**9)
        model.save(str(save_dir / "final_model"))
    return {"log_dir": str(log_dir), "save_dir": str(save_dir), "timesteps": model.num_timesteps}
