"""Train algorithms implemented against the project's timestamped transition API."""

from contextlib import ExitStack

from algorithms.registry import get_algorithm
from common.callbacks import CallbackList, CheckpointCallback, EvalCallback
from common import logger
from runners.config import prepare_output
from runners.envs import make_native_env


def run(config):
    spec = get_algorithm(config.algo)
    log_dir, save_dir = prepare_output(config)
    with ExitStack() as resources:
        logger.configure(str(log_dir), ["csv", "json", "tensorboard"])
        resources.callback(logger.close)
        train_env = make_native_env(config.env_id, config.train_env, config.seed, config.train_data)
        resources.callback(train_env.close)
        eval_env = make_native_env(config.env_id, config.eval_env, config.seed + 1000, config.eval_data)
        resources.callback(eval_env.close)
        algorithm = spec.resolve_algorithm()(
            env=train_env, model=spec.resolve_model(), model_kwargs=config.model_kwargs,
            seed=config.seed, device=config.device, **config.algo_kwargs,
        )
        # Native callbacks count transitions, including all vector-environment slots.
        callbacks = CallbackList([
            CheckpointCallback(config.log_kwargs.get("save_freq", 100000), str(save_dir), config.algo),
            EvalCallback(
                eval_env, eval_freq=config.log_kwargs.get("eval_freq", 10000),
                n_eval_episodes=config.n_eval_episodes, deterministic=True,
                best_model_save_path=str(save_dir / "best_model"), log_path=str(log_dir / "eval"),
            ),
        ])
        algorithm.learn(config.total_timesteps, callback=callbacks, log_interval=config.log_kwargs.get("interval", 1000))
        # These are inference weights; optimizer/replay/EMA state is not a resumable checkpoint.
        algorithm.save(str(save_dir / "final_model.pth"))
        logger.record("time/total_timesteps", algorithm.num_timesteps)
        logger.dump(step=algorithm.num_timesteps)
    return {"log_dir": str(log_dir), "save_dir": str(save_dir), "timesteps": algorithm.num_timesteps}
