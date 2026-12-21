from __future__ import annotations
from typing import Any, List, Tuple, Union
import numpy as np
import torch as th
from environment.base import ContinuousEnv
from environment.vec_env import VecContinuousEnv
from models.base import Model


def _is_vec_env(env: Any) -> bool:
    return hasattr(env, "num_envs") and isinstance(getattr(env, "num_envs"), int)


# Episodic evaluation on either single env or vectorized(multiple)-env
def evaluate_policy_per_episode(
    model: Model,
    env: Union[ContinuousEnv, VecContinuousEnv],
    n_eval_episodes: int = 10,
    deterministic: bool = True,
) -> Tuple[List[float], List[int]]:
    """
    Episodic eval for continuous-time model.
    The implementation is aware of whether the env is a Monitor wrapper:
      - if info has "episode", use info["episode"]["r"] and ["l"]
      - otherwise use accumulated sums

    Returns:
      episode_returns: List[float] length n_eval_episodes
      episode_lengths: List[int]   length n_eval_episodes
    """
    is_vec_env = _is_vec_env(env)
    n_envs = int(getattr(env, "num_envs", 1)) if is_vec_env else 1

    obs, _ = env.reset()
    if not is_vec_env:
        obs = np.asarray(obs, dtype=np.float32)

    running_returns = np.zeros((n_envs,), dtype=np.float64)
    running_lengths = np.zeros((n_envs,), dtype=np.int64)

    episode_returns: List[float] = []
    episode_lengths: List[int] = []

    while len(episode_returns) < n_eval_episodes:
        obs_batch = obs if is_vec_env else obs[None, ...]
        obs_tensor = th.as_tensor(obs_batch, dtype=th.float32, device=model.device)

        with th.no_grad():
            act_tensor, _ = model.act(obs_tensor, deterministic=deterministic)
        actions = act_tensor.detach().cpu().numpy()
        action_for_env = actions if is_vec_env else actions[0]

        obs_t, t, _, reward, next_obs, next_t, terminated, truncated, infos = (
            env.step_dt(action_for_env)
        )
        done = np.logical_or(terminated, truncated)

        # normalize to arrays
        rew_arr = (
            np.asarray(reward, dtype=np.float64).reshape(-1)
            if is_vec_env
            else np.asarray([reward], dtype=np.float64)
        )
        done_arr = (
            np.asarray(done, dtype=bool).reshape(-1)
            if is_vec_env
            else np.asarray([bool(done)], dtype=bool)
        )

        running_returns += rew_arr
        running_lengths += 1

        if is_vec_env:
            info_list = infos if isinstance(infos, (list, tuple)) else [infos] * n_envs

            # Record stats at the end of episode of a subset of envs inside the vec_env
            done_indices = np.where(done_arr)[0]
            for i in done_indices:
                info_i = info_list[i]
                if isinstance(info_i, dict) and "episode" in info_i:
                    ep_r = float(info_i["episode"]["r"])
                    ep_l = int(info_i["episode"]["l"])
                else:
                    ep_r = float(running_returns[i])
                    ep_l = int(running_lengths[i])

                episode_returns.append(ep_r)
                episode_lengths.append(ep_l)

                running_returns[i] = 0.0
                running_lengths[i] = 0

                if len(episode_returns) >= n_eval_episodes:
                    break

            # VecContinuousEnv already auto-resets done envs internally;
            # next_obs is already the reset obs for those env slots.
            obs = next_obs

        else:
            if bool(done_arr[0]):
                # Record stats at the end of episode
                info = infos
                if isinstance(info, dict) and "episode" in info:
                    ep_r = float(info["episode"]["r"])
                    ep_l = int(info["episode"]["l"])
                else:
                    ep_r = float(running_returns[0])
                    ep_l = int(running_lengths[0])

                episode_returns.append(ep_r)
                episode_lengths.append(ep_l)

                running_returns[0] = 0.0
                running_lengths[0] = 0

                # single env must reset explicitly
                obs, _ = env.reset()
                obs = np.asarray(obs, dtype=np.float32)
            else:
                obs = np.asarray(next_obs, dtype=np.float32)

    return episode_returns, episode_lengths
