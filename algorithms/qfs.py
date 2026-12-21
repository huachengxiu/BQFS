"""QFS: continuous Bellman critic with adaptive time-normalized score guidance.

The critic uses a continuous-time Bellman/Picard target. The actor uses
-M_q_adaptive * grad_a Q / dt**atn_exponent, with an EMA-normalized guidance
scale. This is the renamed ct_qsm_atn implementation; update formulas are
preserved from the source experiment.
"""

from typing import Optional, Type, Union

import numpy as np
import torch as th
import torch.nn.functional as F

from common.utils import get_action_dim
from environment.base import ContinuousEnv
from models.base import Model
from .off_policy import OffPolicyAlgorithm
from common.schedules import Schedule
from common.buffers import ReplayBatch
from models.noise import ActionNoise, GaussianActionNoise
from models.diffusion_actor_critic import ActorQCriticModel


def huber_loss(x, delta: float = 0.1):
    """Elementwise Huber loss, summed over the action dimension."""
    if hasattr(x, "device"):
        abs_x = th.abs(x)
        quadratic = 0.5 * x**2
        linear = delta * (abs_x - 0.5 * delta)
        return th.where(abs_x <= delta, quadratic, linear).sum(-1)

    abs_x = np.abs(x)
    quadratic = 0.5 * x**2
    linear = delta * (abs_x - 0.5 * delta)
    return np.where(abs_x <= delta, quadratic, linear).sum(-1)


class QFS(OffPolicyAlgorithm):
    """Continuous-time Q-score matching with ATN actor guidance.

    Critic
    ------
    The target uses the continuous-time
    Bellman/Picard fraction

        (exp(-beta * dt) Q_target(s', a') - Q_target(s, a)) / dt.

    Actor
    -----
    The fixed target ``-M_q * grad_a Q`` is replaced by

        -M_q_adaptive * grad_a Q / dt**atn_exponent,

    with

        M_q_adaptive = M_q / EMA(mean(||grad_a Q / dt**atn_exponent||)).

    Defaults use ``atn_exponent=1`` to reproduce the ATN implementation in the
    supplied BQFS code.  Set ``atn_exponent=0.5`` for the stochastic
    square-root scaling ablation.
    """

    _MODEL_REGISTRY = {
        "ActorQCriticModel": ActorQCriticModel,
    }

    def __init__(
        self,
        env: ContinuousEnv,
        model: Union[
            ActorQCriticModel, str, Type[ActorQCriticModel]
        ] = "ActorQCriticModel",
        model_kwargs: Optional[dict] = None,
        device: Union[str, th.device] = "auto",
        seed: Optional[int] = None,
        gamma: float = 0.99,
        buffer_size: int = 1_000_000,
        learning_rate: Union[float, Schedule] = 3e-4,
        batch_size: int = 256,
        train_freq: int = 1,
        gradient_steps: int = 1,
        learning_starts: int = 100,
        action_noise: Optional[ActionNoise] = None,
        # Continuous-time critic
        tau: float = 0.005,
        # Diffusion actor
        diffusion_timesteps: int = 5,
        diffusion_schedule: str = "vp",
        diffusion_temperature: float = 1.0,
        clip_sampler: bool = True,
        distribution_type: str = "diffusion",
        # Base score-guidance scale
        M_q: float = 80,
        # ATN-only parameters
        atn_exponent: float = 1.0,
        ema_decay: float = 0.99,
        target_clip: Optional[float] = 10.0,
        min_dt: float = 1e-6,
        # Existing CT-QSM stabilizers; retained for a controlled ablation
        max_grad_norm: float = 10.0,
        clip_eps_pred: bool = True,
        eps_pred_clip_value: float = 5.0,
        # TD3-style target smoothing
        target_policy_noise: float = 0.2,
        target_noise_clip: float = 0.5,
        target_action_noise: Optional[ActionNoise] = None,
        **kwargs,
    ) -> None:
        if model_kwargs is None:
            model_kwargs = {}

        for key, value in [
            ("diffusion_timesteps", diffusion_timesteps),
            ("diffusion_schedule_type", diffusion_schedule),
            ("diffusion_sample_temperature", diffusion_temperature),
            ("diffusion_clip_sampler", clip_sampler),
        ]:
            if key not in model_kwargs:
                model_kwargs[key] = value

        if "distribution_type" not in model_kwargs:
            model_kwargs["distribution_type"] = distribution_type
        if "actor_type" not in model_kwargs:
            model_kwargs["actor_type"] = "diffusion"
        if "predict_sigma" not in model_kwargs:
            model_kwargs["predict_sigma"] = False

        accepted_kwargs = {
            "env",
            "model",
            "model_kwargs",
            "device",
            "seed",
            "gamma",
            "buffer_size",
            "learning_rate",
            "batch_size",
            "train_freq",
            "gradient_steps",
            "learning_starts",
            "action_noise",
        }
        filtered_kwargs = {
            key: value for key, value in kwargs.items() if key in accepted_kwargs
        }

        super().__init__(
            env=env,
            model=model,
            model_kwargs=model_kwargs,
            device=device,
            seed=seed,
            gamma=gamma,
            buffer_size=buffer_size,
            learning_rate=learning_rate,
            batch_size=batch_size,
            train_freq=train_freq,
            gradient_steps=gradient_steps,
            learning_starts=learning_starts,
            action_noise=action_noise,
            **filtered_kwargs,
        )

        if not hasattr(self.model.actor, "diffusion_model"):
            raise ValueError(
                "QFS requires ActorQCriticModel with a diffusion actor."
            )

        if atn_exponent < 0:
            raise ValueError("atn_exponent must be non-negative.")
        if not 0.0 <= ema_decay < 1.0:
            raise ValueError("ema_decay must lie in [0, 1).")
        if min_dt <= 0:
            raise ValueError("min_dt must be strictly positive.")
        if target_clip is not None and target_clip <= 0:
            raise ValueError("target_clip must be positive or None.")

        self.tau = float(tau)
        self.diffusion_timesteps = int(diffusion_timesteps)
        self.diffusion_schedule = diffusion_schedule
        self.diffusion_temperature = float(diffusion_temperature)
        self.clip_sampler = bool(clip_sampler)
        self.M_q = float(M_q)

        # ATN state.
        self.atn_exponent = float(atn_exponent)
        self.ema_decay = float(ema_decay)
        self.target_clip = (
            None if target_clip is None else float(target_clip)
        )
        self.min_dt = float(min_dt)
        self._ema_jac_norm = 1.0

        # Preserve the base CT-QSM stabilizers.
        self.max_grad_norm = float(max_grad_norm)
        self.clip_eps_pred = bool(clip_eps_pred)
        self.eps_pred_clip_value = float(eps_pred_clip_value)

        self.target_noise_clip = float(target_noise_clip)
        if target_action_noise is None:
            action_dim = get_action_dim(self.env.action_space)
            self.target_action_noise = GaussianActionNoise(
                mean=np.zeros(action_dim),
                sigma=target_policy_noise * np.ones(action_dim),
            )
        else:
            self.target_action_noise = target_action_noise

        self.actor_optimizer = th.optim.Adam(
            self.model.actor_parameters, lr=self.lr_schedule(1.0)
        )
        self.critic_optimizer = th.optim.Adam(
            self.model.critic_parameters, lr=self.lr_schedule(1.0)
        )
        self.optimizers = [self.actor_optimizer, self.critic_optimizer]

    def _policy_act(
        self, obs: np.ndarray, deterministic: bool = False
    ) -> np.ndarray:
        obs_t = th.as_tensor(obs, device=self.device).float()
        single = obs_t.ndim == 1
        if single:
            obs_t = obs_t.unsqueeze(0)

        with th.no_grad():
            actions, _, _ = self.model.actor(
                obs_t,
                deterministic=deterministic,
                override_timesteps=self.diffusion_timesteps,
            )

        actions_np = actions.detach().cpu().numpy()
        return actions_np[0] if single else actions_np

    @staticmethod
    def _column(x: th.Tensor) -> th.Tensor:
        """Return a batch tensor with shape [batch, 1]."""
        return x.view(-1, 1) if x.dim() == 1 else x

    def train(self, gradient_steps: int, batch_size: int) -> None:
        for _ in range(gradient_steps):
            batch: ReplayBatch = self.replay_buffer.sample(batch_size)

            obs = batch.observations
            actions = batch.actions
            next_obs = batch.next_observations
            rewards = self._column(batch.rewards)
            dones = self._column(batch.dones)
            dt_scaled = self._column(batch.dt * self.time_rescale)
            dt_safe = dt_scaled.clamp_min(self.min_dt)

            # ----------------------------------------------------------
            # Critic update: unchanged continuous-time Bellman target.
            # ----------------------------------------------------------
            diffusion_time = th.randint(
                0,
                self.diffusion_timesteps,
                (batch_size, 1),
                device=self.device,
            )

            with th.no_grad():
                eps_pred_critic = self.model.actor.diffusion_model(
                    s=obs,
                    a=actions,
                    time=diffusion_time,
                    training=False,
                    return_sigma=False,
                )
                eps_pred_norm = huber_loss(eps_pred_critic).view(-1, 1)

                q_target_current = self._column(
                    self.model.target_min_q(obs, actions)
                )

                next_actions, _, _ = self.model.actor(
                    next_obs,
                    deterministic=False,
                    override_timesteps=self.diffusion_timesteps,
                )
                smoothing_noise = th.as_tensor(
                    self.target_action_noise(),
                    dtype=th.float32,
                    device=self.device,
                ).clamp(-self.target_noise_clip, self.target_noise_clip)

                action_low = th.as_tensor(
                    self.env.action_space.low, device=self.device
                )
                action_high = th.as_tensor(
                    self.env.action_space.high, device=self.device
                )
                next_actions = (next_actions + smoothing_noise).clamp(
                    action_low, action_high
                )

                q_target_next = self._column(
                    self.model.target_min_q(next_obs, next_actions)
                )
                gamma_dt = th.exp(-self.beta * dt_scaled)

                # This is the same C2 continuous Bellman/Picard direction
                # used by the original implementation.
                fraction = (
                    gamma_dt * q_target_next - q_target_current
                ) / dt_safe
                future_val = q_target_current + fraction

                q_fast_target = (
                    rewards
                    - 1.0 / (2.0 * self.M_q) * eps_pred_norm
                    + (1.0 - dones) * future_val
                )

            current_q_list = self.model.q_values(obs, actions)
            critic_loss = sum(
                F.mse_loss(q, q_fast_target) for q in current_q_list
            )

            self.critic_optimizer.zero_grad()
            critic_loss.backward()
            if self.max_grad_norm > 0:
                th.nn.utils.clip_grad_norm_(
                    self.model.critic_parameters, self.max_grad_norm
                )
            self.critic_optimizer.step()

            self.logger.record("train/critic_loss", critic_loss.item())
            self.logger.record(
                "train/fraction", th.max(th.abs(fraction)).item()
            )

            # ----------------------------------------------------------
            # Actor update: ATN is the only conceptual modification.
            # ----------------------------------------------------------
            for parameter in self.model.critic_parameters:
                parameter.requires_grad = False

            actor_time = th.randint(
                0,
                self.diffusion_timesteps,
                (batch_size, 1),
                device=self.device,
            ).float()

            alpha_hats = self.model.actor.diffusion_model.alpha_hats[
                actor_time.long().squeeze()
            ].view(-1, 1)
            noise_sample = th.randn_like(actions)
            noisy_actions = (
                th.sqrt(alpha_hats) * actions
                + th.sqrt(1.0 - alpha_hats) * noise_sample
            )
            noisy_actions.requires_grad_(True)

            q1, q2 = self.model.q_values(obs, noisy_actions)[:2]
            critic_jacobian = (
                th.autograd.grad(
                    q1.sum(), noisy_actions, create_graph=True
                )[0]
                + th.autograd.grad(
                    q2.sum(), noisy_actions, create_graph=True
                )[0]
            ) / 2.0

            # ATN: divide the critic gradient by dt**zeta.
            dt_normalizer = dt_safe.pow(self.atn_exponent)
            jacobian_normalized = critic_jacobian / dt_normalizer

            # EMA-adaptive guidance scale, matching the existing ATN code.
            batch_jac_norm = (
                jacobian_normalized.norm(dim=-1).mean().detach()
            )
            self._ema_jac_norm = (
                self.ema_decay * self._ema_jac_norm
                + (1.0 - self.ema_decay) * batch_jac_norm.item()
            )
            M_q_adaptive = self.M_q / (self._ema_jac_norm + 1e-6)

            atn_target = -M_q_adaptive * jacobian_normalized.detach()
            if self.target_clip is not None:
                atn_target = atn_target.clamp(
                    -self.target_clip, self.target_clip
                )

            eps_pred_actor = self.model.actor.diffusion_model(
                s=obs,
                a=noisy_actions,
                time=actor_time,
                training=True,
                return_sigma=False,
            )

            # Retain the original prediction clipping so that the ablation changes
            # the guidance target, not unrelated optimizer safeguards.
            if self.clip_eps_pred:
                eps_for_loss = eps_pred_actor.clamp(
                    -self.eps_pred_clip_value,
                    self.eps_pred_clip_value,
                )
            else:
                eps_for_loss = eps_pred_actor

            actor_loss = F.mse_loss(eps_for_loss, atn_target)

            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            if self.max_grad_norm > 0:
                th.nn.utils.clip_grad_norm_(
                    self.model.actor_parameters, self.max_grad_norm
                )
            self.actor_optimizer.step()

            for parameter in self.model.critic_parameters:
                parameter.requires_grad = True

            # ATN diagnostics.
            raw_jac_norm = critic_jacobian.norm(dim=-1).mean().detach()
            target_norm = atn_target.norm(dim=-1).mean().detach()
            self.logger.record("train/actor_loss", actor_loss.item())
            self.logger.record(
                "train/critic_jacobian_norm", raw_jac_norm.item()
            )
            self.logger.record(
                "train/jac_norm_normalized", batch_jac_norm.item()
            )
            self.logger.record("train/ema_jac_norm", self._ema_jac_norm)
            self.logger.record("train/M_q_adaptive", M_q_adaptive)
            self.logger.record("train/atn_target_norm", target_norm.item())
            self.logger.record(
                "train/dt_scaled_mean", dt_scaled.mean().item()
            )
            self.logger.record(
                "train/dt_scaled_min", dt_scaled.min().item()
            )
            self.logger.record(
                "train/dt_scaled_max", dt_scaled.max().item()
            )
            self.logger.record(
                "train/eps_pred_norm", eps_pred_actor.norm().item()
            )
            if self.clip_eps_pred:
                clipped_fraction = (
                    eps_pred_actor.abs() > self.eps_pred_clip_value
                ).float().mean()
                self.logger.record(
                    "train/eps_pred_clipped", clipped_fraction.item()
                )

            self.model.soft_update_targets(
                tau=self.tau, update_actor=False
            )

    def _sample_actions_with_guidance(
        self, observations: th.Tensor
    ) -> th.Tensor:
        actions, _, _ = self.model.actor(
            observations,
            deterministic=False,
            override_timesteps=self.diffusion_timesteps,
        )
        return actions
