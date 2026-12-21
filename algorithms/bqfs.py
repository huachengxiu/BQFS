# algorithms/bqfs.py
# Bayesian-regularized Q-flow with adaptive time normalization (BQFS)
#
# Two-layer improvement over CT-QSM:
#   1. Critic target: Bayesian regularized fraction bridges discrete and continuous
#      Bellman, auto-adapting to Q-network uncertainty and time-step dt.
#   2. Actor target: dt-normalized score matching with EMA-smoothed adaptive M_q,
#      producing a dt-invariant target that prevents score-function collapse at
#      small dt while stabilising the target magnitude across batches.

from typing import Union, Optional, Type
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


def huber_loss(x, delta=0.1):
    """Huber loss over a vector x (elementwise), summed over dimensions."""
    if hasattr(x, 'device'):
        abs_x = th.abs(x)
        quadratic = 0.5 * x ** 2
        linear = delta * (abs_x - 0.5 * delta)
        return th.where(abs_x <= delta, quadratic, linear).sum(-1)
    else:
        abs_x = np.abs(x)
        quadratic = 0.5 * x ** 2
        linear = delta * (abs_x - 0.5 * delta)
        return np.where(abs_x <= delta, quadratic, linear).sum(-1)


class BQFS(OffPolicyAlgorithm):
    """
    Bayesian-regularized Q-flow for continuous-time score-based RL.

    Designed for environments with highly irregular time steps where a small
    fraction of samples carry large dt (high information) while the majority
    have small dt (low SNR for derivative estimation).

    Layer 1 — Bayesian-regularised fraction (critic target):
        f*_post = delta_q * dt / (dt^2 + 2*sigma_q^2 / sigma_A^2)

        - dt small, sigma_q large -> f*_post -> 0 (discrete Bellman, stable)
        - dt large, sigma_q small -> f*_post -> delta_q/dt (continuous, unbiased)
        Auto-adapts across Cheetah (small dt dominant) and Humanoid (fraction
        beneficial) without task-specific tuning.

    Layer 2 — dt-normalised score matching with EMA-adaptive M_q (actor target):
        jacobian_normalised = nabla_a Q / dt
        M_q_adaptive = M_q / EMA(mean(||jacobian_normalised||))
        target = -M_q_adaptive * jacobian_normalised

        Dividing by dt eliminates the linear dependence of nabla_a Q on dt,
        restoring O(1) target scale.  EMA-smoothed adaptive M_q further
        stabilises the target magnitude across batches with different dt
        composition.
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
        # Continuous-time
        tau: float = 0.005,
        # Diffusion
        diffusion_timesteps: int = 5,
        diffusion_schedule: str = "vp",
        diffusion_temperature: float = 1.0,
        clip_sampler: bool = True,
        distribution_type: str = 'diffusion',
        # Score-matching guidance
        M_q: float = 200,
        # --- BQFS specific ---
        sigma_A: float = 5.0,            # prior std of dQ/dt for Bayesian fraction
        target_clip: float = 10.0,       # clip value for score-matching target
        policy_delay: int = 2,           # actor-update delay
        ema_decay: float = 0.99,         # EMA decay for adaptive M_q norm
        # Gradient clipping
        max_grad_norm: float = 10.0,
        # TD3-style target smoothing
        target_policy_noise: float = 0.1,
        target_noise_clip: float = 0.3,
        target_action_noise: Optional[ActionNoise] = None,
        **kwargs,
    ) -> None:
        if model_kwargs is None:
            model_kwargs = {}

        # Diffusion config into model_kwargs
        for key, attr in [
            ('diffusion_timesteps', diffusion_timesteps),
            ('diffusion_schedule_type', diffusion_schedule),
            ('diffusion_sample_temperature', diffusion_temperature),
            ('diffusion_clip_sampler', clip_sampler),
        ]:
            if key not in model_kwargs:
                model_kwargs[key] = attr
        if 'distribution_type' not in model_kwargs:
            model_kwargs['distribution_type'] = distribution_type
        if 'actor_type' not in model_kwargs:
            model_kwargs['actor_type'] = 'diffusion'
        if 'predict_sigma' not in model_kwargs:
            model_kwargs['predict_sigma'] = False

        # Filter kwargs for OffPolicyAlgorithm
        accepted_kwargs = {
            'env', 'model', 'model_kwargs', 'device', 'seed', 'gamma',
            'buffer_size', 'learning_rate', 'batch_size', 'train_freq',
            'gradient_steps', 'learning_starts', 'action_noise'
        }
        filtered_kwargs = {k: v for k, v in kwargs.items() if k in accepted_kwargs}

        super().__init__(
            env=env, model=model, model_kwargs=model_kwargs,
            device=device, seed=seed, gamma=gamma,
            buffer_size=buffer_size, learning_rate=learning_rate,
            batch_size=batch_size, train_freq=train_freq,
            gradient_steps=gradient_steps, learning_starts=learning_starts,
            action_noise=action_noise, **filtered_kwargs,
        )

        if not hasattr(self.model.actor, 'diffusion_model'):
            raise ValueError(
                "BQFS requires a model with diffusion actor "
                "(e.g., ActorQCriticModel with actor_type='diffusion')."
            )

        self.tau = float(tau)
        self.diffusion_timesteps = int(diffusion_timesteps)
        self.diffusion_schedule = diffusion_schedule
        self.diffusion_temperature = float(diffusion_temperature)
        self.clip_sampler = bool(clip_sampler)
        self.M_q = float(M_q)

        # BQFS specific
        self.sigma_A = float(sigma_A)
        self.target_clip = float(target_clip)
        self.policy_delay = int(policy_delay)
        self.ema_decay = float(ema_decay)
        self._gradient_step_counter = 0

        # EMA statistics for adaptive M_q (Layer 2)
        self._ema_jac_norm = 1.0

        # EMA for online sigma_Q estimation (Layer 1)
        self._ema_sigma_q = 1.0

        self.max_grad_norm = float(max_grad_norm)

        # Target smoothing
        self.target_noise_clip = float(target_noise_clip)
        if target_action_noise is None:
            action_dim = get_action_dim(self.env.action_space)
            self.target_action_noise = GaussianActionNoise(
                mean=np.zeros(action_dim),
                sigma=target_policy_noise * np.ones(action_dim),
            )
        else:
            self.target_action_noise = target_action_noise

        # Optimizers
        self.actor_optimizer = th.optim.Adam(
            self.model.actor_parameters, lr=self.lr_schedule(1.0)
        )
        self.critic_optimizer = th.optim.Adam(
            self.model.critic_parameters, lr=self.lr_schedule(1.0)
        )
        self.optimizers = [self.actor_optimizer, self.critic_optimizer]

    def _policy_act(self, obs: np.ndarray, deterministic: bool = False) -> np.ndarray:
        obs_t = th.as_tensor(obs, device=self.device).float()
        single = obs_t.ndim == 1
        if single:
            obs_t = obs_t.unsqueeze(0)
        with th.no_grad():
            actions, _, _ = self.model.actor(
                obs_t, deterministic=deterministic,
                override_timesteps=self.diffusion_timesteps,
            )
        actions_np = actions.detach().cpu().numpy()
        return actions_np[0] if single else actions_np

    # ------------------------------------------------------------------
    #  Layer 1: Bayesian-regularised fraction for critic target
    # ------------------------------------------------------------------
    def _bayesian_fraction(
        self,
        delta_q: th.Tensor,      # gamma_dt * Q_target_next - Q_target_current
        dt_scaled: th.Tensor,    # dt * time_rescale  [batch_size, 1]
        sigma_q: th.Tensor,      # Q-network noise estimate (scalar tensor)
    ) -> th.Tensor:
        """
        Posterior-mean estimate of dQ/dt with a zero-mean Gaussian prior.

        Prior:     f* ~ N(0, sigma_A^2)
        Likelihood: delta_q = f* * dt + eps,  eps ~ N(0, 2 * sigma_q^2)

        Posterior mean:
            f*_post = delta_q * dt / (dt^2 + 2 * sigma_q^2 / sigma_A^2)

        Behaviour:
          - dt -> 0        : f*_post -> 0           (snap to prior)
          - dt >> sigma_q  : f*_post -> delta_q/dt  (recover continuous form)
          - sigma_q large  : f*_post -> 0           (Q unreliable -> discrete)
          - sigma_q small  : f*_post -> delta_q/dt  (Q reliable   -> continuous)
        """
        lambda_reg = 2.0 * sigma_q ** 2 / (self.sigma_A ** 2 + 1e-8)
        lambda_reg = lambda_reg.clamp(min=0.01, max=5.0)
        return delta_q * dt_scaled / (dt_scaled ** 2 + lambda_reg + 1e-8)

    # ------------------------------------------------------------------
    #  Main training step
    # ------------------------------------------------------------------
    def train(self, gradient_steps: int, batch_size: int) -> None:
        for _ in range(gradient_steps):
            self._gradient_step_counter += 1
            batch: ReplayBatch = self.replay_buffer.sample(batch_size)

            obs = batch.observations
            actions = batch.actions
            next_obs = batch.next_observations
            rewards = batch.rewards
            dones = batch.dones
            dt = batch.dt

            # --- shared pre-computations ---
            time = th.randint(
                0, self.diffusion_timesteps, (batch_size, 1), device=self.device
            )

            with th.no_grad():
                eps_pred = self.model.actor.diffusion_model(
                    s=obs, a=actions, time=time,
                    training=False, return_sigma=False,
                )
                alpha_hats_t = self.model.actor.diffusion_model.alpha_hats[
                    time.long().squeeze()
                ]
                sigma_t_sq = (1 - alpha_hats_t).view(-1, 1)
                eps_pred_norm = huber_loss(eps_pred).view(-1, 1)
                eps_pred_weighted = eps_pred_norm * sigma_t_sq

            # ==========================================================
            #  CRITIC UPDATE
            # ==========================================================
            with th.no_grad():
                q_target_current = self.model.target_min_q(obs, actions)

                # Target actions with TD3 smoothing
                next_actions, _, _ = self.model.actor(
                    next_obs, deterministic=False,
                    override_timesteps=self.diffusion_timesteps,
                )
                noise = th.as_tensor(
                    self.target_action_noise(), dtype=th.float32, device=self.device
                ).clamp(-self.target_noise_clip, self.target_noise_clip)
                action_low = th.from_numpy(
                    self.env.action_space.low
                ).to(self.device)
                action_high = th.from_numpy(
                    self.env.action_space.high
                ).to(self.device)
                next_actions = (next_actions + noise).clamp(action_low, action_high)

                q_target_next = self.model.target_min_q(next_obs, next_actions)

                # --- Layer 1: Bayesian regularised fraction ---
                dt_scaled = dt * self.time_rescale
                gamma_dt = th.exp(-self.beta * dt_scaled)

                delta_q = gamma_dt * q_target_next - q_target_current

                # Online Q-noise estimate from twin-critic disagreement
                q1_t, q2_t = self.model.target_q_values(obs, actions)
                sigma_q_sample = (
                    (q1_t - q2_t).abs().mean().detach() * 0.7 + 1e-4
                )
                self._ema_sigma_q = (
                    self.ema_decay * self._ema_sigma_q
                    + (1.0 - self.ema_decay) * sigma_q_sample.item()
                )
                sigma_q = th.tensor(self._ema_sigma_q, device=self.device)

                fraction_reg = self._bayesian_fraction(
                    delta_q, dt_scaled, sigma_q,
                )

                # q_fast_target = discrete Bellman base + Bayesian correction
                if rewards.dim() == 1:
                    rewards = rewards.view(-1, 1)
                if dones.dim() == 1:
                    dones = dones.view(-1, 1)
                if q_target_next.dim() == 1:
                    q_target_next = q_target_next.view(-1, 1)

                q_fast_target = (
                    rewards
                    - 1.0 / (2.0 * self.M_q) * eps_pred_weighted
                    + gamma_dt * (1.0 - dones) * q_target_next
                    + (1.0 - dones) * fraction_reg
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
                "train/fraction_reg",
                th.max(th.abs(fraction_reg)).item(),
            )
            self.logger.record("train/sigma_q", self._ema_sigma_q)

            # ==========================================================
            #  ACTOR UPDATE  (delayed)
            # ==========================================================
            if self._gradient_step_counter % self.policy_delay == 0:
                for p in self.model.critic_parameters:
                    p.requires_grad = False

                # Sample random diffusion timesteps
                time_a = th.randint(
                    0, self.diffusion_timesteps, (batch_size, 1),
                    device=self.device,
                ).float()

                # Forward diffusion
                alpha_hats = self.model.actor.diffusion_model.alpha_hats[
                    time_a.long().squeeze()
                ].view(-1, 1)
                noise_sample = th.randn_like(actions)
                noisy_actions = (
                    th.sqrt(alpha_hats) * actions
                    + th.sqrt(1.0 - alpha_hats) * noise_sample
                )

                # Q-gradient
                noisy_actions.requires_grad_(True)
                q1 = self.model.q_values(obs, noisy_actions)[0]
                q2 = self.model.q_values(obs, noisy_actions)[1]
                critic_jacobian = (
                    th.autograd.grad(
                        q1.sum(), noisy_actions, create_graph=True,
                    )[0]
                    + th.autograd.grad(
                        q2.sum(), noisy_actions, create_graph=True,
                    )[0]
                ) / 2.0

                # --- Layer 2: dt-normalised score matching with EMA-adaptive M_q ---
                # Step 1: divide by dt to remove scale dependence
                jacobian_normalised = critic_jacobian / (
                    dt_scaled.view(-1, 1) + 1e-6
                )

                # Step 2: EMA-smoothed batch norm for stable adaptive M_q
                batch_norm = jacobian_normalised.norm(
                    dim=-1
                ).mean().detach()
                self._ema_jac_norm = (
                    self.ema_decay * self._ema_jac_norm
                    + (1.0 - self.ema_decay) * batch_norm.item()
                )
                M_q_adaptive = self.M_q / (self._ema_jac_norm + 1e-6)

                # Step 3: construct dt-invariant target
                target = -M_q_adaptive * jacobian_normalised.detach()
                target = th.clamp(target, -self.target_clip, self.target_clip)

                # Predict noise
                eps_pred_a = self.model.actor.diffusion_model(
                    s=obs, a=noisy_actions, time=time_a,
                    training=True, return_sigma=False,
                )

                actor_loss = F.mse_loss(eps_pred_a, target)

                self.actor_optimizer.zero_grad()
                actor_loss.backward()
                if self.max_grad_norm > 0:
                    th.nn.utils.clip_grad_norm_(
                        self.model.actor_parameters, self.max_grad_norm
                    )
                self.actor_optimizer.step()

                for p in self.model.critic_parameters:
                    p.requires_grad = True

                self.logger.record("train/actor_loss", actor_loss.item())
                self.logger.record(
                    "train/jac_norm_normalised",
                    batch_norm.item(),
                )
                self.logger.record(
                    "train/ema_jac_norm", self._ema_jac_norm,
                )
                self.logger.record(
                    "train/M_q_adaptive", M_q_adaptive,
                )

            # Target network soft update (critic targets every step)
            self.model.soft_update_targets(tau=self.tau, update_actor=False)

    def _sample_actions_with_guidance(self, observations: th.Tensor) -> th.Tensor:
        actions, _, _ = self.model.actor(
            observations, deterministic=False,
            override_timesteps=self.diffusion_timesteps,
        )
        return actions
