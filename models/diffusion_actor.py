# models/actor.py
from __future__ import annotations

import math
from typing import Optional, Sequence, Type

import numpy as np
import torch as th
from gymnasium import spaces
from torch import nn

from .distribution import (
    DiagGaussianDistribution,
    SquashedDiagGaussianDistribution
)
from .diffusion import DiffusionDistribution, HessianDistribution, FourierFeatures
from common.torch_layers import create_mlp, get_flattened_obs_dim


def squashed_gaussian_log_prob_from_env_actions(
    *,
    actions_env: th.Tensor,
    mean: th.Tensor,
    log_std: th.Tensor,
    dist: SquashedDiagGaussianDistribution,
    action_low: th.Tensor,
    action_high: th.Tensor,
    eps: float = 1e-6,
) -> th.Tensor:
    """
    Log prob for tanh-squashed Gaussian, where `actions_env` are in env Box scale.
    Reuses your distribution's internal `_log_prob_from_pre_tanh(...)`.
    """
    denom = (action_high - action_low).clamp(min=1e-12)
    squashed = 2.0 * (actions_env - action_low) / denom - 1.0
    squashed = squashed.clamp(min=-1.0 + eps, max=1.0 - eps)

    pre_tanh = (
        th.atanh(squashed)
        if hasattr(th, "atanh")
        else 0.5 * (th.log1p(squashed) - th.log1p(-squashed))
    )
    return dist._log_prob_from_pre_tanh(pre_tanh, squashed, mean, log_std)


class StochasticActor(nn.Module):
    """
    Stochastic Gaussian actor for continuous actions.

    By default it uses a tanh-squashed Gaussian and then rescales to the
    action_space bounds (Box). It returns both actions and log-probabilities.
    """

    def __init__(
        self,
        observation_space: spaces.Space,
        action_space: spaces.Box,
        net_arch: Sequence[int],
        activation_fn: Type[nn.Module] = nn.ReLU,
        log_std_init: float = -0.5,
        squash_output: bool = True,
        device: str = "auto",
    ) -> None:
        super().__init__()
        self.device = (
            th.device("cuda" if th.cuda.is_available() else "cpu")
            if device == "auto"
            else th.device(device)
        )

        assert isinstance(
            action_space, spaces.Box
        ), "StochasticActor currently supports Box action spaces only."
        self.obs_space = observation_space
        self.action_space = action_space
        self.squash_output = squash_output

        obs_dim = get_flattened_obs_dim(observation_space)
        action_dim = int(np.prod(action_space.shape))

        # Body MLP
        hidden_dims = list(net_arch)
        self.body = create_mlp(
            input_dim=obs_dim,
            output_dim=net_arch[-1] if net_arch else obs_dim,
            hidden_dims=hidden_dims,
            activation_fn=activation_fn,
            output_activation=None,
        )

        if len(net_arch) == 0:
            self.net = nn.Identity()
            last_layer_dim = obs_dim
        else:
            hidden_dims = list(net_arch[:-1])
            last_layer_dim = net_arch[-1]
            self.net = create_mlp(
                input_dim=obs_dim,
                output_dim=last_layer_dim,
                hidden_dims=hidden_dims,
                activation_fn=activation_fn,
            )

        self.mu = nn.Linear(last_layer_dim, action_dim)
        self.log_std = nn.Parameter(th.ones(action_dim) * log_std_init)

        # Distribution in [-1, 1]
        self.dist = (
            SquashedDiagGaussianDistribution(action_dim)
            if squash_output
            else DiagGaussianDistribution(action_dim)
        )

        # Store Box bounds as buffers for rescaling
        low = th.as_tensor(action_space.low, dtype=th.float32, device=self.device)
        high = th.as_tensor(action_space.high, dtype=th.float32, device=self.device)
        self.register_buffer("action_low", low)
        self.register_buffer("action_high", high)

        self.to(self.device)

    def _scale_action(self, action: th.Tensor) -> th.Tensor:
        """
        Map actions in [-1, 1] to Box(low, high).
        For unsquashed Gaussian, this is still a linear rescale, but
        the log-prob is only corrected up to an additive constant.
        """
        # action_low/high: shape [..., action_dim] or broadcastable
        return (
            self.action_low
            + (self.action_high - self.action_low) * (action + 1.0) / 2.0
        )

    def _process_obs(self, obs: th.Tensor | np.ndarray) -> th.Tensor:
        if not isinstance(obs, th.Tensor):
            obs = th.as_tensor(obs, dtype=th.float32, device=self.device)
        else:
            obs = obs.to(self.device)
        return obs.view(obs.shape[0], -1)

    def log_prob(
        self, obs: th.Tensor | np.ndarray, actions: th.Tensor | np.ndarray
    ) -> th.Tensor:
        obs_flat = self._process_obs(obs)
        features = self.body(obs_flat)
        mean = self.mu(features)
        log_std = self.log_std.expand_as(mean)
        # log_std = th.clamp(log_std, -20, 2)  # TODO: Clamp log_std for stability
        act = (
            actions
            if isinstance(actions, th.Tensor)
            else th.as_tensor(actions, device=mean.device, dtype=mean.dtype)
        )
        act = act.view(mean.shape[0], -1)

        if self.squash_output and isinstance(
            self.dist, SquashedDiagGaussianDistribution
        ):
            return squashed_gaussian_log_prob_from_env_actions(
                actions_env=act,
                mean=mean,
                log_std=log_std,
                dist=self.dist,
                action_low=self.action_low,
                action_high=self.action_high,
            )

        return self.dist.log_prob(act, mean, log_std)

    def forward(
        self, obs: th.Tensor | np.ndarray, deterministic: bool = False
    ) -> tuple[th.Tensor, th.Tensor, Optional[th.Tensor]]:
        """
        :param obs: batch of observations
        :param deterministic: if True, use the mean action;
                              otherwise, sample from the policy.
        :return: (actions, log_prob, entropy_estimate_or_None)
        """
        obs_flat = self._process_obs(obs)
        features = self.body(obs_flat)
        mean = self.mu(features)
        log_std = self.log_std.expand_as(mean)

        if deterministic:
            # Use the mean action, and treat log_prob as that of the corresponding Gaussian.
            if isinstance(self.dist, SquashedDiagGaussianDistribution):
                pre_tanh = mean
                squashed = th.tanh(pre_tanh)
                actions = self._scale_action(squashed)
                log_prob = self.dist._log_prob_from_pre_tanh(
                    pre_tanh, squashed, mean, log_std
                )
            else:
                actions = self._scale_action(mean) if self.squash_output else mean
                log_prob = self.dist.log_prob(actions, mean, log_std)
        else:
            # raw_actions in [-1, 1] if squashed
            raw_actions, log_prob = self.dist.sample(mean, log_std)
            actions = (
                self._scale_action(raw_actions) if self.squash_output else raw_actions
            )

        # We don't provide a separate closed-form entropy for the squashed case.
        entropy_est = None
        return actions, log_prob, entropy_est


class DeterministicActor(nn.Module):
    """
    Deterministic actor for DDPG/TD3-style algorithms.
    Exploration is added externally via ActionNoise or StateDependentNoiseDistribution.
    """

    def __init__(
        self,
        observation_space: spaces.Space,
        action_space: spaces.Box,
        net_arch: Sequence[int],
        activation_fn: Type[nn.Module] = nn.ReLU,
        squash_output: bool = True,
        device: str = "auto",
    ) -> None:
        super().__init__()
        self.device = (
            th.device("cuda" if th.cuda.is_available() else "cpu")
            if device == "auto"
            else th.device(device)
        )

        assert isinstance(
            action_space, spaces.Box
        ), "DeterministicActor currently supports Box action spaces only."
        self.obs_space = observation_space
        self.action_space = action_space
        self.squash_output = squash_output

        obs_dim = get_flattened_obs_dim(observation_space)
        action_dim = int(np.prod(action_space.shape))

        self.net = create_mlp(
            input_dim=obs_dim,
            output_dim=action_dim,
            hidden_dims=list(net_arch),
            activation_fn=activation_fn,
            output_activation=nn.Tanh if squash_output else None,
        )

        low = th.as_tensor(action_space.low, dtype=th.float32, device=self.device)
        high = th.as_tensor(action_space.high, dtype=th.float32, device=self.device)
        self.register_buffer("action_low", low)
        self.register_buffer("action_high", high)

        self.to(self.device)

    def _scale_action(self, raw_action: th.Tensor) -> th.Tensor:
        return (
            self.action_low
            + (self.action_high - self.action_low) * (raw_action + 1.0) / 2.0
        )

    def _process_obs(self, obs: th.Tensor | np.ndarray) -> th.Tensor:
        if not isinstance(obs, th.Tensor):
            obs = th.as_tensor(obs, dtype=th.float32, device=self.device)
        else:
            obs = obs.to(self.device)
        return obs.view(obs.shape[0], -1)

    def forward(self, obs: th.Tensor | np.ndarray) -> th.Tensor:
        obs_flat = self._process_obs(obs)
        raw_action = self.net(obs_flat)
        return self._scale_action(raw_action)


class DiffusionActor(nn.Module):
    """
    Diffusion-based Actor for continuous actions.

    This actor uses a Denoising Diffusion Probabilistic Model (DDPM) to generate actions.
    It wraps a DiffusionDistribution (nn.Module)
    to provide a standard .sample() interface compatible with RL algorithms.

    Key Characteristics:
    1. No mean/log_std outputs; actions are generated via iterative denoising.
    2. Computationally heavier than Gaussian actors (T forward passes per step).
    3. log_prob is intractable and returns zeros (placeholder).

    Usage:
        Suitable for Behavior Cloning (BC) or algorithms that do not strictly
        require exact log-probabilities for policy gradients (or use approximations).
    """

    def __init__(
        self,
        observation_space: spaces.Space,
        action_space: spaces.Box,
        net_arch: Sequence[int],
        activation_fn: Type[nn.Module] = nn.ReLU,
        device: str = "auto",
        # Diffusion specific params
        timesteps: int = 100,
        schedule_type: str = 'cosine',
        cond_encoder_cls: Type[nn.Module] | None = None,
        reverse_encoder_cls: Type[nn.Module] | None = None,
        time_preprocess_cls: Type[nn.Module] = FourierFeatures,
        clip_sampler: bool = True,
        sample_temperature: float = 1.0,
        # Distribution type: 'diffusion' or 'hessian'
        distribution_type: str = 'diffusion',
        # SPD preconditioner parameters
        predict_sigma: bool = False,
        sigma_min_diag: float = 1e-4,
        use_precond_sampler: bool = False,
        # Sigma* diagonal parameters
        predict_sigma_diag: bool = False,
        sigma_diag_min: float = 1e-3,
        sigma_diag_max: float = 10.0,
    ):
        super().__init__()

        self.device = (
            th.device("cuda" if th.cuda.is_available() else "cpu")
            if device == "auto"
            else th.device(device)
        )

        assert isinstance(
            action_space, spaces.Box
        ), "DiffusionActor currently supports Box action spaces only."

        self.obs_space = observation_space
        self.action_space = action_space
        self.timesteps = timesteps
        self.sample_temperature = sample_temperature
        self.clip_sampler = clip_sampler
        self.distribution_type = distribution_type
        self.predict_sigma = predict_sigma
        self.sigma_min_diag = sigma_min_diag
        self.use_precond_sampler = use_precond_sampler
        self.predict_sigma_diag = predict_sigma_diag
        self.sigma_diag_min = sigma_diag_min
        self.sigma_diag_max = sigma_diag_max

        obs_dim = get_flattened_obs_dim(observation_space)
        action_dim = int(np.prod(action_space.shape))

        # ---------------------------------------------------------
        # 1. Define Sub-Modules for the Diffusion Model
        # ---------------------------------------------------------
        # If user doesn't provide custom encoders, we create simple MLP defaults
        # Note: In a real scenario, you might want more complex architectures here.

        if cond_encoder_cls is None:
            # Default Condition Encoder: Time Embedding -> Feature
            # Input: time_features (from Fourier), Output: hidden_dim
            # We need to know the output dimension of time_preprocess
            # For default FourierFeatures, output_size=64
            time_feat_dim = 64
            cond_out_dim = net_arch[-1] if net_arch else 256
            class DefaultCondEncoder(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.net = create_mlp(
                        input_dim=time_feat_dim,
                        output_dim=cond_out_dim,
                        hidden_dims=list(net_arch),
                        activation_fn=activation_fn
                    )
                def forward(self, x): return self.net(x)
            cond_encoder_cls = DefaultCondEncoder

        if reverse_encoder_cls is None:
            # Default Reverse Encoder (The backbone / MLP core)
            # Input: [action_dim + obs_dim + cond_dim]
            # Output: hidden_dim (shared features for eps_head and sigma_head)
            cond_out_dim = net_arch[-1] if net_arch else 256
            reverse_input_dim = action_dim + obs_dim + cond_out_dim
            hidden_dim = net_arch[-1] if net_arch else 256

            class DefaultReverseEncoder(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.net = create_mlp(
                        input_dim=reverse_input_dim,
                        output_dim=hidden_dim,  # Output hidden features, not action_dim
                        hidden_dims=list(net_arch),
                        activation_fn=activation_fn
                    )
                def forward(self, x): return self.net(x)
            reverse_encoder_cls = DefaultReverseEncoder

        # ---------------------------------------------------------
        # 2. Instantiate the Core Diffusion Model (nn.Module)
        # ---------------------------------------------------------
        if distribution_type == 'diffusion':
            distribution_cls = DiffusionDistribution
        elif distribution_type == 'hessian':
            distribution_cls = HessianDistribution
        else:
            raise ValueError(f"Unknown distribution_type: {distribution_type}. "
                           f"Must be 'diffusion' or 'hessian'.")

        # Determine hidden_dim for the backbone output
        hidden_dim = net_arch[-1] if net_arch else 256

        self.diffusion_model = distribution_cls(
            cond_encoder_cls=cond_encoder_cls,
            reverse_encoder_cls=reverse_encoder_cls,
            time_preprocess_cls=time_preprocess_cls,
            action_dim=action_dim,
            timesteps=timesteps,
            schedule_type=schedule_type,
            clip_sampler=clip_sampler,
            device=str(self.device),
            predict_sigma=predict_sigma,
            sigma_min_diag=sigma_min_diag,
            hidden_dim=hidden_dim,
            predict_sigma_diag=predict_sigma_diag,
            sigma_diag_min=sigma_diag_min,
            sigma_diag_max=sigma_diag_max,
        )

        # ---------------------------------------------------------
        # 3. Set dist to the same model (for compatibility)
        # ---------------------------------------------------------
        self.dist = self.diffusion_model

        # ---------------------------------------------------------
        # 4. Action Space Rescaling Buffers
        # ---------------------------------------------------------
        low = th.as_tensor(action_space.low, dtype=th.float32, device=self.device)
        high = th.as_tensor(action_space.high, dtype=th.float32, device=self.device)
        self.register_buffer("action_low", low)
        self.register_buffer("action_high", high)

        self.to(self.device)

    def _scale_action(self, action: th.Tensor) -> th.Tensor:
        """
        Map actions in [-1, 1] to Box(low, high).
        Assumes input action is already clipped to [-1, 1] (handled by dist.sample).
        """
        return (
            self.action_low
            + (self.action_high - self.action_low) * (action + 1.0) / 2.0
        )

    def _process_obs(self, obs: th.Tensor | np.ndarray) -> th.Tensor:
        if not isinstance(obs, th.Tensor):
            obs = th.as_tensor(obs, dtype=th.float32, device=self.device)
        else:
            obs = obs.to(self.device)
        return obs.view(obs.shape[0], -1)

    def forward(
        self,
        obs: th.Tensor | np.ndarray,
        deterministic: bool = False,
        override_timesteps: Optional[int] = None,
        use_precond_sampler: Optional[bool] = None,
        use_sigma_temperature: Optional[bool] = None,
    ) -> tuple[th.Tensor, th.Tensor, Optional[th.Tensor]]:
        """
        :param obs: Batch of observations.
        :param deterministic:
            For Diffusion, 'deterministic' usually means reducing noise temperature
            or using fewer steps. True full determinism requires T->infinity or DDIM.
            Here, if True, we set temperature to near 0.
        :param override_timesteps: Optional override for sampling steps.
        :param use_precond_sampler: If True, use Σ*(x,a) preconditioned DDPM sampling.
            Falls back to self.use_precond_sampler if None.
        :param use_sigma_temperature: If True, use Σ*_diag as anisotropic temperature.
            Falls back to self.predict_sigma_diag if None.
        :return: (actions, log_prob, entropy)
        """
        obs_flat = self._process_obs(obs)

        # Handle deterministic mode by adjusting temperature
        temp = 1e-6 if deterministic else self.sample_temperature

        # Determine whether to use preconditioned sampler
        precond = self.use_precond_sampler if use_precond_sampler is None else use_precond_sampler

        # Determine whether to use sigma temperature
        sigma_temp = self.predict_sigma_diag if use_sigma_temperature is None else use_sigma_temperature

        # Sample actions
        actions_normalized, log_prob_placeholder = self.dist.sample(
            observations=obs_flat,
            sample_temperature=temp,
            override_timesteps=override_timesteps,
            use_precond_sampler=precond,
            use_sigma_temperature=sigma_temp,
        )

        # Rescale to environment bounds
        actions = self._scale_action(actions_normalized)

        # Entropy is not tractable for Diffusion
        entropy_est = None

        return actions, log_prob_placeholder, entropy_est

    def log_prob(
        self,
        obs: th.Tensor | np.ndarray,
        actions: th.Tensor | np.ndarray
    ) -> th.Tensor:
        """
        Returns a placeholder zero tensor.
        Exact log-probability for diffusion policies is computationally expensive
        (requires variational bounds) and typically not used in standard online RL loops.
        """
        batch_size = actions.shape[0] if isinstance(actions, th.Tensor) else len(actions)
        return th.zeros(batch_size, 1, device=self.device)

    def get_diffusion_model(self) -> nn.Module:
        """Access the underlying nn.Module for training or saving."""
        return self.diffusion_model
