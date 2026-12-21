# models/noise.py
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional, Union

import numpy as np
import torch as th


class ActionNoise(ABC):
    """
    Base class for action noise used in DDPG/TD3-style algorithms.
    """

    @abstractmethod
    def __call__(self) -> np.ndarray:
        pass

    def reset(self) -> None:
        """
        Reset any internal state (for stateful noise like OU).
        """
        return


class GaussianActionNoise(ActionNoise):
    """
    Simple i.i.d. Gaussian noise: N(mu, sigma^2).
    """

    def __init__(self, mean: np.ndarray, sigma: np.ndarray) -> None:
        self.mean = np.array(mean, dtype=float)
        self.sigma = np.array(sigma, dtype=float)

    def __call__(self) -> np.ndarray:
        return np.random.normal(self.mean, self.sigma)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"GaussianActionNoise(mean={self.mean}, sigma={self.sigma})"


class OrnsteinUhlenbeckActionNoise(ActionNoise):
    """
    OU noise as in the original DDPG paper.
    dx_t = theta * (mu - x_t) dt + sigma dW_t
    """

    def __init__(
        self,
        mean: np.ndarray,
        sigma: np.ndarray,
        theta: float = 0.15,
        dt: float = 1e-2,
        x0: Optional[np.ndarray] = None,
    ) -> None:
        self.mean = np.array(mean, dtype=float)
        self.sigma = np.array(sigma, dtype=float)
        self.theta = float(theta)
        self.dt = float(dt)
        self.x_prev = (
            np.zeros_like(self.mean) if x0 is None else np.array(x0, dtype=float)
        )

    def __call__(self) -> np.ndarray:
        noise = np.random.normal(size=self.mean.shape)
        dx = (
            self.theta * (self.mean - self.x_prev) * self.dt
            + self.sigma * np.sqrt(self.dt) * noise
        )
        self.x_prev = self.x_prev + dx
        return self.x_prev

    def reset(self) -> None:
        self.x_prev = np.zeros_like(self.mean)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"OrnsteinUhlenbeckActionNoise(mean={self.mean}, sigma={self.sigma}, "
            f"theta={self.theta}, dt={self.dt})"
        )


class VectorizedActionNoise(ActionNoise):
    def __init__(self, base_noise: ActionNoise, n_envs: int):
        self.noises = [
            base_noise.__class__(**base_noise.__dict__) for _ in range(n_envs)
        ]
        self.n_envs = n_envs

    def __call__(self) -> np.ndarray:
        return np.stack([n() for n in self.noises], axis=0)

    def reset(self, indices=None) -> None:
        if indices is None:
            for n in self.noises:
                n.reset()
        else:
            for i in indices:
                self.noises[i].reset()


class HessianActionNoise(ActionNoise):
    """
    Hessian-based adaptive action noise.

    Adjusts noise magnitude based on Q-function curvature:
    - Higher noise in directions with flat curvature (more exploration)
    - Lower noise in directions with steep curvature (more precision)

    Uses Fisher information matrix to approximate Hessian diagonal.
    """

    def __init__(
        self,
        model,
        action_dim: int,
        base_sigma: float = 0.2,
        hessian_scale: float = 1.0,
        min_sigma: float = 0.05,
        max_sigma: float = 0.5,
        regularization: float = 1e-3,
        use_target_critic: bool = True,
    ) -> None:
        """
        Args:
            model: ActorQCriticModel instance
            action_dim: Dimension of action space
            base_sigma: Base noise standard deviation
            hessian_scale: Scaling factor for Hessian-based adjustment
            min_sigma: Minimum allowed sigma
            max_sigma: Maximum allowed sigma
            regularization: Small value to avoid division by zero
            use_target_critic: Whether to use target critic for Hessian computation
        """
        self.model = model
        self.action_dim = action_dim
        self.base_sigma = float(base_sigma)
        self.hessian_scale = float(hessian_scale)
        self.min_sigma = float(min_sigma)
        self.max_sigma = float(max_sigma)
        self.regularization = float(regularization)
        self.use_target_critic = bool(use_target_critic)

        # Cache for efficiency
        self.last_obs = None
        self.last_actions = None
        self.last_hessian = None

        # Default mean is zero
        self.mean = np.zeros(action_dim, dtype=float)

    def compute_hessian_diag(
        self,
        obs: Union[th.Tensor, np.ndarray],
        actions: Union[th.Tensor, np.ndarray]
    ) -> np.ndarray:
        """
        Compute approximate Hessian diagonal using Fisher information.

        Args:
            obs: State tensor [batch, obs_dim]
            actions: Action tensor [batch, action_dim]

        Returns:
            hessian_diag: Approximate Hessian diagonal [batch, action_dim]
        """
        # Convert to tensors if needed
        if not isinstance(obs, th.Tensor):
            obs = th.as_tensor(obs, dtype=th.float32, device=self.model.device)
        if not isinstance(actions, th.Tensor):
            actions = th.as_tensor(actions, dtype=th.float32, device=self.model.device)

        # Ensure actions require gradient
        actions = actions.detach().requires_grad_(True)

        # Compute Q-values
        if self.use_target_critic:
            q_values = self.model.target_q_values(obs, actions)
        else:
            q_values = self.model.q_values(obs, actions)

        # Use first critic for Hessian computation
        q = q_values[0]

        # Compute gradient ∇Q/∂a
        grad_q = th.autograd.grad(q.sum(), actions, create_graph=False, retain_graph=False)[0]

        # Fisher information approximation: F ≈ (∇Q)^2
        fisher_diag = grad_q ** 2

        # Inverse Fisher gives Hessian approximation
        # Small curvature (flat) -> small fisher -> large hessian_approx -> more noise
        # Large curvature (steep) -> large fisher -> small hessian_approx -> less noise
        hessian_approx = 1.0 / (fisher_diag + self.regularization)

        return hessian_approx.detach().cpu().numpy()

    def __call__(
        self,
        obs: Optional[Union[th.Tensor, np.ndarray]] = None,
        actions: Optional[Union[th.Tensor, np.ndarray]] = None,
    ) -> np.ndarray:
        """
        Generate adaptive noise based on Hessian.

        Args:
            obs: Optional state tensor for Hessian computation
            actions: Optional action tensor for Hessian computation

        Returns:
            noise: Adaptive Gaussian noise [action_dim]
        """
        # If no state/action provided, use cached Hessian or fallback
        if obs is None or actions is None:
            if self.last_hessian is not None:
                hessian_diag = self.last_hessian
            else:
                # Fallback to isotropic Gaussian
                return np.random.normal(self.mean, self.base_sigma)
        else:
            # Compute new Hessian
            hessian_diag = self.compute_hessian_diag(obs, actions)

            # Update cache (use mean over batch)
            self.last_obs = obs
            self.last_actions = actions
            self.last_hessian = hessian_diag.mean(axis=0) if hessian_diag.ndim > 1 else hessian_diag

        # Ensure hessian_diag is 1D
        if hessian_diag.ndim > 1:
            hessian_diag = hessian_diag.mean(axis=0)

        # Normalize Hessian to have mean 1
        hessian_mean = hessian_diag.mean()
        if hessian_mean > 0:
            sigma_scale = hessian_diag / hessian_mean
        else:
            sigma_scale = np.ones_like(hessian_diag)

        # Apply scaling and bounds
        sigma = self.base_sigma * sigma_scale * self.hessian_scale
        sigma = np.clip(sigma, self.min_sigma, self.max_sigma)

        # Generate Gaussian noise
        return np.random.normal(self.mean, sigma)

    def reset(self) -> None:
        """Reset cached Hessian values."""
        self.last_obs = None
        self.last_actions = None
        self.last_hessian = None

    def __repr__(self) -> str:
        return (
            f"HessianActionNoise(action_dim={self.action_dim}, "
            f"base_sigma={self.base_sigma}, hessian_scale={self.hessian_scale}, "
            f"min_sigma={self.min_sigma}, max_sigma={self.max_sigma})"
        )
