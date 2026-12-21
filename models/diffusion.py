# models/distribution.py
from __future__ import annotations

import math
from typing import Optional, Tuple, Type, Callable

import torch as th
import torch.nn as nn
import torch.nn.functional as F
# import numpy as np



class DiagGaussianDistribution:
    """
    Diagonal Gaussian distribution for continuous actions.
    Stateless: methods take mean/log_std explicitly.
    """

    def __init__(self, action_dim: int, epsilon: float = 1e-6) -> None:
        self.action_dim = int(action_dim)
        self.epsilon = float(epsilon)

    def sample(
        self, mean: th.Tensor, log_std: th.Tensor
    ) -> tuple[th.Tensor, th.Tensor]:
        """
        Reparameterized sample: a = mean + std * eps, eps ~ N(0,I).

        Returns (actions, log_prob) with shape:
          actions: [batch, action_dim]
          log_prob: [batch, 1]
        """
        std = th.exp(log_std)
        noise = th.randn_like(mean).to(mean.device)
        actions = mean + std * noise
        log_prob = self.log_prob(actions, mean, log_std)
        return actions, log_prob

    def log_prob(
        self, actions: th.Tensor, mean: th.Tensor, log_std: th.Tensor
    ) -> th.Tensor:
        """
        Log-density of diagonal Gaussian.
        """
        var = th.exp(2.0 * log_std)
        # shape [batch, action_dim]
        log_prob = -0.5 * (
            (actions - mean) ** 2 / (var + self.epsilon)
            + 2.0 * log_std
            + math.log(2.0 * math.pi)
        )
        # sum over action dims -> [batch, 1]
        return log_prob.sum(dim=-1, keepdim=True)

    def entropy(self, log_std: th.Tensor) -> th.Tensor:
        """
        Entropy of diagonal Gaussian.
        """
        entropy_per_dim = 0.5 + 0.5 * math.log(2.0 * math.pi) + log_std
        return entropy_per_dim.sum(dim=-1, keepdim=True)


class SquashedDiagGaussianDistribution(DiagGaussianDistribution):
    """
    tanh-squashed diagonal Gaussian as used in SAC.

    All log-probs are computed in pre-tanh space and corrected by
    the log-Jacobian of tanh.
    """

    def __init__(self, action_dim: int, epsilon: float = 1e-6) -> None:
        super().__init__(action_dim, epsilon=epsilon)

    def sample(
        self, mean: th.Tensor, log_std: th.Tensor
    ) -> tuple[th.Tensor, th.Tensor]:
        std = th.exp(log_std)
        noise = th.randn_like(mean).to(mean.device)
        pre_tanh = mean + std * noise
        actions = th.tanh(pre_tanh)
        log_prob = self._log_prob_from_pre_tanh(pre_tanh, actions, mean, log_std)
        return actions, log_prob

    def log_prob(
        self, actions: th.Tensor, mean: th.Tensor, log_std: th.Tensor
    ) -> th.Tensor:
        # Invert tanh with atanh for given actions.
        eps = self.epsilon
        clipped = th.clamp(actions, -1.0 + eps, 1.0 - eps)
        pre_tanh = 0.5 * (th.log1p(clipped) - th.log1p(-clipped))
        return self._log_prob_from_pre_tanh(pre_tanh, clipped, mean, log_std)

    def _log_prob_from_pre_tanh(
        self,
        pre_tanh: th.Tensor,
        actions: th.Tensor,
        mean: th.Tensor,
        log_std: th.Tensor,
    ) -> th.Tensor:
        # Gaussian log-prob in pre-tanh space
        log_prob_gauss = super().log_prob(pre_tanh, mean, log_std)
        # log |det d tanh / du| = sum log(1 - tanh(u)^2)
        log_det_jac = th.log(1.0 - actions.pow(2) + self.epsilon).sum(
            dim=-1, keepdim=True
        )
        return log_prob_gauss - log_det_jac

    # No closed-form entropy; typically estimated from -log_prob.
    def entropy(self, log_std: th.Tensor) -> th.Tensor:
        raise NotImplementedError(
            "Entropy for squashed Gaussian is not implemented; "
            "use -log_prob estimates if needed."
        )


class StateDependentNoiseDistribution:
    """
    Minimal state-dependent noise helper, similar to SB3's.

    Intended for deterministic policies (DDPG/TD3-style) where we add
    exploratory noise that depends on a learned feature vector of the state.

    Here we implement a simple variant:

      a = tanh(mean_actions + sigma * eps),   eps ~ N(0, I)

    Log-prob/entropy are not defined (not used in deterministic algorithms).
    """

    def __init__(
        self, action_dim: int, noise_std: float = 0.1, squash: bool = True
    ) -> None:
        self.action_dim = int(action_dim)
        self.noise_std = float(noise_std)
        self.squash = bool(squash)

    def sample(self, mean_actions: th.Tensor) -> th.Tensor:
        """
        Add Gaussian noise to mean_actions (Torch tensor) and optionally tanh-squash.
        """
        noise = th.randn_like(mean_actions).to(mean_actions.device) * self.noise_std
        actions = mean_actions + noise
        if self.squash:
            actions = th.tanh(actions)
        return actions

    def log_prob(self, *args, **kwargs) -> th.Tensor:
        raise NotImplementedError(
            "StateDependentNoiseDistribution is intended for deterministic "
            "exploration; log_prob is not defined."
        )

    def entropy(self, *args, **kwargs) -> th.Tensor:
        raise NotImplementedError(
            "StateDependentNoiseDistribution is intended for deterministic "
            "exploration; entropy is not defined."
        )




def cosine_beta_schedule(timesteps: int, s: float = 0.008) -> th.Tensor:
    """
    cosine schedule
    as proposed in https://openreview.net/forum?id=-NEXDKk8gZ
    """
    steps = timesteps + 1
    t = th.linspace(0, timesteps, steps) / timesteps
    alphas_cumprod = th.cos((t + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return th.clip(betas, 0, 0.999)


def linear_beta_schedule(timesteps: int, beta_start: float = 1e-4, beta_end: float = 2e-2) -> th.Tensor:
    betas = th.linspace(beta_start, beta_end, timesteps)
    return betas


def vp_beta_schedule(timesteps: int) -> th.Tensor:
    t = th.arange(1, timesteps + 1, dtype=th.float32)
    T = timesteps
    b_max = 10.
    b_min = 0.1
    alpha = th.exp(-b_min / T - 0.5 * (b_max - b_min) * (2 * t - 1) / T ** 2)
    betas = 1 - alpha
    return betas


class FourierFeatures(nn.Module):
    """Fourier feature embedding for time or other inputs."""
    def __init__(self, output_size: int = 64, learnable: bool = True):
        super().__init__()
        self.output_size = output_size
        self.learnable = learnable

        if self.learnable:
            # Learnable weight matrix
            self.weight = nn.Parameter(th.randn(output_size // 2, 1) * 0.2)
        else:
            # Fixed frequencies (like positional encoding)
            self.register_buffer('freqs', None)

    def forward(self, x: th.Tensor) -> th.Tensor:
        # x shape: [batch, 1] or [batch, dim]
        if x.dim() == 1:
            x = x.unsqueeze(-1)  # [batch, 1]

        if self.learnable:
            # weight shape: [output_size//2, input_dim]
            f = 2 * math.pi * x @ self.weight.T  # [batch, output_size//2]
        else:
            half_dim = self.output_size // 2
            freqs = th.exp(th.arange(half_dim, dtype=th.float32) *
                             -(math.log(10000.0) / (half_dim - 1)))
            freqs = freqs.to(x.device)
            f = x * freqs.unsqueeze(0)  # [batch, half_dim]

        return th.cat([th.cos(f), th.sin(f)], dim=-1)


class DiffusionDistribution(nn.Module):
    """
    Diffusion probabilistic model for action generation.
    PyTorch equivalent of the JAX DDPM module.

    This class handles both the forward pass (noise prediction) and
    the sampling process via DDPM.

    Supports optional SPD preconditioner head (Cholesky parameterization)
    for predicting Σ*(x,a) — the optimal preconditioning matrix.

    Also supports a diagonal sigma head for predicting Σ*_diag(x,a),
    used as an anisotropic temperature in the DDPM sampler.

    Architecture:
        reverse_encoder (backbone) → hidden features of size `hidden_dim`
        eps_head: hidden_dim → action_dim  (predicts noise ε)
        sigma_head: hidden_dim → tril_dim   (predicts Cholesky factors of Σ)
        sigma_diag_head: hidden_dim → act_dim (predicts diag of Σ*)
    """
    def __init__(
        self,
        cond_encoder_cls: Type[nn.Module],
        reverse_encoder_cls: Type[nn.Module],
        time_preprocess_cls: Type[nn.Module] = FourierFeatures,
        action_dim: Optional[int] = None,
        timesteps: int = 100,
        schedule_type: str = 'cosine',
        clip_sampler: bool = True,
        device: str = 'cpu',
        # SPD preconditioner parameters
        predict_sigma: bool = False,
        sigma_min_diag: float = 1e-4,
        hidden_dim: Optional[int] = None,
        # Diagonal sigma* parameters
        predict_sigma_diag: bool = False,
        sigma_diag_min: float = 1e-3,
        sigma_diag_max: float = 10.0,
    ):
        super().__init__()
        self.cond_encoder_cls = cond_encoder_cls
        self.reverse_encoder_cls = reverse_encoder_cls
        self.time_preprocess_cls = time_preprocess_cls
        self.action_dim = action_dim
        self.timesteps = timesteps
        self.schedule_type = schedule_type
        self.clip_sampler = clip_sampler
        self.device = device
        self.predict_sigma = predict_sigma
        self.sigma_min_diag = sigma_min_diag
        self.predict_sigma_diag = predict_sigma_diag
        self.sigma_diag_min = sigma_diag_min
        self.sigma_diag_max = sigma_diag_max

        # Instantiate submodules
        self.time_preprocess = time_preprocess_cls()
        self.cond_encoder = cond_encoder_cls()
        self.reverse_encoder = reverse_encoder_cls()

        # Determine hidden dimension from reverse_encoder output
        if hidden_dim is not None:
            self.hidden_dim = hidden_dim
        elif hasattr(self.reverse_encoder, 'net') and hasattr(self.reverse_encoder.net[-1], 'out_features'):
            self.hidden_dim = self.reverse_encoder.net[-1].out_features
        else:
            self.hidden_dim = action_dim if action_dim is not None else 256

        # Epsilon prediction head: hidden_dim → action_dim
        self.eps_head = nn.Linear(self.hidden_dim, action_dim)

        # SPD preconditioner head (Cholesky parameterization): hidden_dim → tril_dim
        if self.predict_sigma:
            tril_dim = action_dim * (action_dim + 1) // 2
            self.sigma_head = nn.Linear(self.hidden_dim, tril_dim)

        # Diagonal sigma* head: hidden_dim → action_dim
        if self.predict_sigma_diag:
            self.sigma_diag_head = nn.Linear(self.hidden_dim, action_dim)

        # Precompute beta schedule
        self._setup_schedule()

        # Move to device
        self.to(device)

    def _setup_schedule(self):
        """Precompute beta schedule and related parameters."""
        if self.schedule_type == 'cosine':
            betas = cosine_beta_schedule(self.timesteps)
        elif self.schedule_type == 'linear':
            betas = linear_beta_schedule(self.timesteps)
        elif self.schedule_type == 'vp':
            betas = vp_beta_schedule(self.timesteps)
        else:
            raise ValueError(f"Unknown schedule type: {self.schedule_type}")

        # Convert to tensor and register as buffer
        self.register_buffer('betas', betas)

        # Compute alphas and alpha_hats
        alphas = 1.0 - betas
        alpha_hats = th.cumprod(alphas, dim=0)

        self.register_buffer('alphas', alphas)
        self.register_buffer('alpha_hats', alpha_hats)

    def _vec_to_cholesky(self, chol_vec: th.Tensor) -> th.Tensor:
        """Convert flat lower-triangular vector to Cholesky factor L."""
        batch_size = chol_vec.shape[0]
        L = chol_vec.new_zeros(batch_size, self.action_dim, self.action_dim)
        tril_idx = th.tril_indices(self.action_dim, self.action_dim, device=chol_vec.device)
        L[:, tril_idx[0], tril_idx[1]] = chol_vec

        # Ensure positive diagonal via softplus + min_diag
        diag_idx = th.arange(self.action_dim, device=chol_vec.device)
        L[:, diag_idx, diag_idx] = F.softplus(L[:, diag_idx, diag_idx]) + self.sigma_min_diag
        return L

    def _build_sigma(self, chol_vec: th.Tensor) -> th.Tensor:
        """Build SPD matrix Σ = L L^T from Cholesky vector."""
        L = self._vec_to_cholesky(chol_vec)
        sigma = L @ L.transpose(-1, -2)
        return 0.5 * (sigma + sigma.transpose(-1, -2))

    def _build_sigma_diag(self, raw_sigma_diag: th.Tensor) -> th.Tensor:
        """
        Build diagonal Σ*_diag from raw head output.
        Applies softplus + min clamp to ensure positivity.
        """
        sigma_diag = F.softplus(raw_sigma_diag) + self.sigma_diag_min
        sigma_diag = th.clamp(
            sigma_diag,
            min=self.sigma_diag_min,
            max=self.sigma_diag_max,
        )
        return sigma_diag

    def forward(
        self,
        s: th.Tensor,
        a: th.Tensor,
        time: th.Tensor,
        training: bool = False,
        return_sigma: bool = False,
        return_sigma_diag: bool = False,
    ):
        """
        Forward pass of the diffusion model.

        Args:
            s: state tensor of shape [batch, state_dim]
            a: action tensor of shape [batch, action_dim]
            time: diffusion timestep tensor of shape [batch, 1]
            training: whether in training mode
            return_sigma: if True and predict_sigma is True, also return Σ_pred
            return_sigma_diag: if True and predict_sigma_diag is True, also return Σ*_diag

        Returns:
            eps_pred: Predicted noise of shape [batch, action_dim]
            If return_sigma and predict_sigma:
                (eps_pred, sigma_pred) where sigma_pred is [batch, act_dim, act_dim]
            If return_sigma_diag and predict_sigma_diag:
                (eps_pred, sigma_diag_pred) where sigma_diag_pred is [batch, act_dim]
            If both are requested, returns (eps_pred, sigma_pred, sigma_diag_pred).
        """
        t_ff = self.time_preprocess(time)  # [batch, time_feat_dim]

        if training:
            cond = self.cond_encoder(t_ff)
            reverse_input = th.cat([a, s, cond], dim=-1)  # [batch, action_dim+state_dim+cond_dim]
            h = self.reverse_encoder(reverse_input)
        else:
            with th.no_grad():
                cond = self.cond_encoder(t_ff)
                reverse_input = th.cat([a, s, cond], dim=-1)
                h = self.reverse_encoder(reverse_input)

        eps_pred = self.eps_head(h)

        # Handle return_sigma (full matrix preconditioner)
        if return_sigma and self.predict_sigma:
            sigma_pred = self._build_sigma(self.sigma_head(h))
            if return_sigma_diag and self.predict_sigma_diag:
                sigma_diag_pred = self._build_sigma_diag(self.sigma_diag_head(h))
                return eps_pred, sigma_pred, sigma_diag_pred
            return eps_pred, sigma_pred

        # Handle return_sigma_diag (diagonal temperature)
        if return_sigma_diag and self.predict_sigma_diag:
            sigma_diag_pred = self._build_sigma_diag(self.sigma_diag_head(h))
            return eps_pred, sigma_diag_pred

        return eps_pred

    def sample(
        self,
        observations: th.Tensor,
        sample_temperature: float = 1.0,
        override_timesteps: Optional[int] = None,
        rng: Optional[th.Generator] = None,
        use_precond_sampler: bool = False,
        use_sigma_temperature: bool = False,
    ) -> Tuple[th.Tensor, th.Tensor]:
        """
        Sample actions using DDPM.

        Args:
            observations: state observations [batch, state_dim]
            sample_temperature: temperature scaling for noise
            override_timesteps: optional override for sampling steps
            rng: random number generator
            use_precond_sampler: if True, use Σ*(x,a) preconditioned sampling
            use_sigma_temperature: if True, use Σ*_diag as anisotropic temperature

        Returns:
            actions: sampled actions in [-1, 1] [batch, action_dim]
            log_prob: placeholder zeros [batch, 1]
        """
        batch_size = observations.shape[0]
        device = observations.device

        # Use override timesteps if provided
        T = override_timesteps if override_timesteps is not None else self.timesteps

        # Create random generator if not provided
        if rng is None:
            rng = th.Generator(device=device)
            rng.seed()

        # Get schedule tensors (truncate if T != self.timesteps)
        if T == self.timesteps:
            alphas = self.alphas
            alpha_hats = self.alpha_hats
            betas = self.betas
        else:
            # Recompute schedule for different T
            if self.schedule_type == 'cosine':
                betas = cosine_beta_schedule(T)
            elif self.schedule_type == 'linear':
                betas = linear_beta_schedule(T)
            elif self.schedule_type == 'vp':
                betas = vp_beta_schedule(T)
            else:
                raise ValueError(f"Unknown schedule type: {self.schedule_type}")

            alphas = 1.0 - betas
            alpha_hats = th.cumprod(alphas, dim=0)

        # Initialize with Gaussian noise
        current_x = th.randn(batch_size, self.action_dim, generator=rng, device=device)

        # Pre-allocate identity matrix for preconditioned sampling
        eye = th.eye(self.action_dim, device=device).unsqueeze(0).expand(batch_size, -1, -1)

        # Reverse diffusion process with torch.no_grad() for efficiency
        with th.no_grad():
            for time_idx in range(T - 1, -1, -1):
                time_tensor = th.full((batch_size, 1), time_idx, dtype=th.float32, device=device)

                # Predict noise (and optionally sigma / sigma_diag)
                model_out = self.forward(
                    s=observations,
                    a=current_x,
                    time=time_tensor,
                    training=False,
                    return_sigma=use_precond_sampler,
                    return_sigma_diag=use_sigma_temperature,
                )

                if use_precond_sampler and self.predict_sigma:
                    if use_sigma_temperature and self.predict_sigma_diag:
                        eps_pred, sigma_pred, sigma_diag_pred = model_out
                    else:
                        eps_pred, sigma_pred = model_out
                        sigma_diag_pred = None
                    # Symmetrize and add jitter for numerical stability
                    sigma_pred = 0.5 * (sigma_pred + sigma_pred.transpose(-1, -2))
                    sigma_pred = sigma_pred + 1e-5 * eye
                    sigma_sqrt = th.linalg.cholesky(sigma_pred)
                    # Preconditioned guidance: Σ_t @ eps_pred
                    guided_eps = th.bmm(sigma_pred, eps_pred.unsqueeze(-1)).squeeze(-1)
                elif use_sigma_temperature and self.predict_sigma_diag:
                    eps_pred, sigma_diag_pred = model_out
                    sigma_sqrt = None
                    guided_eps = eps_pred
                else:
                    eps_pred = model_out
                    sigma_sqrt = None
                    sigma_diag_pred = None
                    guided_eps = eps_pred

                # DDPM update step (mean term unchanged)
                alpha_1 = 1 / th.sqrt(alphas[time_idx])
                alpha_2 = (1 - alphas[time_idx]) / th.sqrt(1 - alpha_hats[time_idx])
                current_x = alpha_1 * (current_x - alpha_2 * guided_eps)

                # Add noise if not at final step
                if time_idx > 0:
                    z = th.randn(batch_size, self.action_dim, generator=rng, device=device)
                    if use_precond_sampler and self.predict_sigma and sigma_sqrt is not None:
                        # Preconditioned noise: chol(Σ_t) @ z
                        z = th.bmm(sigma_sqrt, z.unsqueeze(-1)).squeeze(-1)
                    elif use_sigma_temperature and self.predict_sigma_diag and sigma_diag_pred is not None:
                        # Anisotropic temperature: sqrt(Σ*_diag) * z
                        z = th.sqrt(sigma_diag_pred) * z
                    z_scaled = sample_temperature * z
                    current_x = current_x + th.sqrt(betas[time_idx]) * z_scaled

                # Clip if requested
                if self.clip_sampler:
                    current_x = th.clip(current_x, -1, 1)

        # Placeholder log probability (zeros)
        log_prob = th.zeros(batch_size, 1, device=device)

        return current_x, log_prob


def ddpm_sampler(
    actor_apply_fn: Callable,
    actor_params: dict,
    T: int,
    rng: th.Generator,
    act_dim: int,
    observations: th.Tensor,
    alphas: th.Tensor,
    alpha_hats: th.Tensor,
    betas: th.Tensor,
    sample_temperature: float = 1.0,
    clip_sampler: bool = True,
    training: bool = False,
    use_precond_sampler: bool = True,
    use_sigma_temperature: bool = False,
) -> Tuple[th.Tensor, th.Generator]:
    """
    DDPM sampling loop for action generation.

    Args:
        actor_apply_fn: function that applies the actor network
        actor_params: parameters of the actor network
        T: number of diffusion timesteps
        rng: random number generator
        act_dim: action dimension
        observations: state observations [batch, state_dim]
        alphas: α_t = 1 - β_t [T]
        alpha_hats: α̂_t = Π_{s=1}^t α_s [T]
        betas: β_t [T]
        sample_temperature: temperature scaling for noise
        clip_sampler: whether to clip actions to [-1, 1]
        training: whether in training mode
        use_precond_sampler: if True, use Σ*(x,a) preconditioned sampling
        use_sigma_temperature: if True, use Σ*_diag as anisotropic temperature

    Returns:
        actions: sampled actions [batch, act_dim]
        rng: updated random generator
    """
    batch_size = observations.shape[0]
    device = observations.device

    # Pre-allocate identity matrix for preconditioned sampling
    eye = th.eye(act_dim, device=device).unsqueeze(0).expand(batch_size, -1, -1)

    # Initialize with Gaussian noise
    current_x = th.randn(batch_size, act_dim, generator=rng, device=device)

    # Reverse diffusion process
    for time in range(T - 1, -1, -1):
        time_tensor = th.full((batch_size, 1), time, dtype=th.float32, device=device)

        # Predict noise (and optionally sigma / sigma_diag)
        model_out = actor_apply_fn(
            actor_params,
            observations, current_x,
            time_tensor, training=training,
            return_sigma=use_precond_sampler,
            return_sigma_diag=use_sigma_temperature,
        )

        if use_precond_sampler:
            if use_sigma_temperature:
                eps_pred, sigma_pred, sigma_diag_pred = model_out
            else:
                eps_pred, sigma_pred = model_out
                sigma_diag_pred = None
            # Symmetrize and add jitter for numerical stability
            sigma_pred = 0.5 * (sigma_pred + sigma_pred.transpose(-1, -2))
            sigma_pred = sigma_pred + 1e-5 * eye
            sigma_sqrt = th.linalg.cholesky(sigma_pred)
            # Preconditioned guidance: Σ_t @ eps_pred
            guided_eps = th.bmm(sigma_pred, eps_pred.unsqueeze(-1)).squeeze(-1)
        elif use_sigma_temperature:
            eps_pred, sigma_diag_pred = model_out
            sigma_sqrt = None
            guided_eps = eps_pred
        else:
            eps_pred = model_out
            sigma_sqrt = None
            sigma_diag_pred = None
            guided_eps = eps_pred

        # DDPM update step (mean term unchanged)
        alpha_1 = 1 / th.sqrt(alphas[time])
        alpha_2 = (1 - alphas[time]) / th.sqrt(1 - alpha_hats[time])
        current_x = alpha_1 * (current_x - alpha_2 * guided_eps)

        # Add noise if not at final step
        if time > 0:
            z = th.randn(batch_size, act_dim, generator=rng, device=device)
            if use_precond_sampler and sigma_sqrt is not None:
                # Preconditioned noise: chol(Σ_t) @ z
                z = th.bmm(sigma_sqrt, z.unsqueeze(-1)).squeeze(-1)
            elif use_sigma_temperature and sigma_diag_pred is not None:
                # Anisotropic temperature: sqrt(Σ*_diag) * z
                z = th.sqrt(sigma_diag_pred) * z
            z_scaled = sample_temperature * z
            current_x = current_x + th.sqrt(betas[time]) * z_scaled

        # Clip if requested
        if clip_sampler:
            current_x = th.clip(current_x, -1, 1)
    return current_x, rng


class HessianDistribution(nn.Module):
    """
    Hessian-based diffusion distribution with modified noise scaling.

    This class modifies the DDPM sampling process by adjusting the noise scaling
    based on the predicted epsilon and alpha values:

    z_scaled = max(0.1, 1 - (1 - alphas[time_idx])/2 * eps_pred) * z
    current_x = current_x + sqrt(betas[time_idx]/alphas[time_idx]) * z_scaled
    """
    def __init__(
        self,
        cond_encoder_cls: Type[nn.Module],
        reverse_encoder_cls: Type[nn.Module],
        time_preprocess_cls: Type[nn.Module] = FourierFeatures,
        action_dim: Optional[int] = None,
        timesteps: int = 100,
        schedule_type: str = 'cosine',
        clip_sampler: bool = True,
        device: str = 'cpu',
    ):
        super().__init__()
        self.cond_encoder_cls = cond_encoder_cls
        self.reverse_encoder_cls = reverse_encoder_cls
        self.time_preprocess_cls = time_preprocess_cls
        self.action_dim = action_dim
        self.timesteps = timesteps
        self.schedule_type = schedule_type
        self.clip_sampler = clip_sampler
        self.device = device

        # Instantiate submodules
        self.time_preprocess = time_preprocess_cls()
        self.cond_encoder = cond_encoder_cls()
        self.reverse_encoder = reverse_encoder_cls()

        # Precompute beta schedule
        self._setup_schedule()

        # Move to device
        self.to(device)

    def _setup_schedule(self):
        """Precompute beta schedule and related parameters."""
        if self.schedule_type == 'cosine':
            betas = cosine_beta_schedule(self.timesteps)
        elif self.schedule_type == 'linear':
            betas = linear_beta_schedule(self.timesteps)
        elif self.schedule_type == 'vp':
            betas = vp_beta_schedule(self.timesteps)
        else:
            raise ValueError(f"Unknown schedule type: {self.schedule_type}")

        # Convert to tensor and register as buffer
        self.register_buffer('betas', betas)

        # Compute alphas and alpha_hats
        alphas = 1.0 - betas
        alpha_hats = th.cumprod(alphas, dim=0)

        self.register_buffer('alphas', alphas)
        self.register_buffer('alpha_hats', alpha_hats)

    def forward(
        self,
        s: th.Tensor,
        a: th.Tensor,
        time: th.Tensor,
        training: bool = False,
    ) -> th.Tensor:
        """
        Forward pass of the diffusion model.

        Args:
            s: state tensor of shape [batch, state_dim]
            a: action tensor of shape [batch, action_dim]
            time: diffusion timestep tensor of shape [batch, 1]
            training: whether in training mode

        Returns:
            Predicted noise of shape [batch, action_dim]
        """
        t_ff = self.time_preprocess(time)  # [batch, time_feat_dim]

        if training:
            cond = self.cond_encoder(t_ff)
            reverse_input = th.cat([a, s, cond], dim=-1)  # [batch, action_dim+state_dim+cond_dim]
            return self.reverse_encoder(reverse_input)
        else:
            with th.no_grad():
                cond = self.cond_encoder(t_ff)
                reverse_input = th.cat([a, s, cond], dim=-1)
                return self.reverse_encoder(reverse_input)

    def sample(
        self,
        observations: th.Tensor,
        sample_temperature: float = 1.0,
        override_timesteps: Optional[int] = None,
        rng: Optional[th.Generator] = None,
    ) -> Tuple[th.Tensor, th.Tensor]:
        """
        Sample actions using modified DDPM with Hessian-based noise scaling.

        Args:
            observations: state observations [batch, state_dim]
            sample_temperature: temperature scaling for noise (still used as base scaling)
            override_timesteps: optional override for sampling steps
            rng: random number generator

        Returns:
            actions: sampled actions in [-1, 1] [batch, action_dim]
            log_prob: placeholder zeros [batch, 1]
        """
        batch_size = observations.shape[0]
        device = observations.device

        # Use override timesteps if provided
        T = override_timesteps if override_timesteps is not None else self.timesteps

        # Create random generator if not provided
        if rng is None:
            rng = th.Generator(device=device)
            rng.seed()

        # Get schedule tensors (truncate if T != self.timesteps)
        if T == self.timesteps:
            alphas = self.alphas
            alpha_hats = self.alpha_hats
            betas = self.betas
        else:
            # Recompute schedule for different T
            if self.schedule_type == 'cosine':
                betas = cosine_beta_schedule(T)
            elif self.schedule_type == 'linear':
                betas = linear_beta_schedule(T)
            elif self.schedule_type == 'vp':
                betas = vp_beta_schedule(T)
            else:
                raise ValueError(f"Unknown schedule type: {self.schedule_type}")

            alphas = 1.0 - betas
            alpha_hats = th.cumprod(alphas, dim=0)

        # Initialize with Gaussian noise
        current_x = th.randn(batch_size, self.action_dim, generator=rng, device=device)

        # Reverse diffusion process
        for time_idx in range(T - 1, -1, -1):
            time_tensor = th.full((batch_size, 1), time_idx, dtype=th.float32, device=device)

            # Predict noise
            eps_pred = self.forward(
                s=observations,
                a=current_x,
                time=time_tensor,
                training=False
            )

            # DDPM update step
            alpha_1 = 1 / th.sqrt(alphas[time_idx])
            alpha_2 = (1 - alphas[time_idx]) / th.sqrt(1 - alpha_hats[time_idx])
            current_x = alpha_1 * (current_x - alpha_2 * eps_pred)

            # ---- NEW: Fisher-based adaptive sigma ----
            if time_idx > 0:
                z = th.randn_like(current_x)
                grad = -eps_pred

                # ---- normalize ----
                grad_norm = th.norm(grad, dim=-1, keepdim=True) + 1e-6
                grad_unit = grad / grad_norm

                # ---- Fisher ----
                lambda_reg = 1e-3
                sigma_fisher = 1.0 / th.sqrt(grad**2 + lambda_reg)

                # ---- trust region ----
                sigma_trust = 1 / (1 + grad_norm)

                # ---- combine ----
                sigma = sigma_fisher * sigma_trust

                # ---- normalize ----
                sigma = sigma / (sigma.mean(dim=-1, keepdim=True) + 1e-6)
                sigma = th.clamp(sigma, 0.05, 3.0)

                # temperature
                sigma = sample_temperature * sigma

                # apply noise
                current_x = current_x + th.sqrt(betas[time_idx]) * sigma * z

            # Clip if requested
            if self.clip_sampler:
                current_x = th.clip(current_x, -1, 1)

        # Placeholder log probability (zeros)
        log_prob = th.zeros(batch_size, 1, device=device)

        return current_x, log_prob
