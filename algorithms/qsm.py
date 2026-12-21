from typing import Union, Optional, Type
import numpy as np
import torch as th
import torch.nn.functional as F

from common.utils import get_action_dim
from environment.base import ContinuousEnv
from models.base import Model
from .off_policy import OffPolicyAlgorithm
from common.schedules import Schedule, cosine_schedule, make_schedule
from common.buffers import ReplayBatch
from models.noise import ActionNoise, GaussianActionNoise
from models.diffusion_actor_critic import ActorQCriticModel


def huber_loss(x, delta=0.1):
    """
    Huber loss over a vector x (elementwise), summed over dimensions.
    Supports both numpy arrays and PyTorch tensors.
    """
    if hasattr(x, 'device'):  # PyTorch tensor
        abs_x = th.abs(x)
        quadratic = 0.5 * x ** 2
        linear = delta * (abs_x - 0.5 * delta)
        return th.where(abs_x <= delta, quadratic, linear).sum(-1)  # sum over feature dim
    else:  # numpy array
        abs_x = np.abs(x)
        quadratic = 0.5 * x ** 2
        linear = delta * (abs_x - 0.5 * delta)
        return np.where(abs_x <= delta, quadratic, linear).sum(-1)  # sum over feature dim


class QSM(OffPolicyAlgorithm):
    """
    Discrete-time Q-Score Matching algorithm.

    This is the discrete-time version of CTQSM, using standard Bellman equation
    instead of continuous-time Bellman equation.
    """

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
        # QSM specific hyperparameters
        tau: float = 0.005,  # Target network update rate
        # Diffusion-specific hyperparameters
        diffusion_timesteps: int = 5,
        diffusion_schedule: str = "vp",
        diffusion_temperature: float = 1.0,
        clip_sampler: bool = True,
        # Q-gradient guidance scale
        M_q: float = 520,
        # Target smoothing (like TD3)
        target_policy_noise: float = 0.2,
        target_noise_clip: float = 0.5,
        target_action_noise: Optional[ActionNoise] = None,
        # Independent actor/critic learning rates (like ScoreMatching)
        actor_lr: Optional[Union[float, Schedule]] = None,
        critic_lr: Optional[Union[float, Schedule]] = None,
        # Cosine decay steps for actor (like ScoreMatching)
        actor_lr_decay_steps: Optional[int] = None,
        **kwargs,  # Accept additional arguments to be compatible with hyperparameter tables
    ) -> None:
        # Ensure model_kwargs includes diffusion parameters
        if model_kwargs is None:
            model_kwargs = {}

        # Add diffusion parameters to model_kwargs if not already present
        if 'diffusion_timesteps' not in model_kwargs:
            model_kwargs['diffusion_timesteps'] = diffusion_timesteps
        if 'diffusion_schedule_type' not in model_kwargs:
            model_kwargs['diffusion_schedule_type'] = diffusion_schedule
        if 'diffusion_sample_temperature' not in model_kwargs:
            model_kwargs['diffusion_sample_temperature'] = diffusion_temperature
        if 'diffusion_clip_sampler' not in model_kwargs:
            model_kwargs['diffusion_clip_sampler'] = clip_sampler
        # Ensure actor_type is diffusion
        if 'actor_type' not in model_kwargs:
            model_kwargs['actor_type'] = 'diffusion'

        # If model is a string "ActorQCriticModel", replace with the imported class
        if model == "ActorQCriticModel":
            model = ActorQCriticModel
        if 'predict_sigma' not in model_kwargs:
            model_kwargs['predict_sigma'] = False



        # Filter kwargs to only include parameters accepted by OffPolicyAlgorithm
        accepted_kwargs = {
            'env', 'model', 'model_kwargs', 'device', 'seed', 'gamma',
            'buffer_size', 'learning_rate', 'batch_size', 'train_freq',
            'gradient_steps', 'learning_starts', 'action_noise'
        }

        # Remove any kwargs that are already passed as explicit arguments
        filtered_kwargs = {}
        for key, value in kwargs.items():
            if key not in accepted_kwargs:
                # Silently ignore unexpected parameters from hyperparameter tables
                continue
            filtered_kwargs[key] = value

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

        # Check if model supports diffusion
        if not hasattr(self.model.actor, 'diffusion_model'):
            raise ValueError(
                "QSM requires a model with diffusion actor (e.g., ActorQCriticModel with actor_type='diffusion')."
            )

        self.tau = float(tau)
        self.diffusion_timesteps = int(diffusion_timesteps)
        self.diffusion_schedule = diffusion_schedule
        self.diffusion_temperature = float(diffusion_temperature)
        self.clip_sampler = bool(clip_sampler)
        self.M_q = float(M_q)

        # Target smoothing for critic updates (like TD3)
        self.target_noise_clip = float(target_noise_clip)

        if target_action_noise is None:
            # Default to Gaussian noise for target smoothing
            action_dim = get_action_dim(self.env.action_space)
            self.target_action_noise = GaussianActionNoise(
                mean=np.zeros(action_dim),
                sigma=target_policy_noise * np.ones(action_dim),
            )
        else:
            self.target_action_noise = target_action_noise

        # Setup learning rates for actor and critic
        # If actor_lr/critic_lr are explicitly provided, use them;
        # otherwise fall back to the shared learning_rate
        if actor_lr is not None:
            self.actor_lr_schedule = make_schedule(actor_lr)
        else:
            self.actor_lr_schedule = self.lr_schedule

        if critic_lr is not None:
            self.critic_lr_schedule = make_schedule(critic_lr)
        else:
            self.critic_lr_schedule = self.lr_schedule

        # If actor_lr_decay_steps is set, wrap actor_lr with cosine decay
        if actor_lr_decay_steps is not None and actor_lr is not None:
            base_actor_lr = float(actor_lr) if not callable(actor_lr) else 3e-4
            self.actor_lr_schedule = cosine_schedule(base_actor_lr, final_ratio=0.0)

        # Optimizers
        self.actor_optimizer = th.optim.Adam(
            self.model.actor_parameters, lr=self.actor_lr_schedule(1.0)
        )
        self.critic_optimizer = th.optim.Adam(
            self.model.critic_parameters, lr=self.critic_lr_schedule(1.0)
        )
        self.optimizers = [self.actor_optimizer, self.critic_optimizer]

    def _policy_act(self, obs: np.ndarray, deterministic: bool = False) -> np.ndarray:
        """
        Sample actions using diffusion model.

        Args:
            obs: observation array
            deterministic: if True, use mean action (not implemented for diffusion)

        Returns:
            actions: sampled actions
        """
        obs_t = th.as_tensor(obs, device=self.device).float()
        single = obs_t.ndim == 1
        if single:
            obs_t = obs_t.unsqueeze(0)  # (1, obs_dim)

        with th.no_grad():
            # Use actor to sample actions (which internally uses diffusion model)
            actions, _, _ = self.model.actor(
                obs_t,
                deterministic=deterministic,
                override_timesteps=self.diffusion_timesteps,
            )

        actions_np = actions.detach().cpu().numpy()
        return actions_np[0] if single else actions_np

    def train(self, gradient_steps: int, batch_size: int) -> None:
        """
        Perform one training step with gradient_steps iterations.

        Uses discrete-time Bellman equation instead of continuous-time.
        """
        for _ in range(gradient_steps):
            batch: ReplayBatch = self.replay_buffer.sample(batch_size)

            obs = batch.observations
            actions = batch.actions
            next_obs = batch.next_observations
            rewards = batch.rewards
            dones = batch.dones

            # 在 critic 更新开始时，为每个样本随机采样一个时间步
            time = th.randint(0, self.diffusion_timesteps, (batch_size, 1), device=self.device)

            # 用原始动作（batch.actions）计算 eps_pred
            with th.no_grad():
                eps_pred = self.model.actor.diffusion_model(
                    s=obs,
                    a=actions,               # 原始动作，不是加噪动作
                    time=time,
                    training=False,           # 不计算梯度，因为 critic 更新时不更新 actor
                    return_sigma=False,  # 使用原始 DDPM，不加 sigma_pred
                )
                eps_pred_norm = huber_loss(eps_pred)  # 对动作维度求和，得到 (batch_size,)
                # 重塑为 [batch_size, 1] 以匹配其他张量
                eps_pred_norm = eps_pred_norm.view(-1, 1)

            ## Critic update (discrete-time Bellman)
            with th.no_grad():
                # Generate next actions using diffusion model
                next_actions, _, _ = self.model.actor(
                    next_obs,
                    deterministic=False,
                    override_timesteps=self.diffusion_timesteps,
                )

                # Add target smoothing noise (like TD3)
                # noise = self.target_action_noise()
                # noise = th.as_tensor(noise, dtype=th.float32, device=self.device)
                # noise = noise.clamp(-self.target_noise_clip, self.target_noise_clip)

                # action_low = th.from_numpy(self.env.action_space.low).to(self.device)
                # action_high = th.from_numpy(self.env.action_space.high).to(self.device)
                # next_actions = (next_actions + noise).clamp(action_low, action_high)
                noise = th.normal(mean=0.0, std=0.1, size=next_actions.shape, device=self.device)
                next_actions = (next_actions + noise).clamp(-1, 1)

                # Compute Q_target(s', a')
                q_target_next = self.model.target_min_q(next_obs, next_actions)

                # Discrete-time Bellman target: r - 1/(2*M_q) * eps_pred_norm + gamma * (1-done) * Q(s', a')
                # 确保所有张量形状为 [batch_size, 1] 以避免广播问题
                if rewards.dim() == 1:
                    rewards = rewards.view(-1, 1)
                if dones.dim() == 1:
                    dones = dones.view(-1, 1)
                if q_target_next.dim() == 1:
                    q_target_next = q_target_next.view(-1, 1)

                q_target = rewards  + self.gamma * (1 - dones) * q_target_next

            # Calculate critic loss
            current_q_list = self.model.q_values(obs, actions)
            critic_loss = sum(F.mse_loss(q, q_target) for q in current_q_list)

            self.critic_optimizer.zero_grad()
            critic_loss.backward()
            self.critic_optimizer.step()

            self.logger.record("train/critic_loss", critic_loss.item())

            ## Actor update (diffusion with Q-gradient guidance)
            # Freeze critic parameters for actor update
            for p in self.model.critic_parameters:
                p.requires_grad = False

            # Sample random timesteps for diffusion training
            batch_size = obs.shape[0]
            time = th.randint(0, self.diffusion_timesteps, (batch_size, 1), device=self.device).float()

            # Sample noise for forward process
            noise_sample = th.randn_like(actions)

            # Forward process: create noisy actions
            alpha_hats = self.model.actor.diffusion_model.alpha_hats[time.long().squeeze()]
            alpha_hats = alpha_hats.view(-1, 1)
            alpha_1 = th.sqrt(alpha_hats)
            alpha_2 = th.sqrt(1 - alpha_hats)
            noisy_actions = alpha_1 * actions + alpha_2 * noise_sample

            # Compute Q-gradient w.r.t. noisy actions
            # We need gradient of Q sum w.r.t. actions
            noisy_actions.requires_grad_(True)
            q1 = self.model.q_values(obs, noisy_actions)[0]
            q2 = self.model.q_values(obs, noisy_actions)[1]

            # Compute gradient dQ/da
            critic_jacobian = (th.autograd.grad(q1.sum(), noisy_actions, create_graph=True)[0] +
                   th.autograd.grad(q2.sum(), noisy_actions, create_graph=True)[0]) / 2.0


            # Predict noise with diffusion model
            eps_pred = self.model.actor.diffusion_model(
                s=obs,
                a=noisy_actions,
                time=time,
                training=True,
                return_sigma=False,  # 使用原始 DDPM，不加 sigma_pred
            )

            # Actor loss: match predicted noise to -M_q * critic_jacobian
            # This guides diffusion to generate actions that maximize Q
            actor_loss = F.mse_loss(eps_pred, -self.M_q * critic_jacobian.detach())

            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            self.actor_optimizer.step()

            # Unfreeze critic parameters
            for p in self.model.critic_parameters:
                p.requires_grad = True

            self.logger.record("train/actor_loss", actor_loss.item())
            self.logger.record("train/eps_pred_norm", eps_pred.norm().item())
            self.logger.record("train/critic_jacobian_norm", critic_jacobian.norm().item())

            ## Target network updates (soft update)
            self.model.soft_update_targets(tau=self.tau, update_actor=False)

    def _update_learning_rate(self) -> None:
        """
        Override base class _update_learning_rate to handle separate
        actor and critic learning rate schedules.

        - Actor LR: uses actor_lr_schedule (may be cosine decay)
        - Critic LR: uses critic_lr_schedule (typically constant)
        """
        if not self.optimizers:
            return

        actor_lr = self.actor_lr_schedule(self._progress_remaining)
        for pg in self.actor_optimizer.param_groups:
            pg["lr"] = actor_lr

        critic_lr = self.critic_lr_schedule(self._progress_remaining)
        for pg in self.critic_optimizer.param_groups:
            pg["lr"] = critic_lr

        self.logger.record("train/actor_learning_rate", actor_lr)
        self.logger.record("train/critic_learning_rate", critic_lr)

    def _sample_actions_with_guidance(self, observations: th.Tensor) -> th.Tensor:
        """
        Sample actions with Q-gradient guidance during diffusion.

        This is an alternative sampling method that uses the gradient of Q
        to guide the reverse diffusion process.
        """
        # For now, use standard sampling
        actions, _, _ = self.model.actor(
            observations,
            deterministic=False,
            override_timesteps=self.diffusion_timesteps,
        )
        return actions
