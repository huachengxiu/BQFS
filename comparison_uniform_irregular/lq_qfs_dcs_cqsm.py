"""One-dimensional continuous-time LQ benchmark for QFS, BQFS and CQSM.

The benchmark is the scalar LQ example used in the paper appendix.  It is
intentionally kept one-dimensional because the quadratic value function and
its score are analytically tractable:

    dX_t = (A X_t + B a_t) dt + (C X_t + D a_t) dB_t^X,
    da_t = Psi(X_t, a_t) dt + sqrt(2) dB_t^a,
    r(x, a) = -(M x^2 / 2 + R x a + N a^2 / 2 + P x + P' a).

The default parameters are A=-1, B=C=0, D=1, M=N=P'=2, R=P=1,
beta=1 and lambda=0.1.  CQSM is the continuous-time reference algorithm;
QFS and BQFS are evaluated against it using time-average running reward.
QSM is deliberately absent: its discrete Bellman target is not the baseline
for this stochastic-state example.

Sampling modes
--------------
``uniform`` uses Delta=dt.  ``irregular_fixed_lambda`` uses a multi-scale
mixture of intervals
relative to dt.  They put a small but nonzero mass on very short intervals
(down to 0.001*dt), while retaining ordinary intervals around dt.  Passing
``--irregular-min`` and ``--irregular-max`` switches back to one uniform
interval range.  The default ``both`` comparison runs ``uniform`` and
``irregular_fixed_lambda`` with lambda_action=lambda=0.1, unbounded
Gaussian actions, and unbounded states.  The explicit ``irregular``
compatibility mode uses lambda_action=Delta.  The critic regularizer remains
the continuous-time lambda in every mode.

The action score is represented by the exact scalar linear form used in the
analytic LQ solution, Psi_v(x,a)=-exp(v0)*a+v1*x+v2.  The critic is
Q_theta(x,a)=0.5*theta0*x^2+theta1*x+0.5*theta2*a^2+theta3*a+
theta4*x*a+theta5.

Examples
--------
    python Experiments/lq_qfs_dcs_cqsm.py --mode both
    python Experiments/lq_qfs_dcs_cqsm.py --smoke --no-plot

Only NumPy and Matplotlib are required.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ALGORITHMS: Tuple[str, ...] = ("QFS", "BQFS", "CQSM")
MODE_NAMES: Tuple[str, ...] = ("uniform", "irregular", "irregular_fixed_lambda")
DEFAULT_REWARD_MODES: Tuple[str, ...] = ("uniform", "irregular_fixed_lambda")
IRREGULAR_MODES = frozenset(("irregular", "irregular_fixed_lambda"))

# Relative holding-time intervals used by the default irregular experiment.
# The first two bins deliberately expose the algorithms to very small Delta;
# the larger bins keep the physical-time experiment from becoming dominated
# by tiny steps.  The weights sum to one.
DEFAULT_IRREGULAR_RELATIVE_BINS: Tuple[Tuple[float, float, float], ...] = (
    (0.001, 0.01, 0.10),
    (0.01, 0.05, 0.10),
    (0.05, 0.20, 0.10),
    (0.20, 0.50, 0.10),
    (0.50, 1.00, 0.20),
    (1.00, 1.50, 0.40),
)


@dataclass(frozen=True)
class LQParams:
    """Scalar LQ-SDE parameters from the paper appendix."""

    A: float = -1.0
    B: float = 0.0
    C: float = 0.0
    D: float = 1.0
    M: float = 2.0
    R: float = 1.0
    N: float = 2.0
    P: float = 1.0
    P_prime: float = 2.0
    beta: float = 1.0
    lambda_base: float = 0.1
    # Infinite state_clip leaves the Euler-Maruyama state unbounded.
    state_clip: float = math.inf
    # Infinite action_clip leaves the Gaussian action sampler unbounded.
    action_clip: float = math.inf


@dataclass(frozen=True)
class ExperimentConfig:
    """Numerical settings shared by the three algorithms."""

    dt: float = 0.1
    total_time: float = 10000.0
    episode_time: float = 0.0
    irregular_scheme: str = "multiscale"
    irregular_min: Optional[float] = None
    irregular_max: Optional[float] = None
    n_seeds: int = 5
    n_eval: int = 300
    tau: float = 0.05
    critic_lr: float = 0.01
    actor_lr: float = 0.01
    sigma_A: float = 5.0
    # Absolute uncertainty floor used by BQFS when Delta is very small.
    sigma_q_floor: float = 0.20
    critic_grad_clip: float = 20.0
    actor_grad_clip: float = 20.0
    score_target_clip: float = 100.0
    seed: int = 0


@dataclass
class Trace:
    """One online run, stored on its physical-time grid."""

    times: np.ndarray
    average_rewards: np.ndarray
    n_steps: int
    final_time: float
    # Optional snapshots on the caller's physical-time grid.  For the twin
    # critics of QFS and BQFS, each row is the mean of their six coefficients.
    critic_parameters: Optional[np.ndarray] = None
    max_abs_state: float = 0.0


@dataclass
class QuadraticCritic:
    """Q_theta(x,a)=0.5 theta0 x^2+theta1 x+0.5 theta2 a^2+theta3 a+theta4 xa+theta5."""

    theta: np.ndarray

    @classmethod
    def zeros(cls) -> "QuadraticCritic":
        return cls(theta=np.zeros(6, dtype=float))

    def features(self, x: float, a: float) -> np.ndarray:
        return np.array([0.5 * x * x, x, 0.5 * a * a, a, x * a, 1.0], dtype=float)

    def value(self, x: float, a: float) -> float:
        return float(self.theta @ self.features(x, a))

    def action_gradient(self, x: float, a: float) -> float:
        return float(self.theta[2] * a + self.theta[3] + self.theta[4] * x)

    def update(self, residual: float, x: float, a: float, step_size: float, grad_clip: float) -> None:
        gradient = float(residual) * self.features(x, a)
        self.theta += step_size * np.clip(gradient, -grad_clip, grad_clip)
        self.theta = np.clip(np.nan_to_num(self.theta, nan=0.0, posinf=1.0e4, neginf=-1.0e4), -1.0e4, 1.0e4)


@dataclass
class LinearScore:
    """Scalar score Psi_v(x,a)=-exp(v0)a+v1 x+v2."""

    v: np.ndarray

    @classmethod
    def initialize(cls, rng: np.random.Generator) -> "LinearScore":
        return cls(v=rng.uniform(0.0, 1.0, size=3).astype(float))

    @property
    def precision(self) -> float:
        return float(np.exp(np.clip(self.v[0], -10.0, 10.0)))

    def base_score(self, x: float, a: float) -> float:
        return float(-self.precision * a + self.v[1] * x + self.v[2])

    def score_parameter_gradient(self, x: float, a: float) -> np.ndarray:
        return np.array([-self.precision * a, x, 1.0], dtype=float)


# ---------------------------------------------------------------------------
# LQ problem, exact scalar reference, and sampling
# ---------------------------------------------------------------------------

def make_lq_params(lambda_base: float, state_clip: float, action_clip: float) -> LQParams:
    if lambda_base <= 0.0:
        raise ValueError("lambda-base must be positive")
    if state_clip <= 0.0 or action_clip <= 0.0:
        raise ValueError("state-clip and action-clip must be positive")
    return LQParams(lambda_base=lambda_base, state_clip=state_clip, action_clip=action_clip)


def running_reward(x: float, a: float, p: LQParams) -> float:
    return -(
        0.5 * p.M * x * x
        + p.R * x * a
        + 0.5 * p.N * a * a
        + p.P * x
        + p.P_prime * a
    )


def q_value(critic: QuadraticCritic, x: float, a: float) -> float:
    """Compatibility helper for the scalar critic."""

    return critic.value(x, a)


def q_action_gradient(critic: QuadraticCritic, x: float, a: float) -> float:
    """Compatibility helper for the scalar action gradient."""

    return critic.action_gradient(x, a)


def score_base(v: LinearScore, x: float, a: float) -> float:
    """Return the unnormalized (lambda_base) score."""

    return v.base_score(x, a)


def analytic_lq_coefficients(p: LQParams) -> Optional[Dict[str, float]]:
    """Return the stabilizing scalar quadratic solution for the default LQ.

    For B=C=0 the HJB equations reduce to one scalar equation in k2.  A
    bisection search is used only to select the negative (normalizable) root;
    the remaining coefficients are then explicit.  The benchmark itself does
    not use these coefficients for learning; they are saved as a reference.
    """

    if abs(p.B) > 1.0e-12 or abs(p.C) > 1.0e-12:
        return None

    def residual(k2: float) -> float:
        denom_k3 = p.B + k2 / p.lambda_base - p.beta
        denom_k4 = p.A - p.beta + k2 / p.lambda_base
        if abs(denom_k3) < 1.0e-10 or abs(denom_k4) < 1.0e-10:
            return math.nan
        k3 = p.P_prime / denom_k3
        k4 = p.R / denom_k4
        denom_k0 = p.beta - 2.0 * p.A - p.C * p.C
        k0 = (k4 * k4 / p.lambda_base - p.M) / denom_k0
        return k2 * k2 / p.lambda_base + 2.0 * p.B * k4 + p.D * p.D * k0 - p.N - p.beta * k2

    # Search for a sign change on the negative half-line and bisect it.
    grid = np.linspace(-100.0, -1.0e-8, 20000)
    values = np.asarray([residual(float(value)) for value in grid])
    candidates: List[Tuple[float, float]] = []
    for left, right, f_left, f_right in zip(grid[:-1], grid[1:], values[:-1], values[1:]):
        if not np.isfinite(f_left) or not np.isfinite(f_right):
            continue
        if f_left == 0.0:
            candidates.append((float(left), float(left)))
        elif f_left * f_right < 0.0:
            candidates.append((float(left), float(right)))
    if not candidates:
        return None
    left, right = candidates[-1]
    if left == right:
        k2 = left
    else:
        f_left = residual(left)
        for _ in range(100):
            middle = 0.5 * (left + right)
            f_middle = residual(middle)
            if not np.isfinite(f_middle):
                left = middle
                continue
            if abs(f_middle) < 1.0e-12:
                left = right = middle
                break
            if f_left * f_middle <= 0.0:
                right = middle
            else:
                left = middle
                f_left = f_middle
        k2 = 0.5 * (left + right)

    k3 = p.P_prime / (p.B + k2 / p.lambda_base - p.beta)
    k4 = p.R / (p.A - p.beta + k2 / p.lambda_base)
    k0 = (k4 * k4 / p.lambda_base - p.M) / (p.beta - 2.0 * p.A - p.C * p.C)
    k1 = (k3 * k4 / p.lambda_base - p.P) / (p.beta - p.A)
    k5 = (2.0 * p.lambda_base * k2 + k3 * k3) / (2.0 * p.lambda_base * p.beta)
    return {"k0": float(k0), "k1": float(k1), "k2": float(k2), "k3": float(k3), "k4": float(k4), "k5": float(k5)}


def action_lambda(mode: str, delta: float, lambda_base: float) -> float:
    """Temperature used by the Gaussian action sampler."""

    if mode == "uniform":
        return float(lambda_base)
    if mode == "irregular":
        # Retained for explicit compatibility with lambda_action=Delta.
        return delta
    if mode == "irregular_fixed_lambda":
        return float(lambda_base)
    raise ValueError(f"unknown sampling mode: {mode}")


def action_score_scale(mode: str, delta: float, lambda_base: float) -> float:
    """Convert the base score into the score for lambda_action."""

    return float(lambda_base / action_lambda(mode, delta, lambda_base))


def effective_score(v: LinearScore, x: float, a: float, mode: str, delta: float, p: LQParams) -> float:
    return action_score_scale(mode, delta, p.lambda_base) * v.base_score(x, a)


def sample_action(
    v: LinearScore,
    x: float,
    delta: float,
    mode: str,
    rng: np.random.Generator,
    p: LQParams,
) -> float:
    """Sample from the stationary Gaussian induced by the linear score."""

    scale = action_score_scale(mode, delta, p.lambda_base)
    precision = max(v.precision * scale, 1.0e-8)
    mean = (v.v[1] * x + v.v[2]) / v.precision
    action = mean + math.sqrt(1.0 / precision) * float(rng.normal())
    if math.isinf(p.action_clip):
        return float(action)
    return float(np.clip(action, -p.action_clip, p.action_clip))


def transition(x: float, a: float, delta: float, rng: np.random.Generator, p: LQParams) -> float:
    """Euler-Maruyama transition for the scalar state SDE."""

    drift = p.A * x + p.B * a
    diffusion = p.C * x + p.D * a
    x_next = x + delta * drift + math.sqrt(delta) * diffusion * float(rng.normal())
    if math.isinf(p.state_clip):
        return float(x_next)
    return float(np.clip(x_next, -p.state_clip, p.state_clip))


def sample_delta(mode: str, rng: np.random.Generator, cfg: ExperimentConfig) -> float:
    if mode == "uniform":
        return float(cfg.dt)
    if mode not in IRREGULAR_MODES:
        raise ValueError(f"unknown sampling mode: {mode}")
    # Explicit bounds preserve the old single-uniform-range behavior.  When
    # no bounds are supplied, use the multi-scale mixture so that a fraction
    # of samples have Delta << dt and the QFS/BQFS scaling is exercised.
    if cfg.irregular_min is not None or cfg.irregular_max is not None or cfg.irregular_scheme == "uniform":
        low = cfg.irregular_min if cfg.irregular_min is not None else 0.5 * cfg.dt
        high = cfg.irregular_max if cfg.irregular_max is not None else 1.5 * cfg.dt
        if low <= 0.0 or high < low:
            raise ValueError(f"invalid irregular interval [{low}, {high}]")
        return float(rng.uniform(low, high))
    if cfg.irregular_scheme != "multiscale":
        raise ValueError(f"unknown irregular sampling scheme: {cfg.irregular_scheme}")

    intervals = np.asarray(DEFAULT_IRREGULAR_RELATIVE_BINS, dtype=float)
    weights = intervals[:, 2]
    weights = weights / np.sum(weights)
    bin_index = int(rng.choice(intervals.shape[0], p=weights))
    relative_low, relative_high, _ = intervals[bin_index]
    return float(rng.uniform(relative_low * cfg.dt, relative_high * cfg.dt))


def irregular_interval_description(cfg: ExperimentConfig) -> str:
    """Human-readable description of the irregular holding-time law."""

    if cfg.irregular_min is not None or cfg.irregular_max is not None or cfg.irregular_scheme == "uniform":
        low = cfg.irregular_min if cfg.irregular_min is not None else 0.5 * cfg.dt
        high = cfg.irregular_max if cfg.irregular_max is not None else 1.5 * cfg.dt
        return f"Uniform[{low:g}, {high:g}]"
    pieces = [f"[{lo:g}dt,{hi:g}dt] (p={weight:g})" for lo, hi, weight in DEFAULT_IRREGULAR_RELATIVE_BINS]
    return "mixture " + ", ".join(pieces)


def irregular_minimum_delta(cfg: ExperimentConfig) -> float:
    """Smallest possible irregular interval, used only for the step guard."""

    if cfg.irregular_min is not None:
        return float(cfg.irregular_min)
    if cfg.irregular_max is not None or cfg.irregular_scheme == "uniform":
        return 0.5 * cfg.dt
    return DEFAULT_IRREGULAR_RELATIVE_BINS[0][0] * cfg.dt


# ---------------------------------------------------------------------------
# Algorithm updates
# ---------------------------------------------------------------------------

def learning_rate(step: int, base: float) -> float:
    return float(base / max(1.0, math.sqrt(math.log(max(2, step + 1)))))


def dcs_z_value(delta: float, sigma_q_ema: float, cfg: ExperimentConfig) -> float:
    # sigma_q_floor is an absolute critic-uncertainty floor.  Keeping this
    # floor independent of Delta is important for the intended stress test:
    # when Delta is very small, BQFS should regularize the noisy continuation
    # rate instead of collapsing to the same 1/Delta amplification as QFS.
    sigma_q = max(float(sigma_q_ema), cfg.sigma_q_floor)
    return float(2.0 * sigma_q * sigma_q / max(cfg.sigma_A * cfg.sigma_A, 1.0e-12))


def update_actor(
    v: LinearScore,
    critics: Sequence[QuadraticCritic],
    x: float,
    a: float,
    cfg: ExperimentConfig,
    p: LQParams,
    step: int,
) -> None:
    """Fit the base score to lambda_base^{-1} dQ/da."""

    q_grad = float(np.mean([critic.action_gradient(x, a) for critic in critics]))
    target = float(np.clip(q_grad / p.lambda_base, -cfg.score_target_clip, cfg.score_target_clip))
    error = target - v.base_score(x, a)
    gradient = error * v.score_parameter_gradient(x, a)
    lr = learning_rate(step, cfg.actor_lr)
    v.v += lr * np.clip(np.nan_to_num(gradient, nan=0.0, posinf=cfg.actor_grad_clip, neginf=-cfg.actor_grad_clip), -cfg.actor_grad_clip, cfg.actor_grad_clip)
    v.v[0] = float(np.clip(v.v[0], -10.0, 10.0))
    v.v[1:] = np.clip(v.v[1:], -50.0, 50.0)


def run_one(
    seed: int,
    algorithm: str,
    mode: str,
    cfg: ExperimentConfig,
    p: LQParams,
    critic_eval_times: Optional[np.ndarray] = None,
) -> Trace:
    if algorithm not in ALGORITHMS:
        raise ValueError(f"unknown algorithm: {algorithm}")
    if mode not in MODE_NAMES:
        raise ValueError(f"unknown mode: {mode}")
    if cfg.dt <= 0.0 or cfg.total_time <= 0.0:
        raise ValueError("dt and total_time must be positive")

    rng = np.random.default_rng(seed)
    if algorithm == "CQSM":
        critics: List[QuadraticCritic] = [QuadraticCritic.zeros()]
    else:
        # Twin critics are used by QFS and BQFS, as in the algorithm listings.
        critics = [QuadraticCritic.zeros(), QuadraticCritic.zeros()]
        critics[1].theta = rng.normal(0.0, 1.0e-3, size=6)
    score_model = LinearScore.initialize(rng)

    # Parameter trajectories are recorded only when requested.  Keeping a
    # small evaluation grid avoids storing every training step for a long run.
    parameter_snapshots: Optional[np.ndarray] = None
    next_snapshot = 0
    if critic_eval_times is not None:
        critic_eval_times = np.asarray(critic_eval_times, dtype=float)
        if (
            critic_eval_times.ndim != 1
            or critic_eval_times.size == 0
            or not np.all(np.isfinite(critic_eval_times))
            or critic_eval_times[0] < 0.0
            or critic_eval_times[-1] > cfg.total_time + 1.0e-9
            or np.any(np.diff(critic_eval_times) < 0.0)
        ):
            raise ValueError("critic_eval_times must be a sorted time grid inside [0, total_time]")
        parameter_snapshots = np.empty((critic_eval_times.size, 6), dtype=float)
        initial_theta = np.mean([critic.theta for critic in critics], axis=0)
        while next_snapshot < critic_eval_times.size and critic_eval_times[next_snapshot] <= 0.0:
            parameter_snapshots[next_snapshot] = initial_theta
            next_snapshot += 1

    x = 0.0
    elapsed = 0.0
    episode_elapsed = 0.0
    cumulative_reward = 0.0
    max_abs_state = abs(x)
    sigma_q_ema = cfg.sigma_q_floor
    times: List[float] = [0.0]
    averages: List[float] = [0.0]
    step = 0

    low = cfg.dt if mode == "uniform" else irregular_minimum_delta(cfg)
    max_steps = int(math.ceil(cfg.total_time / max(low, 1.0e-12))) * 3 + 10
    while elapsed < cfg.total_time - 1.0e-12:
        step += 1
        if step > max_steps:
            raise RuntimeError("holding-time sampler exceeded the step guard")
        remaining_episode = cfg.episode_time - episode_elapsed if cfg.episode_time > 0.0 else math.inf
        delta = min(sample_delta(mode, rng, cfg), cfg.total_time - elapsed, remaining_episode)
        if delta <= 0.0:
            break

        action = sample_action(score_model, x, delta, mode, rng, p)
        x_next = transition(x, action, delta, rng, p)
        max_abs_state = max(max_abs_state, abs(x_next))
        next_action = sample_action(score_model, x_next, delta, mode, rng, p)
        reward = running_reward(x, action, p)
        psi = effective_score(score_model, x, action, mode, delta, p)
        ell = reward - 0.5 * p.lambda_base * psi * psi

        episode_end = cfg.episode_time > 0.0 and episode_elapsed + delta >= cfg.episode_time - 1.0e-12
        if algorithm == "CQSM":
            q_now = critics[0].value(x, action)
            q_next = 0.0 if episode_end else critics[0].value(x_next, next_action)
            # Continuous-time score matching / CQSM residual:
            # Q(x',a')-Q(x,a)+Delta*(ell-beta*Q(x,a)).
            residual = q_next - q_now + delta * (ell - p.beta * q_now)
            step_size = learning_rate(step, cfg.critic_lr)
            critics[0].update(residual, x, action, step_size, cfg.critic_grad_clip)
        else:
            q_now_1 = critics[0].value(x, action)
            q_now_2 = critics[1].value(x, action)
            q_next = 0.0 if episode_end else min(critics[0].value(x_next, next_action), critics[1].value(x_next, next_action))
            gamma = math.exp(-p.beta * delta)
            bellman_difference_1 = gamma * q_next - q_now_1
            bellman_difference_2 = gamma * q_next - q_now_2
            disagreement = 0.5 * abs(q_now_1 - q_now_2)
            sigma_q_ema = 0.98 * sigma_q_ema + 0.02 * disagreement
            if algorithm == "QFS":
                residual_1 = ell + bellman_difference_1 / delta
                residual_2 = ell + bellman_difference_2 / delta
            else:  # BQFS
                z_delta = dcs_z_value(delta, sigma_q_ema, cfg)
                continuation = 1.0 + delta / (delta * delta + z_delta)
                residual_1 = ell + continuation * bellman_difference_1
                residual_2 = ell + continuation * bellman_difference_2
            step_size = cfg.tau * learning_rate(step, cfg.critic_lr)
            critics[0].update(residual_1, x, action, step_size, cfg.critic_grad_clip)
            critics[1].update(residual_2, x, action, step_size, cfg.critic_grad_clip)

        update_actor(score_model, critics, x, action, cfg, p, step)

        elapsed += delta
        episode_elapsed += delta
        cumulative_reward += delta * reward
        times.append(elapsed)
        averages.append(cumulative_reward / max(elapsed, 1.0e-12))
        if (
            parameter_snapshots is not None
            and next_snapshot < critic_eval_times.size
            and elapsed >= critic_eval_times[next_snapshot] - 1.0e-10
        ):
            current_theta = np.mean([critic.theta for critic in critics], axis=0)
            while next_snapshot < critic_eval_times.size and elapsed >= critic_eval_times[next_snapshot] - 1.0e-10:
                parameter_snapshots[next_snapshot] = current_theta
                next_snapshot += 1
        if episode_end:
            x = 0.0
            episode_elapsed = 0.0
        else:
            x = x_next

    if parameter_snapshots is not None and next_snapshot < critic_eval_times.size:
        parameter_snapshots[next_snapshot:] = np.mean([critic.theta for critic in critics], axis=0)

    return Trace(
        times=np.asarray(times, dtype=float),
        average_rewards=np.asarray(averages, dtype=float),
        n_steps=step,
        final_time=elapsed,
        critic_parameters=parameter_snapshots,
        max_abs_state=max_abs_state,
    )


def interpolate_trace(trace: Trace, eval_times: np.ndarray) -> np.ndarray:
    return np.interp(eval_times, trace.times, trace.average_rewards, left=trace.average_rewards[0], right=trace.average_rewards[-1])


def run_experiment(
    modes: Sequence[str],
    cfg: ExperimentConfig,
    p: LQParams,
    verbose: bool = True,
) -> Tuple[np.ndarray, Dict[str, Dict[str, np.ndarray]], Dict[str, Dict[str, Dict[str, Any]]]]:
    eval_times = np.linspace(0.0, cfg.total_time, cfg.n_eval)
    curves: Dict[str, Dict[str, np.ndarray]] = {}
    summaries: Dict[str, Dict[str, Dict[str, Any]]] = {}
    total_runs = len(modes) * len(ALGORITHMS) * cfg.n_seeds
    completed = 0
    start = time.time()

    algorithm_offsets = {"QFS": 11, "BQFS": 23, "CQSM": 37}
    # Use the same mode offset for the two irregular conditions.  Their
    # holding-time draws and initial noise are therefore paired by seed; the
    # only intended difference is whether the action temperature is scaled by
    # Delta.
    mode_offsets = {"uniform": 0, "irregular": 100000, "irregular_fixed_lambda": 100000}
    for mode_index, mode in enumerate(modes):
        curves[mode] = {}
        summaries[mode] = {}
        for algorithm in ALGORITHMS:
            seed_curves: List[np.ndarray] = []
            step_counts: List[int] = []
            max_abs_states: List[float] = []
            for seed_index in range(cfg.n_seeds):
                # Do not use Python's hash here: it is intentionally randomized
                # between interpreter processes, which would make saved curves
                # irreproducible.
                run_seed = cfg.seed + mode_offsets.get(mode, 100000 * mode_index) + 1000 * seed_index + algorithm_offsets[algorithm]
                trace = run_one(run_seed, algorithm, mode, cfg, p)
                seed_curves.append(interpolate_trace(trace, eval_times))
                step_counts.append(trace.n_steps)
                max_abs_states.append(trace.max_abs_state)
                completed += 1
                if verbose:
                    print(f"[{completed:>3d}/{total_runs}] {mode:9s} {algorithm:>4s} seed={seed_index} steps={trace.n_steps:<6d} ({time.time() - start:.1f}s)")

            stacked = np.vstack(seed_curves)
            curves[mode][algorithm] = stacked
            final = stacked[:, -1]
            summaries[mode][algorithm] = {
                "mean_final_average_reward": float(np.mean(final)),
                "std_final_average_reward": float(np.std(final)),
                "var_final_average_reward": float(np.var(final, ddof=0)),
                "min_final_average_reward": float(np.min(final)),
                "max_final_average_reward": float(np.max(final)),
                "mean_steps": float(np.mean(step_counts)),
                "max_abs_state_by_seed": max_abs_states,
                "max_abs_state": float(np.max(max_abs_states)),
            }
            print(f"{mode:22s} {algorithm:>4s}: final average reward mean={np.mean(final):.6f}, variance={np.var(final, ddof=0):.6f}")

    return eval_times, curves, summaries


def plot_results(eval_times: np.ndarray, curves: Mapping[str, Mapping[str, np.ndarray]], output_dir: Path, filename_stem: str = "lq_qfs_dcs_cqsm", lambda_base: float = 0.1, action_clip: float = math.inf, state_clip: float = math.inf) -> Tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    colors = {"QFS": "#1f77b4", "BQFS": "#d62728", "CQSM": "#ff7f0e"}
    linestyles = {"QFS": "-", "BQFS": "--", "CQSM": ":"}
    # Keep the reference method at the top of the legend, followed by the
    # two methods under evaluation.  The order is independent of the
    # ``ALGORITHMS`` tuple used by the training loop.
    legend_order = ("CQSM", "QFS", "BQFS")
    # Plot only the modes requested by the caller, in their training order.
    modes = list(curves.keys())
    if not modes:
        raise ValueError("plot_results received no sampling modes")
    # Set the typography before creating the figure so that all Matplotlib
    # artists (including ticks created by ``subplots``) inherit the larger
    # publication size.
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 16,
        "axes.labelsize": 17,
        "axes.titlesize": 18,
        "xtick.labelsize": 15,
        "ytick.labelsize": 15,
        "legend.fontsize": 15,
        "figure.dpi": 180,
        "savefig.dpi": 400,
    })
    fig, axes = plt.subplots(1, len(modes), figsize=(7.2 * len(modes), 5.6), squeeze=False)
    axes_flat = list(axes[0])
    figure_handles = {}
    mode_titles = {
        "uniform": f"Uniform holding time",
        "irregular": "Irregular holding time",
        "irregular_fixed_lambda": f"Irregular holding time\nfixed $\\lambda_a={lambda_base:g}$",
    }
    for axis, mode in zip(axes_flat, modes):
        handles = {}
        mode_algorithms = [algorithm for algorithm in legend_order if algorithm in curves[mode]]
        for algorithm in mode_algorithms:
            values = curves[mode][algorithm]
            mean = np.mean(values, axis=0)
            std = np.std(values, axis=0)
            (line,) = axis.plot(
                eval_times,
                mean,
                color=colors[algorithm],
                linestyle=linestyles[algorithm],
                linewidth=3.0,
                label=algorithm,
                solid_capstyle="round",
                dash_capstyle="round",
            )
            handles[algorithm] = line
            axis.fill_between(eval_times, mean - std, mean + std, color=colors[algorithm], alpha=0.14)
        if not figure_handles:
            figure_handles = handles
        title = mode_titles.get(mode, mode.replace("_", " ").title())
        axis.set_title(title, fontsize=18, fontweight="bold", pad=12)
        axis.set_xlabel("Time", fontsize=17, labelpad=8)
        axis.set_ylabel("Average reward", fontsize=17, labelpad=8)
        axis.tick_params(axis="both", which="major", labelsize=15, width=1.2, length=5)
        axis.axhline(0.0, color="gray", linewidth=1.4, linestyle=":", alpha=0.65)
        axis.grid(alpha=0.25, linewidth=0.8)
        for spine in axis.spines.values():
            spine.set_linewidth(1.15)
    # if math.isinf(action_clip) and math.isinf(state_clip):
        bound_title = "Unbounded state and Gaussian actions"
    # else:
    #     action_title = "Unbounded Gaussian actions" if math.isinf(action_clip) else f"Actions clipped at $|a|\\leq {action_clip:g}$"
    #     state_title = "unbounded state" if math.isinf(state_clip) else f"state clipped at $|x|\\leq {state_clip:g}$"
    #     bound_title = f"{action_title}; {state_title}"
    fig.suptitle(bound_title, fontsize=18, fontweight="bold", y=0.99)
    fig.legend(
        [figure_handles[name] for name in legend_order if name in figure_handles],
        [name for name in legend_order if name in figure_handles],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.93),
        ncol=3,
        frameon=False,
        handlelength=2.7,
        columnspacing=1.8,
    )
    fig.subplots_adjust(left=0.09, right=0.96, bottom=0.17, top=0.72, wspace=0.30)
    pdf_path = output_dir / f"{filename_stem}.pdf"
    png_path = output_dir / f"{filename_stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure: {pdf_path}")
    print(f"Saved figure: {png_path}")
    return pdf_path, png_path


def save_results(
    eval_times: np.ndarray,
    curves: Mapping[str, Mapping[str, np.ndarray]],
    summaries: Mapping[str, Mapping[str, Mapping[str, Any]]],
    cfg: ExperimentConfig,
    p: LQParams,
    output_dir: Path,
    filename_stem: str = "lq_qfs_dcs_cqsm",
) -> Tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    arrays: Dict[str, np.ndarray] = {"eval_times": eval_times}
    for mode, mode_curves in curves.items():
        for algorithm, values in mode_curves.items():
            arrays[f"{mode}_{algorithm}"] = values
    npz_path = output_dir / f"{filename_stem}.npz"
    np.savez_compressed(npz_path, **arrays)
    coeffs = analytic_lq_coefficients(p)
    serialized_params = asdict(p)
    for bound_name in ("state_clip", "action_clip"):
        if math.isinf(serialized_params[bound_name]):
            serialized_params[bound_name] = "unbounded"
    payload = {
        "config": asdict(cfg),
        "lq_params": serialized_params,
        "analytic_q_coefficients": coeffs,
        "algorithms": list(ALGORITHMS),
        "sampling": {
            "uniform": "Delta=dt, lambda_action=lambda_base",
            "irregular": irregular_interval_description(cfg) + ", lambda_action=Delta",
            "irregular_fixed_lambda": irregular_interval_description(cfg) + ", lambda_action=lambda_base",
            "critic_regularizer": "lambda_base for all modes",
            "action_sampling": "unbounded Gaussian" if math.isinf(p.action_clip) else f"clipped to [-{p.action_clip:g}, {p.action_clip:g}]",
        },
        "state_dynamics": "dX=(A X+B a)dt+(C X+D a)dB_X; Euler-Maruyama transition; " + (
            "unbounded state" if math.isinf(p.state_clip) else f"state clipped to [-{p.state_clip:g}, {p.state_clip:g}]"
        ),
        "metric": "physical-time average of running reward, integral(r dt)/elapsed",
        "summaries": summaries,
    }
    json_path = output_dir / f"{filename_stem}_summary.json"
    json_path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Saved raw curves: {npz_path}")
    print(f"Saved summary: {json_path}")
    return npz_path, json_path


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    default_output = Path(__file__).resolve().parents[1] / "figs"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("both", "uniform", "irregular", "irregular_fixed_lambda"), default="both")
    parser.add_argument("--dt", type=float, default=0.1, help="uniform/base holding time")
    parser.add_argument("--total-time", type=float, default=10000.0, help="physical horizon")
    parser.add_argument("--episode-time", type=float, default=0.0, help="optional reset horizon; 0 means uninterrupted stationary run")
    parser.add_argument(
        "--irregular-scheme",
        choices=("multiscale", "uniform"),
        default="multiscale",
        help="irregular holding-time law; multiscale adds very small intervals",
    )
    parser.add_argument("--lambda-base", type=float, default=0.1, help="continuous-time lambda")
    parser.add_argument("--state-clip", type=float, default=math.inf, help="optional state bound; default inf leaves the state unbounded")
    parser.add_argument("--action-clip", type=float, default=math.inf, help="action bound; default inf leaves Gaussian actions unbounded")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--n-eval", type=int, default=300)
    parser.add_argument("--irregular-min", type=float, default=None)
    parser.add_argument("--irregular-max", type=float, default=None)
    parser.add_argument("--tau", type=float, default=0.05, help="QFS/BQFS Q-flow relaxation")
    parser.add_argument("--critic-lr", type=float, default=0.01)
    parser.add_argument("--actor-lr", type=float, default=0.01)
    parser.add_argument("--sigma-a", type=float, default=5.0)
    parser.add_argument(
        "--sigma-q-floor",
        type=float,
        default=0.20,
        help="absolute critic-uncertainty floor used by BQFS",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=default_output)
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="short one-seed sanity run")
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    if args.smoke:
        args.total_time = 1.0
        args.seeds = 1
        args.n_eval = 30
        args.dt = min(args.dt, 0.02)
    if args.dt <= 0.0 or args.total_time <= 0.0:
        raise ValueError("dt and total-time must be positive")
    if args.seeds <= 0 or args.n_eval < 2:
        raise ValueError("seeds must be positive and n-eval must be at least 2")
    if not 0.0 < args.tau <= 1.0:
        raise ValueError("tau must be in (0,1]")
    if args.episode_time < 0.0:
        raise ValueError("episode-time must be nonnegative")

    modes = DEFAULT_REWARD_MODES if args.mode == "both" else (args.mode,)
    cfg = ExperimentConfig(
        dt=args.dt,
        total_time=args.total_time,
        episode_time=args.episode_time,
        irregular_scheme=args.irregular_scheme,
        irregular_min=args.irregular_min,
        irregular_max=args.irregular_max,
        n_seeds=args.seeds,
        n_eval=args.n_eval,
        tau=args.tau,
        critic_lr=args.critic_lr,
        actor_lr=args.actor_lr,
        sigma_A=args.sigma_a,
        sigma_q_floor=args.sigma_q_floor,
        seed=args.seed,
    )
    p = make_lq_params(args.lambda_base, args.state_clip, args.action_clip)
    coeffs = analytic_lq_coefficients(p)
    print("Scalar continuous-time LQ benchmark: QFS/BQFS/CQSM")
    print(f"modes={', '.join(modes)}, dt={cfg.dt}, total_time={cfg.total_time}, seeds={cfg.n_seeds}")
    print(f"state: dX=({p.A}X+{p.B}a)dt+({p.C}X+{p.D}a)dB_X; reward parameters M={p.M}, R={p.R}, N={p.N}, P={p.P}, P'={p.P_prime}")
    print(f"irregular holding-time law: {irregular_interval_description(cfg)}")
    action_temperatures = {"uniform": f"fixed {p.lambda_base:g}", "irregular": "Delta", "irregular_fixed_lambda": f"fixed {p.lambda_base:g}"}
    print("action temperature: " + "; ".join(f"{mode} lambda_action={action_temperatures[mode]}" for mode in modes))
    print("action sampling: " + ("unbounded Gaussian" if math.isinf(p.action_clip) else f"clipped at +/-{p.action_clip:g}"))
    print("state update: " + ("unbounded" if math.isinf(p.state_clip) else f"clipped at +/-{p.state_clip:g}"))
    print(f"critic regularizer: lambda={p.lambda_base}; beta={p.beta}")
    if coeffs is not None:
        print("analytic stabilizing Q coefficients:", ", ".join(f"{key}={value:.6f}" for key, value in coeffs.items()))

    eval_times, curves, summaries = run_experiment(modes, cfg, p, verbose=not args.quiet)
    save_results(eval_times, curves, summaries, cfg, p, args.output_dir)
    if not args.no_plot:
        plot_results(eval_times, curves, args.output_dir, lambda_base=p.lambda_base, action_clip=p.action_clip, state_clip=p.state_clip)


if __name__ == "__main__":
    main()
