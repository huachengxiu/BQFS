"""Analytic references and measurements for the scalar LQ robustness study.

The environment parameters are fixed to A=-1, B=C=0, D=1, M=N=P'=2,
R=P=beta=1.  Only the score regularization coefficient ``lambda_base`` is
configurable.  Coefficients use the order [x^2/2, x, a^2/2, a, x*a, 1].

The analytic Q* is the optimal continuous-action-diffusion reference.  The
experiment's Gaussian action resampling and finite holding intervals are
different from that ideal policy dynamics: error against Q* measures the
gap to this reference, not pure policy-conditional critic estimation error.
"""

from __future__ import annotations

from functools import lru_cache
import math

import numpy as np


def analytic_reference(lambda_base: float = 0.1) -> np.ndarray:
    """Return the stabilizing quadratic HJB solution as six coefficients.

    We solve the same scalar equation as the existing LQ benchmark, directly
    bracketing its negative stabilizing root instead of scanning a large grid.
    No coefficients from the analytic reference enter the learning updates.
    """
    lam = float(lambda_base)
    if not math.isfinite(lam) or lam <= 0.0:
        raise ValueError("lambda_base must be finite and positive")

    def residual(k2: float) -> float:
        k4 = lam / (k2 - 2.0 * lam)
        k0 = (k4 * k4 / lam - 2.0) / 3.0
        return k2 * k2 / lam + k0 - 2.0 - k2

    # For very small lambda, the other negative root need not yield a
    # concave/stabilizing solution.  This bracket selects the more negative
    # branch.  residual(-sqrt(lambda)) < 0 for lambda <= 1/32.
    right = 0.0 if lam > 1.0 / 32.0 else -math.sqrt(lam)
    left = -max(1.0, 2.0 * math.sqrt(lam))
    for _ in range(100):
        if residual(left) > 0.0:
            break
        left *= 2.0
    else:
        raise ArithmeticError("could not bracket the stabilizing LQ root")
    if residual(right) >= 0.0:
        raise ArithmeticError("invalid upper bracket for the LQ root")

    for _ in range(160):
        middle = 0.5 * (left + right)
        if middle == left or middle == right:
            break
        if residual(middle) > 0.0:
            left = middle
        else:
            right = middle
    k2 = 0.5 * (left + right)
    k3 = 2.0 * lam / (k2 - lam)
    k4 = lam / (k2 - 2.0 * lam)
    k0 = (k4 * k4 / lam - 2.0) / 3.0
    k1 = (k3 * k4 / lam - 1.0) / 2.0
    k5 = k2 + k3 * k3 / (2.0 * lam)
    reference = np.array([k0, k1, k2, k3, k4, k5], dtype=np.float64)
    if not np.all(np.isfinite(reference)):
        raise ArithmeticError("non-finite analytic LQ reference")
    if np.max(np.linalg.eigvalsh([[k0, k4], [k4, k2]])) >= 0.0:
        raise ArithmeticError("selected reference is not strictly concave")
    check_x = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    check_a = np.array([1.0, -2.0, 0.5, 2.0, -1.0])
    if np.max(np.abs(hamiltonian_residual(reference, check_x, check_a, lam))) > 1e-8:
        raise ArithmeticError("analytic reference failed the HJB residual check")
    return reference


def _duration(duration: float) -> float:
    value = float(duration)
    if not math.isfinite(value) or value < 0.0:
        raise ValueError("duration must be finite and nonnegative")
    return value


def exact_state_transition(
    x: float, a: float, duration: float, normal_draw: float
) -> float:
    """Exact conditional transition of dX=-X dt+a dW with constant action.

    ``normal_draw`` is an externally supplied standard normal draw, enabling
    independent RNG streams and paired random draws across algorithms.
    """
    duration = _duration(duration)
    if not all(math.isfinite(float(v)) for v in (x, a, normal_draw)):
        raise ValueError("state, action and normal_draw must be finite")
    variance_factor = -0.5 * math.expm1(-2.0 * duration)
    return float(math.exp(-duration) * x + a * math.sqrt(variance_factor) * normal_draw)


def conditional_reward_integral(x: float, a: float, duration: float) -> float:
    """E[integral_0^duration r(X_s,a) ds | X_0=x, a held constant].

    Here r(x,a)=-(x^2+x*a+a^2+x+2*a).  This is the analytically integrated
    conditional expected unregularized running reward, not an observed
    stochastic-path integral and not the discounted score-regularized Q.
    Its sum is an unbiased interval-wise reward-integral estimator for the
    piecewise-constant executed policy.  It avoids a holding-time-dependent
    left-endpoint quadrature error in the reward measurement.
    """
    duration = _duration(duration)
    if not all(math.isfinite(float(v)) for v in (x, a)):
        raise ValueError("state and action must be finite")
    if duration == 0.0:
        return 0.0
    integral_mean = x * (-math.expm1(-duration))
    decay_integral = -0.5 * math.expm1(-2.0 * duration)
    # duration - decay_integral is O(duration^2); avoid cancellation at
    # small durations, including very short final boundary intervals.
    if duration < 1e-4:
        noise_integral = duration * duration * (
            1.0 + duration * (-2.0 / 3.0 + duration * (
                1.0 / 3.0 + duration * (-2.0 / 15.0 + duration * 2.0 / 45.0)
            ))
        )
    else:
        noise_integral = duration - decay_integral
    integral_second_moment = x * x * decay_integral + 0.5 * a * a * noise_integral
    return float(-(
        integral_second_moment
        + (a + 1.0) * integral_mean
        + (a * a + 2.0 * a) * duration
    ))


@lru_cache(maxsize=1)
def grid_features() -> tuple[np.ndarray, np.ndarray]:
    """Read-only Q and action-gradient features on the fixed 41x41 grid.

    Both axes include their endpoints in [-2, 2].  The grid is independent
    of the training trajectory and its state-action occupancy.
    """
    axis = np.linspace(-2.0, 2.0, 41, dtype=np.float64)
    x, a = np.meshgrid(axis, axis, indexing="ij")
    x, a = x.ravel(), a.ravel()
    q_features = np.column_stack((0.5*x*x, x, 0.5*a*a, a, x*a, np.ones_like(x)))
    gradient_features = np.column_stack((np.zeros_like(x), np.zeros_like(x), a,
                                         np.ones_like(x), x, np.zeros_like(x)))
    q_features.flags.writeable = False
    gradient_features.flags.writeable = False
    return q_features, gradient_features


@lru_cache(maxsize=1)
def _metric_grams() -> tuple[np.ndarray, np.ndarray]:
    q_features, gradient_features = grid_features()
    return (q_features.T @ q_features / len(q_features),
            gradient_features.T @ gradient_features / len(gradient_features))


def critic_metrics(theta_twins: np.ndarray, reference: np.ndarray) -> dict:
    """Grid MSEs for the ensemble and both critics against the optimal Q*.

    The gradient metric measures dQ/da, not the actor's score approximation.
    Gram matrices exactly represent the stated finite Cartesian-grid mean.
    """
    theta = np.asarray(theta_twins, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    if theta.shape != (2, 6) or reference.shape != (6,):
        raise ValueError("expected theta_twins shape (2,6) and reference shape (6,)")
    if not np.all(np.isfinite(theta)) or not np.all(np.isfinite(reference)):
        raise ValueError("critic coefficients and reference must be finite")
    q_gram, gradient_gram = _metric_grams()
    errors = theta - reference
    ensemble_error = errors.mean(axis=0)
    q_twins = np.maximum(np.einsum("ni,ij,nj->n", errors, q_gram, errors), 0.0)
    gradient_twins = np.maximum(np.einsum("ni,ij,nj->n", errors, gradient_gram, errors), 0.0)
    return {
        "q_mse": float(max(ensemble_error @ q_gram @ ensemble_error, 0.0)),
        "gradient_mse": float(max(ensemble_error @ gradient_gram @ ensemble_error, 0.0)),
        "q_mse_twins": q_twins,
        "gradient_mse_twins": gradient_twins,
    }


def hamiltonian_residual(
    theta: np.ndarray, x: np.ndarray, a: np.ndarray, lambda_base: float = 0.1
) -> np.ndarray:
    """Optimal continuous-time HJB residual for the fixed scalar problem."""
    theta = np.asarray(theta, dtype=np.float64)
    x, a = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(a, dtype=float))
    q = (0.5*theta[0]*x*x + theta[1]*x + 0.5*theta[2]*a*a
         + theta[3]*a + theta[4]*x*a + theta[5])
    q_x = theta[0]*x + theta[1] + theta[4]*a
    q_a = theta[2]*a + theta[3] + theta[4]*x
    reward = -(x*x + x*a + a*a + x + 2.0*a)
    return -x*q_x + 0.5*a*a*theta[0] + theta[2] + q_a*q_a/(2.0*lambda_base) + reward - q
