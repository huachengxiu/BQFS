"""Pure mathematical checks; these tests never train or evaluate an agent."""

import math
import unittest

import numpy as np

try:
    from .math_utils import (analytic_reference, conditional_reward_integral,
                             critic_metrics, exact_state_transition,
                             grid_features, hamiltonian_residual)
except ImportError:
    from math_utils import (analytic_reference, conditional_reward_integral,
                            critic_metrics, exact_state_transition,
                            grid_features, hamiltonian_residual)


class MathUtilsTests(unittest.TestCase):
    def test_analytic_reference_matches_existing_default(self):
        expected = np.array([-0.5904713438909407, -0.23069811938035084,
                             -0.4614167912662598, -0.35624157152283537,
                             -0.15119059769945278, 0.1731234951390373])
        np.testing.assert_allclose(analytic_reference(), expected, atol=1e-12, rtol=1e-12)

    def test_reference_hjb_and_action_gradient(self):
        axis = np.linspace(-2.0, 2.0, 11)
        x, a = np.meshgrid(axis, axis, indexing="ij")
        for lam in (0.01, 0.03125, 0.1, 1.0, 10.0):
            theta = analytic_reference(lam)
            np.testing.assert_allclose(hamiltonian_residual(theta, x, a, lam), 0.0, atol=1e-10)
            eps = 1e-5
            value = lambda action: (0.5*theta[0]*x*x + theta[1]*x
                                     + 0.5*theta[2]*action*action + theta[3]*action
                                     + theta[4]*x*action + theta[5])
            finite_diff = (value(a+eps) - value(a-eps))/(2*eps)
            np.testing.assert_allclose(finite_diff, theta[2]*a+theta[3]+theta[4]*x,
                                       atol=2e-9, rtol=1e-9)

    def test_state_transition_exact_mean_and_variance(self):
        for duration in (0.0, 1e-12, 0.02, 0.66):
            plus = exact_state_transition(1.3, -0.7, duration, 1.0)
            minus = exact_state_transition(1.3, -0.7, duration, -1.0)
            self.assertAlmostEqual((plus+minus)/2, math.exp(-duration)*1.3, places=14)
            self.assertAlmostEqual(((plus-minus)/2)**2,
                                   0.7**2*(-math.expm1(-2*duration))/2, places=14)
        self.assertEqual(exact_state_transition(1.3, 2.0, 0.0, 10.0), 1.3)

    def test_reward_integral_zero_short_time_and_quadrature(self):
        self.assertEqual(conditional_reward_integral(1.0, 2.0, 0.0), 0.0)
        x, a = 0.7, -0.4
        rate = -(x*x+x*a+a*a+x+2*a)
        self.assertAlmostEqual(conditional_reward_integral(x, a, 1e-10)/1e-10, rate, places=9)
        # Independent composite trapezoidal integration of the exact moments.
        for duration in (1e-6, 0.02, 0.66):
            times = np.linspace(0.0, duration, 100001)
            mean = np.exp(-times)*x
            second = np.exp(-2*times)*x*x + 0.5*a*a*(-np.expm1(-2*times))
            expected_rate = -(second+(a+1)*mean+a*a+2*a)
            numerical = np.trapz(expected_rate, times)
            self.assertAlmostEqual(conditional_reward_integral(x, a, duration), numerical, places=10)
        # A composition identity follows from conditioning at the split time.
        # The reward integral is quadratic in the initial x.  A symmetric pair
        # at +/- one conditional SD exactly integrates that quadratic.
        u, v = 0.13, 0.24
        left = exact_state_transition(x, a, u, -1.0)
        right = exact_state_transition(x, a, u, 1.0)
        composed = conditional_reward_integral(x, a, u) + 0.5*(
            conditional_reward_integral(left, a, v) + conditional_reward_integral(right, a, v))
        self.assertAlmostEqual(composed, conditional_reward_integral(x, a, u+v), places=14)

    def test_critic_metrics_match_direct_grid(self):
        reference = analytic_reference()
        twins = np.stack((reference+np.arange(6)*0.01, reference-np.arange(6)*0.02))
        actual = critic_metrics(twins, reference)
        q_features, gradient_features = grid_features()
        self.assertEqual(q_features.shape, (41*41, 6))
        self.assertFalse(q_features.flags.writeable)
        errors = twins-reference
        for name, features in (("q_mse", q_features), ("gradient_mse", gradient_features)):
            np.testing.assert_allclose(actual[name+"_twins"], np.mean((features@errors.T)**2, axis=0),
                                       rtol=1e-13, atol=1e-15)
            self.assertAlmostEqual(actual[name], float(np.mean((features@errors.mean(axis=0))**2)), places=14)
        zeros = critic_metrics(np.stack((reference, reference)), reference)
        self.assertEqual(zeros["q_mse"], 0.0)
        self.assertEqual(zeros["gradient_mse"], 0.0)

    def test_invalid_inputs(self):
        for lam in (0.0, -1.0, math.nan, math.inf):
            with self.assertRaises(ValueError):
                analytic_reference(lam)
        for duration in (-0.1, math.inf, math.nan):
            with self.assertRaises(ValueError):
                exact_state_transition(1.0, 2.0, duration, 0.0)
            with self.assertRaises(ValueError):
                conditional_reward_integral(1.0, 2.0, duration)
        with self.assertRaises(ValueError):
            critic_metrics(np.zeros((1, 6)), np.zeros(6))


if __name__ == "__main__":
    unittest.main()
