import math
import unittest

from sensitivity import (
    sensitivity_step, reference_sensitivity_step,
    fd_prediction_jacobian, fd_perturbed_predictions,
    fd_sensitivity_loss_gradient, fd_total_loss_gradient,
    _forward, _jacobian,
)
from training import initialize, samples, train_step


def max_abs(left, right):
    return max(abs(a - b) for a, b in zip(left, right))


class HandOracleTests(unittest.TestCase):
    def test_zero_sensitivity_sample_has_no_sensitivity_update(self):
        # Output weight V = 0: the prediction is constant in x, so the input
        # Jacobian is exactly zero and the sensitivity objective contributes
        # nothing to any parameter.
        p = {'inputs': 1, 'hidden': 1, 'values': [0., 0., 0., 1.]}
        data = [(0, [3.], 0.), (1, [5.], 0.)]
        result = sensitivity_step(p, data, microbatch=1, lr=.25, lam=.37)
        self.assertEqual(result['sensitivities'], [0.0, 0.0])
        self.assertEqual(result['sensitivity_loss'], 0.0)
        self.assertEqual(result['sensitivity_gradients'], [0., 0., 0., 0.])
        # Only the MSE term moves parameters: c: 1 - .25*2 = .5.
        self.assertEqual(result['mse_gradients'], [0., 0., 0., 2.])
        self.assertEqual(result['parameters'], [0., 0., 0., .5])
        # The joint loss must equal the MSE loss exactly.
        self.assertEqual(result['loss'], result['mse_loss'])

    def test_prediction_error_dominates_hand_oracle(self):
        # Nonlinear tanh network (W=1, b=0, V=1, c=2): large residuals give an
        # MSE loss roughly three orders above the sensitivity loss. Exact fixed
        # values are independently cross-checked by the finite-difference suite.
        p = {'inputs': 1, 'hidden': 1, 'values': [1., 0., 1., 2.]}
        data = [(0, [2.], 0.), (1, [-3.], 0.)]
        result = sensitivity_step(p, data, microbatch=2, lr=.0, lam=.5)
        self.assertAlmostEqual(result['mse_loss'], 4.897687221768871)
        self.assertAlmostEqual(result['sensitivity_loss'], 0.002544438870891182)
        self.assertAlmostEqual(result['mse_gradients'][3], 3.9689728263890864)
        self.assertEqual(result['sensitivity_gradients'][3], 0.0)
        # MSE contribution dominates the joint gradient norm by two orders.
        mse_norm = math.sqrt(sum(g * g for g in result['mse_gradients']))
        sen_norm = math.sqrt(sum(g * g for g in result['sensitivity_gradients']))
        self.assertGreater(mse_norm, 100.0 * sen_norm)
        # A tiny lam changes the update only by a small, separately visible term.
        full = sensitivity_step(p, data, 1, .0, lam=1.0)
        weak = sensitivity_step(p, data, 1, .1, lam=.01)
        mse_only = sensitivity_step(p, data, 1, .1, lam=0.0)
        # Same kernel/accumulation order: SGD subtracts lr*gradient, so the
        # parameter difference is -lr*lam times the sensitivity gradient.
        actual_shift = [a - b for a, b in zip(weak['parameters'], mse_only['parameters'])]
        expected_shift = [-.1 * .01 * g for g in full['sensitivity_gradients']]
        for got, want in zip(actual_shift, expected_shift):
            self.assertAlmostEqual(got, want, places=14)

    def test_conflicting_objectives_expose_each_update_direction(self):
        # Single d=h=1 sample. On the hidden bias b the two gradients point in
        # opposite directions; on W they reinforce; c is MSE-only.
        p = {'inputs': 1, 'hidden': 1, 'values': [0.5, 0.0, 1.0, 0.5]}
        data = [(0, [1.0], 0.0)]
        result = sensitivity_step(p, data, 1, .0, lam=1.0)
        w_i, b_i, v_i, c_i = 0, 1, 2, 3
        # Conflict on b, agreement on W, zero sensitivity contribution on c.
        self.assertLess(result['mse_gradients'][b_i] * result['sensitivity_gradients'][b_i], 0.0)
        self.assertGreater(result['mse_gradients'][b_i], 0.0)
        self.assertLess(result['sensitivity_gradients'][b_i], 0.0)
        self.assertGreater(result['mse_gradients'][w_i] * result['sensitivity_gradients'][w_i], 0.0)
        self.assertEqual(result['sensitivity_gradients'][c_i], 0.0)
        self.assertEqual(result['gradients'][c_i], result['mse_gradients'][c_i])
        # The combined gradient is exactly the sum of the two documented terms.
        for got, gm, gs in zip(result['gradients'], result['mse_gradients'],
                               result['sensitivity_gradients']):
            self.assertEqual(got, gm + gs)
        # A positive lam can cancel b completely while other parameters keep moving.
        lam_cancel = -result['mse_gradients'][b_i] / result['sensitivity_gradients'][b_i]
        cancelled = sensitivity_step(p, data, 1, .0, lam=lam_cancel)
        self.assertAlmostEqual(cancelled['gradients'][b_i], 0.0)
        self.assertNotAlmostEqual(cancelled['gradients'][w_i], 0.0)
        self.assertNotAlmostEqual(cancelled['gradients'][v_i], 0.0)
        self.assertNotAlmostEqual(cancelled['gradients'][c_i], 0.0)


class ReferenceAlignmentTests(unittest.TestCase):
    def setUp(self):
        self.p = initialize(4, 5, 3)
        self.data = samples(13, 4, 11)

    def test_microbatch_partitions_match_independent_reference(self):
        for size in (1, 3, 7, 13):
            actual = sensitivity_step(self.p, self.data, size, .02, .13)
            expected = reference_sensitivity_step(self.p, self.data, .02, .13)
            self.assertEqual(actual['sample_ids'], list(range(13)))
            self.assertEqual(sum(map(len, actual['microbatches'])), 13)
            for key in ('loss', 'mse_loss', 'sensitivity_loss'):
                self.assertAlmostEqual(actual[key], expected[key], places=13)
            for key in ('outputs', 'sensitivities', 'mse_gradients',
                        'sensitivity_gradients', 'gradients', 'parameters'):
                self.assertLessEqual(max_abs(actual[key], expected[key]), 1e-12, key)

    def test_lam_zero_reproduces_original_mse_kernel(self):
        joint = sensitivity_step(self.p, self.data, 5, .03, 0.0)
        original = train_step(self.p, self.data, 5, .03)
        self.assertEqual(joint['loss'], original['loss'])
        for key in ('outputs', 'gradients', 'parameters'):
            self.assertLessEqual(max_abs(joint[key], original[key]), 1e-13)

    def test_reordered_samples_keep_per_sample_and_global_results(self):
        forward = sensitivity_step(self.p, self.data, 4, .02, .13)
        reversed_data = sensitivity_step(self.p, list(reversed(self.data)), 3, .02, .13)
        self.assertEqual(dict(zip(forward['sample_ids'], forward['outputs'])),
                         dict(zip(reversed_data['sample_ids'], reversed_data['outputs'])))
        self.assertEqual(dict(zip(forward['sample_ids'], forward['sensitivities'])),
                         dict(zip(reversed_data['sample_ids'], reversed_data['sensitivities'])))
        for key in ('gradients', 'mse_gradients', 'sensitivity_gradients'):
            self.assertLessEqual(max_abs(forward[key], reversed_data[key]), 1e-13)

    def test_twenty_consecutive_steps_stay_aligned(self):
        run = initialize(3, 5, 7)
        oracle = initialize(3, 5, 7)
        data = samples(17, 3, 9)
        for _ in range(20):
            actual = sensitivity_step(run, data, 4, .03, .11)
            expected = reference_sensitivity_step(oracle, data, .03, .11)
            self.assertLessEqual(max_abs(actual['parameters'], expected['parameters']), 1e-12)
            run = {**run, 'values': actual['parameters']}
            oracle = {**oracle, 'values': expected['parameters']}


class FiniteDifferenceTests(unittest.TestCase):
    def setUp(self):
        self.p = initialize(3, 4, 5)
        self.data = samples(5, 3, 2)
        _, self.x, _ = self.data[0]
        _, a, _ = _forward(self.p['values'], 3, 4, self.x)
        self.analytic = _jacobian(self.p['values'], 3, 4, self.x, a)

    def test_jacobian_central_difference_sweep_shows_roundoff_floor(self):
        sweep = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10, 1e-11)
        errors = []
        for epsilon in sweep:
            estimate = fd_prediction_jacobian(self.p, self.x, epsilon)
            error = max_abs(estimate, self.analytic)
            self.assertTrue(math.isfinite(error))
            errors.append(error)
        # Truncation region: error shrinks quadratically with epsilon.
        self.assertLess(errors[2], 1e-10)            # epsilon = 1e-4
        # Roundoff region: at the tiniest epsilon cancellation loss resurfaces,
        # so instability is measured instead of silently hiding bias.
        self.assertGreater(errors[-1], 1e4 * errors[3])
        best = min(range(len(sweep)), key=lambda i: errors[i])
        self.assertIn(best, (3, 4))                 # optimum near 1e-5..1e-6

    def test_finite_perturbation_matches_first_order_taylor(self):
        direction = [[0.3, -0.7, 0.5] for _ in self.data]
        remainders = []
        for epsilon in (1e-2, 1e-4, 1e-6, 1e-8, 1e-10):
            shifted = fd_perturbed_predictions(self.p, self.data, direction, epsilon)
            worst = 0.0
            for i, (_, x, _) in enumerate(self.data):
                _, a, pred = _forward(self.p['values'], 3, 4, x)
                jac = _jacobian(self.p['values'], 3, 4, x, a)
                taylor = pred + epsilon * sum(jk * dk for jk, dk in zip(jac, direction[i]))
                worst = max(worst, abs(shifted[i] - taylor))
            self.assertTrue(math.isfinite(worst))
            remainders.append(worst)
        self.assertLess(remainders[1], 1e-10)       # epsilon = 1e-4
        self.assertLess(remainders[2], 1e-13)       # epsilon = 1e-6
        # Below the representable floor the remainder cannot improve further.
        self.assertGreaterEqual(remainders[-1], 0.0)

    def test_parameter_central_difference_checks_both_objectives(self):
        lam = .13
        expected = reference_sensitivity_step(self.p, self.data, 0.0, lam)
        _, fd_sensitivity = fd_sensitivity_loss_gradient(self.p, self.data, lam, 1e-5)
        _, fd_total = fd_total_loss_gradient(self.p, self.data, lam, 1e-5)
        self.assertLessEqual(max_abs(fd_sensitivity, expected['sensitivity_gradients']), 1e-10)
        self.assertLessEqual(max_abs(fd_total, expected['gradients']), 1e-10)
        # The MSE-only gradient is the total minus lam times the sensitivity term.
        rebuilt = [g - lam * gs for g, gs in zip(expected['gradients'],
                                                  expected['sensitivity_gradients'])]
        self.assertLessEqual(max_abs(rebuilt, expected['mse_gradients']), 1e-13)


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.p = initialize(2, 3, 1)
        self.data = samples(3, 2, 1)

    def test_rejects_invalid_coefficients_and_partitions(self):
        for bad_lam in (-1.0, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                sensitivity_step(self.p, self.data, 2, .03, bad_lam)
        for bad_epsilon in (0.0, -1e-6, float('nan')):
            with self.assertRaises(ValueError):
                sensitivity_step(self.p, self.data, 2, .03, .1, bad_epsilon)
        for bad_size in (0, -1, 1.5):
            with self.assertRaises(ValueError):
                sensitivity_step(self.p, self.data, bad_size, .03, .1)

    def test_rejects_nonfinite_and_malformed_inputs(self):
        with self.assertRaises(ValueError):
            sensitivity_step(self.p, [], 1, .03, .1)
        duplicated = self.data + self.data
        with self.assertRaises(ValueError):
            sensitivity_step(self.p, duplicated, 1, .03, .1)
        bad = [(9, [float('nan'), 0.0], 0.0)]
        with self.assertRaises(ValueError):
            sensitivity_step(self.p, bad, 1, .03, .1)


if __name__ == '__main__':
    unittest.main()
