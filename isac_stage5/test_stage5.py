"""Regression and independent small-instance checks for Stage 5."""
from itertools import combinations, product
import unittest

import numpy as np

from exp23a import C, DF, M, N, NR, Waveform, cn, steering, track
from continuous_observations import FIELDS, IDX, features
from exp24_25b import DEMAND, POWERS, effective_gains, policy_outputs
from exp25a import laws
from exp25c_startup import StartupHandoff
from exp25f_frame2 import demand_candidates
from finite_lp import solve


def enumerate_lp(utility, risk, budget):
    """Enumerate vertices of the convex hull of deterministic maps (tiny tests)."""
    n_observations, n_actions = utility.shape
    features = []
    for actions in product(range(n_actions), repeat=n_observations):
        ind = (np.arange(n_observations), np.array(actions))
        features.append([1, risk[0][ind].sum(), risk[1][ind].sum(), utility[ind].sum()])
    values = np.array(features).T
    best = -np.inf
    for support_size in range(1, 4):
        for support in combinations(range(values.shape[1]), support_size):
            subset = values[:, support]
            for active in combinations((1, 2), support_size-1):
                ix = [0, *active]
                try:
                    weights = np.linalg.solve(subset[ix], np.r_[1., budget][ix])
                except np.linalg.LinAlgError:
                    continue
                if weights.min() >= -1e-10 and np.all(subset[1:3] @ weights <= budget + 1e-10):
                    best = max(best, float(subset[3] @ weights))
    return best


class SignalTests(unittest.TestCase):
    def test_passive_only_replay_preserves_observed_power_and_direction(self):
        wave = Waveform("per_tone_qpsk")
        def capture(method):
            return list(track(wave, 91257, "moving", 2, methods=(method,), null_every=0))
        active, passive = capture("projection"), capture("passive")
        for full, energy in zip(active, passive):
            self.assertEqual(full["passive_power"], energy["passive_power"])
            self.assertEqual(full["passive_doa"], energy["passive_doa"])
            self.assertTrue(np.isnan(energy["score"]))

    def test_projection_dof_tracks_the_number_of_transmitted_streams(self):
        for power, rank in (([1., 0.], 1), ([.35, .65], 2), ([0., 1.], 1)):
            wave = Waveform("per_tone_qpsk", power)
            self.assertEqual(wave.df, M*(N-rank))
            static = wave.template(78., 8., 0.)
            self.assertLess(np.linalg.norm(wave.transform(static, "projection")), 1e-5*np.linalg.norm(static))

    def test_zero_doppler_and_compressed_projection(self):
        for name in ("repeated_training", "per_tone_qpsk"):
            wave = Waveform(name)
            static = wave.template(78.4, 7.1, 0.)
            self.assertLess(np.linalg.norm(wave.transform(static, "projection")) / np.linalg.norm(static), 1e-6)
            self.assertLess(np.linalg.norm(wave.transform(wave.clutter(), "projection")), 1e-5)
            data = cn(np.random.default_rng(731), (NR, M, N))
            u = np.linalg.svd(wave.q.conj().swapaxes(-1, -2), full_matrices=True)[2]
            u = u[:, 2:].conj().swapaxes(-1, -2)
            coords = np.einsum("rmn,mnk->rmk", data, u)
            back = np.einsum("rmk,mnk->rmn", coords, u.conj())
            self.assertEqual(coords.shape[1] * coords.shape[2], DF)
            np.testing.assert_allclose(back, wave.transform(data, "projection"), atol=4e-6)
            moving = wave.template(78.4, 7.1, 7.)
            self.assertGreater(np.linalg.norm(wave.transform(moving, "projection")) / np.linalg.norm(moving), .5)

    def test_known_noiseless_off_grid_and_same_direction_power(self):
        wave = Waveform("per_tone_qpsk")
        truth = np.array([78.4, 7.1, 7.2])
        amplitude = .5 * np.exp(.8j)
        raw = amplitude * steering(truth[1], NR)[:, None, None] * wave.template(*truth)
        np.testing.assert_allclose(
            wave.template(truth[0], truth[1], truth[2]),
            wave.template(truth[0]+ C/(2*1.23e6), truth[1], truth[2]) * -1,
            atol=1e-4)
        for mode in ("projection", "reference", "oracle"):
            estimate, _, coef = wave.estimate(wave.transform(raw, mode), mode)
            np.testing.assert_array_less(abs(estimate-truth), [.25, .25, .4])
            self.assertLess(abs(coef-amplitude*np.sqrt(NR)), .15)
        rng = np.random.default_rng(385)
        noise = cn(rng, raw.shape)
        jam = steering(truth[1], NR)[:, None, None] * cn(rng, (M, N)) * np.sqrt(2.)
        projected = wave.transform(noise+jam+4*raw+wave.clutter(), "projection")
        power, doa = wave.passive(projected, 4*raw)
        self.assertAlmostEqual(power, 2., delta=.25)
        self.assertAlmostEqual(doa, truth[1], delta=2.)


class OptimizationTests(unittest.TestCase):
    def test_demand_guard_tilts_power_when_equal_power_cannot_serve_both(self):
        needed = np.array([.70, .20])
        observation_samples = (needed*effective_gains()/(2**DEMAND-1)-1)[None, None, :]
        choices = demand_candidates(observation_samples)[0]
        np.testing.assert_array_equal(POWERS[choices[0]], [.5, .5])
        self.assertTrue(np.all(POWERS[choices[1:]] >= needed-1e-12))

    def test_first_startup_action_needs_no_history_and_meets_requested_rate(self):
        state = StartupHandoff.__new__(StartupHandoff)
        empty = np.empty((0, 2, len(FIELDS)))
        power, rate = state.select(empty, None, use_short_history=True)
        np.testing.assert_array_equal(power, [.5, .5])
        np.testing.assert_array_equal(rate, [DEMAND, DEMAND])

    def test_continuous_features_are_causal(self):
        data = np.zeros((1, 6, 2, len(FIELDS)))
        data[:, :, :, IDX["estimated_range_m"]] = 70
        data[:, :, :, IDX["score"]] = 20
        baseline, gated = features(data, [10, 10])
        self.assertTrue(gated[0][0][0, 0])
        future_changed = data.copy()
        future_changed[:, 3:, :, :] = 10000
        causal, new_gate = features(future_changed, [10, 10])
        np.testing.assert_array_equal(causal[:, 0], baseline[:, 0])
        np.testing.assert_array_equal(new_gate[0][0][:, 0], gated[0][0][:, 0])

    def test_unserved_demand_always_counts_as_failure(self):
        interference = np.full((1, 1, 2), 1e8)
        result = policy_outputs(interference[..., None, :], interference)
        self.assertGreater(DEMAND, 0)
        np.testing.assert_array_equal(result[..., 0], 0)
        np.testing.assert_array_equal(result[..., 1:4], 1)

    def test_randomization_and_infeasible_service(self):
        utility = np.array([[2., 3.]])
        risks = np.array([[[1., 0.]], [[0., 1.]]])
        fit = solve(utility, risks, [.5, .5])
        self.assertEqual(fit.slack, 0.)
        np.testing.assert_allclose(sorted(fit.weights), [.5, .5])
        self.assertAlmostEqual(sum(w * utility[0, act[0]] for w, act in zip(fit.weights, fit.maps)), 2.5)
        self.assertAlmostEqual(solve(utility, risks, [.2, .3]).slack, .25)

    def test_random_instances_against_enumeration(self):
        rng = np.random.default_rng(25841)
        for _ in range(12):
            utility = rng.uniform(0, 1, (2, 3))
            risk = rng.uniform(0, .5, (2, 2, 3))
            budget = rng.uniform(.3, .65, 2)
            expected = enumerate_lp(utility, risk, budget)
            fit = solve(utility, risk, budget)
            if np.isfinite(expected):
                self.assertLess(fit.slack, 1e-8)
                actual = sum(w * utility[np.arange(2), act].sum()
                             for w, act in zip(fit.weights, fit.maps))
                self.assertAlmostEqual(actual, expected, places=8)
            else:
                self.assertGreater(fit.slack, 1e-8)
                self.assertTrue(np.isfinite(enumerate_lp(utility, risk, budget+fit.slack+1e-7)))
                self.assertFalse(np.isfinite(enumerate_lp(utility, risk, budget+fit.slack-1e-7)))

    def test_laws_with_independent_future(self):
        samples = np.array([[[0, 0], [1, 17]], [[2, 18], [3, 35]]])
        prior = np.full(2, .5)
        transition = np.full((2, 2), .5)
        result = laws(samples, samples, prior, transition)
        for method, p in result.items():
            if method != "future_oracle":
                np.testing.assert_allclose(p[:, 0], p[:, 1])


if __name__ == "__main__":
    unittest.main()
