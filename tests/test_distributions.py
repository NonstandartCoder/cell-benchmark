import unittest

import numpy as np

from cellbench.metrics.distributions import (
    compare_distributions,
    curve_relative_error,
    msd_curve,
    neighbor_exchange_samples,
    speed_samples,
    topology_consistency,
    vacf_curve,
    window_distributional_metrics,
)


def _constant_velocity_trajectory(steps: int, cells: int, velocity=(0.05, 0.0)):
    """[T, n, 2] trajectory moving rigidly at a fixed velocity."""
    velocity = np.asarray(velocity, dtype=float)
    start = np.array([[0.2 + 0.15 * index, 0.2] for index in range(cells)])
    return start[None, :, :] + np.arange(steps)[:, None, None] * velocity[None, None, :]


class CurveMetricsTest(unittest.TestCase):
    def test_msd_of_constant_velocity_is_quadratic_in_lag(self):
        trajectory = _constant_velocity_trajectory(6, 2, velocity=(0.1, 0.0))
        curve = msd_curve(trajectory)
        np.testing.assert_allclose(curve, (0.1 * np.arange(6)) ** 2)

    def test_vacf_of_constant_velocity_is_one(self):
        trajectory = _constant_velocity_trajectory(6, 2, velocity=(0.1, 0.03))
        curve = vacf_curve(trajectory)
        np.testing.assert_allclose(curve, np.ones(len(curve)), atol=1e-12)

    def test_nan_cells_are_skipped(self):
        trajectory = _constant_velocity_trajectory(5, 3)
        trajectory[2:, 0, :] = np.nan  # first cell vanishes
        curve = msd_curve(trajectory)
        self.assertTrue(np.isfinite(curve).all())
        # Remaining cells still move at 0.05/frame.
        np.testing.assert_allclose(curve[1], 0.05 ** 2)

    def test_curve_relative_error(self):
        self.assertAlmostEqual(curve_relative_error(np.array([1.0, 2.0]), np.array([1.0, 2.0])), 0.0)
        self.assertAlmostEqual(curve_relative_error(np.array([2.0, 4.0]), np.array([1.0, 2.0])), 1.0)


class NeighbourMetricsTest(unittest.TestCase):
    def test_static_cluster_keeps_all_neighbours(self):
        # Cells 0 and 1 stay within radius; cell 2 is isolated and skipped.
        trajectory = np.tile(np.array([[[0.5, 0.5], [0.5, 0.52], [0.5, 0.9]]]), (4, 1, 1))
        samples = neighbor_exchange_samples(trajectory, radius=0.05, dt=1)
        self.assertEqual(len(samples), 6)  # 3 transitions x 2 non-isolated cells
        np.testing.assert_allclose(samples, 1.0)

    def test_moving_away_cells_lose_neighbours(self):
        # Only the second cell drifts away, so the pair breaks at t=2.
        first = np.array([0.5, 0.5])
        second_start = np.array([0.5, 0.52])
        offsets = [0.0, 0.02, 0.04, 0.06]
        drift = np.stack([np.stack([first, second_start + np.array([0.0, offset])]) for offset in offsets])
        samples = neighbor_exchange_samples(drift, radius=0.05, dt=1)
        self.assertEqual(len(samples), 4)  # transitions (2,3) have no neighbours left
        self.assertEqual(samples[0], 1.0)
        self.assertEqual(samples[1], 1.0)
        self.assertEqual(samples[2], 0.0)
        self.assertEqual(samples[3], 0.0)

    def test_speed_samples_match_velocity(self):
        trajectory = _constant_velocity_trajectory(5, 2, velocity=(0.03, 0.04))
        speeds = speed_samples(trajectory)
        np.testing.assert_allclose(speeds, 0.05)


class TopologyTest(unittest.TestCase):
    def test_identical_scenes_score_perfectly(self):
        points = np.array([[0.5, 0.3], [0.52, 0.3], [0.5, 0.32]])
        result = topology_consistency(points, points)
        self.assertEqual(result["topology_edge_f1"], 1.0)
        self.assertEqual(result["topology_edge_jaccard"], 1.0)
        self.assertEqual(result["topology_matched_nodes"], 3.0)

    def test_small_shift_preserves_topology(self):
        truth = np.array([[0.5, 0.3], [0.52, 0.3], [0.5, 0.32]])
        predicted = truth + np.array([[0.001, 0.001]] * 3)
        result = topology_consistency(predicted, truth, radius=0.05, match_distance=0.01)
        self.assertEqual(result["topology_edge_f1"], 1.0)

    def test_far_moved_cell_breaks_adjacency(self):
        truth = np.array([[0.5, 0.3], [0.52, 0.3], [0.5, 0.32]])
        predicted = truth.copy()
        predicted[2] = [0.9, 0.9]  # third cell teleports far away
        result = topology_consistency(predicted, truth, radius=0.05, match_distance=0.02)
        self.assertLess(result["topology_edge_f1"], 1.0)
        self.assertLessEqual(result["topology_matched_nodes"], 3.0)

    def test_unmatched_scene_is_nan(self):
        truth = np.array([[0.5, 0.3], [0.52, 0.3]])
        predicted = np.array([[0.1, 0.1], [0.12, 0.1]])
        result = topology_consistency(predicted, truth, radius=0.05, match_distance=0.02)
        self.assertTrue(np.isnan(result["topology_edge_f1"]))


class CompareDistributionsTest(unittest.TestCase):
    def test_identical_samples_have_zero_distance(self):
        samples = np.random.default_rng(3).normal(size=(200, 2))
        result = compare_distributions(samples, samples)
        self.assertEqual(result["wasserstein_1"], 0.0)
        self.assertEqual(result["ks_statistic"], 0.0)

    def test_shifted_samples_are_far(self):
        rng = np.random.default_rng(4)
        samples = rng.normal(size=(400, 2))
        shifted = samples + np.array([1.5, 1.5])  # both axes; metrics average over axes
        result = compare_distributions(shifted, samples)
        self.assertGreater(result["wasserstein_1"], 1.0)
        self.assertGreater(result["ks_statistic"], 0.4)

    def test_window_metrics_zero_for_identical_trajectories(self):
        # Cells close enough to be radius neighbours so every axis is exercised.
        start = np.array([[0.5, 0.2 + 0.02 * index] for index in range(4)])
        velocity = np.array([0.004, 0.002])
        trajectory = start[None, :, :] + np.arange(8)[:, None, None] * velocity[None, None, :]
        result = window_distributional_metrics(trajectory, trajectory, radius=0.05)
        self.assertAlmostEqual(result["msd_rel_error"], 0.0, places=6)
        self.assertAlmostEqual(result["vacf_curve_rmse"], 0.0, places=6)
        self.assertAlmostEqual(result["neighbor_exchange_w1"], 0.0, places=6)
        self.assertAlmostEqual(result["speed_w1"], 0.0, places=6)


if __name__ == "__main__":
    unittest.main()
