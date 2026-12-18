import unittest

import numpy as np

from cellbench.metrics.matching import directional_errors


class DirectionalErrorsTest(unittest.TestCase):
    def test_identical_points_have_zero_error(self):
        points = np.array([[0.0, 0.0], [0.1, 0.0], [0.0, 0.1]])
        result = directional_errors(points, points)
        self.assertEqual(result["pred_to_truth_mean"], 0.0)
        self.assertEqual(result["truth_to_pred_mean"], 0.0)
        self.assertEqual(result["pred_to_truth_max"], 0.0)

    def test_one_direction_penalizes_spurious_predictions(self):
        truth = np.array([[0.0, 0.0]])
        predicted = np.array([[0.0, 0.0], [0.5, 0.0]])
        result = directional_errors(predicted, truth)
        self.assertAlmostEqual(result["pred_to_truth_mean"], 0.25)
        self.assertAlmostEqual(result["pred_to_truth_max"], 0.5)
        self.assertEqual(result["truth_to_pred_mean"], 0.0)

    def test_other_direction_penalizes_missing_cells(self):
        truth = np.array([[0.0, 0.0], [0.0, 0.4]])
        predicted = np.array([[0.0, 0.0]])
        result = directional_errors(predicted, truth)
        self.assertAlmostEqual(result["truth_to_pred_mean"], 0.2)
        self.assertEqual(result["pred_to_truth_mean"], 0.0)

    def test_empty_inputs_are_nan_not_zero(self):
        result = directional_errors(np.empty((0, 2)), np.array([[0.0, 0.0]]))
        self.assertTrue(np.isnan(result["pred_to_truth_mean"]))
        self.assertTrue(np.isnan(result["truth_to_pred_mean"]))


if __name__ == "__main__":
    unittest.main()
