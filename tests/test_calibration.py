import unittest

import numpy as np

from cellbench.pipeline.calibration import (
    calibration_summary,
    coverage_at_levels,
    empirical_crps,
)
from cellbench.models.statistical import PRWModel
from cellbench.pipeline.rollout import evaluate_calibration_datasets


class CoverageTest(unittest.TestCase):
    def test_well_calibrated_ensemble_matches_nominal(self):
        rng = np.random.default_rng(5)
        members, cells = 96, 400
        ensemble = rng.normal(0.0, 0.1, size=(members, cells, 2))
        truth = rng.normal(0.0, 0.1, size=(cells, 2))
        result = coverage_at_levels(ensemble, truth, levels=(0.5, 0.9))
        self.assertAlmostEqual(result["coverage_50"], 0.5, delta=0.06)
        self.assertAlmostEqual(result["coverage_90"], 0.9, delta=0.05)

    def test_degenerate_point_ensemble_covers_perfectly(self):
        truth = np.array([[0.1, 0.2], [0.3, 0.4]])
        ensemble = np.repeat(truth[None, :, :], 4, axis=0)
        result = coverage_at_levels(ensemble, truth)
        self.assertEqual(result["coverage_50"], 1.0)
        self.assertEqual(result["coverage_90"], 1.0)

    def test_shifted_point_ensemble_covers_nothing(self):
        truth = np.array([[0.0, 0.0]])
        ensemble = np.full((4, 1, 2), 0.05)
        result = coverage_at_levels(ensemble, truth)
        self.assertEqual(result["coverage_50"], 0.0)


class CrpsTest(unittest.TestCase):
    def test_perfect_point_forecast_has_zero_crps(self):
        truth = np.array([[0.1, 0.2], [0.3, 0.4]])
        ensemble = np.repeat(truth[None, :, :], 3, axis=0)
        self.assertEqual(empirical_crps(ensemble, truth), 0.0)

    def test_shifted_point_ensemble_crps_equals_shift(self):
        truth = np.array([[0.0, 0.0]])
        ensemble = np.full((5, 1, 2), 0.1)
        self.assertAlmostEqual(empirical_crps(ensemble, truth), 0.1)

    def test_spread_reduces_crps_for_covered_truth(self):
        truth = np.array([[0.0, 0.0]])
        # Same mean absolute error, but the spread ensemble is centred on the
        # truth: CRPS must reward the informative uncertainty.
        point = np.full((2, 1, 2), 0.05)
        spread = np.stack([np.full((1, 2), value) for value in (-0.05, 0.05)])
        self.assertAlmostEqual(empirical_crps(point, truth), 0.05)
        # E|X-y| = 0.05, E|X-X'| = (0 + 0.1 + 0.1 + 0) / 4 = 0.05.
        self.assertAlmostEqual(empirical_crps(spread, truth), 0.025)
        self.assertLess(empirical_crps(spread, truth), empirical_crps(point, truth))

    def test_single_member_is_not_scored(self):
        truth = np.array([[0.0, 0.0]])
        single = np.zeros((1, 1, 2))
        self.assertTrue(np.isnan(empirical_crps(single, truth)))


class CalibrationPipelineTest(unittest.TestCase):
    def test_prw_calibration_runs_and_reports_levels(self):
        rng = np.random.default_rng(9)
        # Build a tiny processed dataset directory with moving cells.
        import json
        import tempfile
        from pathlib import Path
        import pandas as pd
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = root / "processed" / "Toy-Calibration"
            sequence = dataset / "01"
            sequence.mkdir(parents=True)
            rows = []
            for track in range(6):
                for t in range(24):
                    rows.append({
                        "track_id": track + 1, "t": t,
                        "centroid_x": 100.0 + 10.0 * track + 1.5 * t * np.cos(track),
                        "centroid_y": 100.0 + 8.0 * track + 1.2 * t * np.sin(track),
                    })
            pd.DataFrame(rows).to_csv(sequence / "instances.csv.gz", index=False)
            (sequence / "metadata.json").write_text(json.dumps({"image_shape": [256, 256]}))
            model = PRWModel(mean=np.zeros(2), covariance=np.eye(2) * 4e-4)
            windows, by_horizon, summary = evaluate_calibration_datasets(
                dataset.parent, ["Toy-Calibration"], [1, 3], ["prw"],
                max_windows=2, stride=5, seed=3, members=6,
                model_dirs=None, model_objects={"prw": model},
            )
            self.assertFalse(windows.empty)
            self.assertIn("coverage_90", windows.columns)
            self.assertIn("crps", windows.columns)
            self.assertTrue((windows["members"] == 6).all())
            self.assertFalse(summary.empty)
            levels = calibration_summary(
                rng.normal(0, 0.1, size=(32, 50, 2)), rng.normal(0, 0.1, size=(50, 2))
            )
            self.assertIn("coverage_50", levels)


if __name__ == "__main__":
    unittest.main()
