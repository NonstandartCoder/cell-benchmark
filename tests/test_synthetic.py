import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from cellbench.pipeline.rollout import evaluate_calibration_datasets, evaluate_datasets
from cellbench.data.synthetic import generate_lineage_dataset
from cellbench.data.validation import validate_processed_dataset


class SyntheticLineageTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        cls.settings = dict(
            frames=40, initial_cells=40, seed=5, image_shape=(256, 256),
            division_probability=0.02, death_probability=0.015,
            entry_probability=0.02, velocity_sigma=3.0, radius=0.08,
        )
        cls.summary = generate_lineage_dataset(cls.root, "Synthetic-Lineage", ("01",), **cls.settings)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_dataset_validates_with_death_ground_truth(self):
        report = validate_processed_dataset(self.root / "Synthetic-Lineage")
        self.assertTrue(report["valid"], report["errors"])
        sequence = report["sequences"][0]
        self.assertGreater(sequence["division_links"], 0)
        self.assertGreater(sequence["death_events"], 0)
        self.assertEqual(set(sequence["edge_modes"]), {"knn", "radius"})

    def test_generation_is_deterministic(self):
        other = Path(tempfile.mkdtemp())
        try:
            generate_lineage_dataset(other, "Synthetic-Lineage", ("01",), **self.settings)
            first = pd.read_csv(self.root / "Synthetic-Lineage" / "01" / "instances.csv.gz")
            second = pd.read_csv(other / "Synthetic-Lineage" / "01" / "instances.csv.gz")
            pd.testing.assert_frame_equal(first, second)
            first_events = pd.read_csv(self.root / "Synthetic-Lineage" / "01" / "events.csv")
            second_events = pd.read_csv(other / "Synthetic-Lineage" / "01" / "events.csv")
            pd.testing.assert_frame_equal(first_events, second_events)
        finally:
            for path in sorted(other.rglob("*"), reverse=True):
                path.unlink() if path.is_file() else path.rmdir()
            other.rmdir()

    def test_events_are_structurally_consistent(self):
        sequence = self.root / "Synthetic-Lineage" / "01"
        instances = pd.read_csv(sequence / "instances.csv.gz")
        events = pd.read_csv(sequence / "events.csv")
        deaths = events[events["event_type"] == "death"]
        divisions = events[events["event_type"] == "division"]
        last_frame = instances["t"].max()
        for event in deaths.itertuples():
            track = instances[instances["track_id"] == event.track_id]
            self.assertEqual(track["t"].max(), event.t)
            self.assertLess(event.t, last_frame)
        for event in divisions.itertuples():
            child = instances[instances["track_id"] == event.child_track_id]
            self.assertEqual(child["t"].min(), event.t)
            self.assertEqual(child["parent_id"].iloc[0], event.track_id)

    def test_rollout_reports_directional_topology_and_distributional_columns(self):
        windows, by_horizon, summary = evaluate_datasets(
            self.root, ["Synthetic-Lineage"], [1, 3],
            ["persistence", "constant_velocity"],
            max_windows=2, stride=5, seed=42,
        )
        for column in (
            "pred_to_truth_mean", "truth_to_pred_mean",
            "topology_edge_f1", "msd_rel_error", "vacf_curve_rmse",
            "neighbor_exchange_w1", "speed_w1",
        ):
            self.assertIn(column, windows.columns)
        self.assertTrue(windows["pred_to_truth_mean"].notna().any())
        self.assertTrue(windows["truth_to_pred_mean"].notna().any())
        self.assertTrue(windows["msd_rel_error"].notna().any())
        self.assertTrue(windows["speed_w1"].notna().any())
        self.assertIn("mean_pred_to_truth", summary.columns)

    def test_death_events_lower_coverage_on_long_horizons(self):
        windows, _, _ = evaluate_datasets(
            self.root, ["Synthetic-Lineage"], [1, 10],
            ["persistence"], max_windows=3, stride=3, seed=42,
        )
        # With deaths in the reference, some start tracks cannot be matched
        # at long horizons: coverage must drop below 1 somewhere.
        self.assertTrue((windows["coverage"] < 1.0).any())

    def test_calibration_pipeline_runs_on_synthetic_data(self):
        from cellbench.models.statistical import PRWModel
        import numpy as np
        model = PRWModel(mean=np.zeros(2), covariance=np.eye(2) * 9e-4)
        windows, by_horizon, summary = evaluate_calibration_datasets(
            self.root, ["Synthetic-Lineage"], [1, 3], ["prw"],
            max_windows=2, stride=5, seed=42, members=6,
            model_objects={"prw": model},
        )
        self.assertFalse(windows.empty)
        self.assertIn("coverage_90", windows.columns)
        self.assertTrue((windows["members"] == 6).all())
        self.assertFalse(summary.empty)
        self.assertIn("mean_crps", summary.columns)

    def test_metadata_records_generator_provenance(self):
        metadata = json.loads((self.root / "Synthetic-Lineage" / "metadata.json").read_text(encoding="utf-8"))
        self.assertEqual(metadata["source_type"], "synthetic_lineage")
        self.assertTrue(metadata["death_ground_truth"])
        self.assertEqual(metadata["generator"]["seed"], self.settings["seed"])
        self.assertEqual(metadata["generator"]["frames"], self.settings["frames"])


if __name__ == "__main__":
    unittest.main()
