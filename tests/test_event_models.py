import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from cellbench.pipeline.event_models import (
    BranchingProcess,
    fit_branching_process,
    run_branching_baseline,
    simulate_branching_process,
    score_events_by_position,
)
from cellbench.metrics.events import read_events
from cellbench.data.synthetic import generate_lineage_dataset


def _scenario(root, name="Toy-Lineage", seed=11):
    # Large enough that fitted hazard rates sit within a few per mille of the
    # true generator probabilities (single short draws are too noisy to assert
    # against).
    return generate_lineage_dataset(
        Path(root), name, ("01", "02"), frames=160, initial_cells=20,
        seed=seed, division_probability=0.03, death_probability=0.02,
        entry_probability=0.08, velocity_sigma=1.0, radius=0.05,
    )


class FitBranchingProcessTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        _scenario(cls.root)
        cls.sequence = cls.root / "Toy-Lineage" / "01"
        cls.instances = pd.read_csv(cls.sequence / "instances.csv.gz")
        cls.events = read_events(cls.sequence / "events.csv")
        cls.params = fit_branching_process(cls.instances, cls.events)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_division_rate_recovers_probability(self):
        # Divisions emit one row per child: naive row counting would double.
        self.assertAlmostEqual(self.params.division_rate, 0.03, delta=0.01)

    def test_death_rate_recovers_probability(self):
        self.assertAlmostEqual(self.params.death_rate, 0.02, delta=0.01)

    def test_entry_rate_per_frame(self):
        entries = len(self.events[self.events.event_type == "entry"])
        frames = self.instances.t.nunique()
        self.assertAlmostEqual(self.params.entry_rate, entries / frames, delta=0.02)


class SimulateBranchingProcessTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        _scenario(cls.root)
        cls.sequence = cls.root / "Toy-Lineage" / "01"
        cls.instances = pd.read_csv(cls.sequence / "instances.csv.gz")
        cls.events = read_events(cls.sequence / "events.csv")
        cls.params = fit_branching_process(cls.instances, cls.events)
        cls.image_shape = (768, 1024)
        cls.predicted_events, cls.predicted_instances = simulate_branching_process(
            cls.params, "01", cls.instances, 60, cls.image_shape,
            __import__("numpy").random.default_rng(5), 1.0, 0.85, 160,
        )

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_events_follow_the_schema(self):
        self.assertEqual(
            set(["sequence_id", "event_type", "t", "track_id", "child_track_id", "evidence"]),
            set(self.predicted_events.columns),
        )
        self.assertTrue(set(self.predicted_events.event_type) <= {"division", "death", "entry"})

    def test_simulation_is_deterministic_for_fixed_seed(self):
        import numpy as np
        repeat_events, _ = simulate_branching_process(
            self.params, "01", self.instances, 60, self.image_shape,
            np.random.default_rng(5), 1.0, 0.85, 160,
        )
        pd.testing.assert_frame_equal(self.predicted_events, repeat_events)

    def test_population_positions_cover_all_events(self):
        # Every predicted event must resolve to a simulated instance position
        # (nearest-frame lookup), otherwise position matching would skip it.
        import numpy as np
        from cellbench.metrics.events import _position_near, _positions_by_track
        lookup = _positions_by_track(self.predicted_instances)
        for row in self.predicted_events.itertuples():
            self.assertIsNotNone(_position_near(lookup, int(row.track_id), int(row.t)))

    def test_generated_events_reproduce_the_event_rate(self):
        # A branching process reproduces the *rate* of events, not individual
        # events: simulated cells drift away from the reference ones, so
        # per-event F1 against one ground-truth realization is expected to be
        # low and count_ratio is the meaningful population-level metric.
        reference_divisions = self.events[self.events.event_type == "division"]
        predicted_divisions = self.predicted_events[
            self.predicted_events.event_type == "division"
        ]
        scores = score_events_by_position(
            predicted_divisions, reference_divisions,
            self.predicted_instances, self.instances,
            tolerance=2, distance_tolerance=0.01,
        )
        self.assertGreater(scores["predicted_events"], 0)
        self.assertGreater(scores["count_ratio"], 0.3)
        self.assertLess(scores["count_ratio"], 3.0)


class RunBranchingBaselineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        _scenario(cls.root)
        cls.dataset_root = cls.root / "Toy-Lineage"

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_end_to_end_fit_simulate_score(self):
        params, rows = run_branching_baseline(
            self.dataset_root, ["01"], ["02"], seed=2026,
            tolerance=2, distance_tolerance=0.01,
            results_dir=self.root / "results",
        )
        self.assertIn("division_rate", params)
        self.assertEqual(len(rows), 2)  # 1 sequence x (division, death)
        types = {row["event_type"] for row in rows}
        self.assertEqual(types, {"division", "death"})
        for row in rows:
            self.assertIn("f1", row)
            self.assertGreater(row["predicted_events"], 0)

    def test_predicted_events_written_next_to_results(self):
        run_branching_baseline(self.dataset_root, ["01"], ["02"], seed=2026,
                               results_dir=self.root / "results")
        written = self.root / "results" / "events_baseline_02.csv"
        self.assertTrue(written.exists())
        events = pd.read_csv(written)
        self.assertTrue({"sequence_id", "event_type", "t", "track_id", "child_track_id"} <= set(events.columns))


if __name__ == "__main__":
    unittest.main()
