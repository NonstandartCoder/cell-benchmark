import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from cellbench.metrics.events import evaluate_events, match_events, match_events_by_position, read_events
from cellbench.data.synthetic import generate_lineage_dataset


def _events(rows):
    return pd.DataFrame(rows, columns=["sequence_id", "event_type", "t", "track_id", "child_track_id"])


class MatchEventsTest(unittest.TestCase):
    def test_perfect_match_scores_one(self):
        reference = _events([("01", "division", 10, 1, 2), ("01", "division", 10, 1, 3)])
        counts = match_events(reference, reference, tolerance=2)
        self.assertEqual(counts.true_positive, 2)
        self.assertEqual(counts.false_positive, 0)
        self.assertEqual(counts.false_negative, 0)

    def test_temporal_tolerance_and_mismatches(self):
        reference = _events([("01", "division", 10, 1, 2), ("01", "division", 20, 5, 6)])
        predicted = _events([
            ("01", "division", 11, 1, 3),   # within tolerance: TP
            ("01", "division", 25, 5, 7),   # outside tolerance: FP + FN
            ("01", "division", 30, 7, 8),   # spurious: FP
        ])
        counts = match_events(predicted, reference, tolerance=2)
        self.assertEqual(counts.true_positive, 1)
        self.assertEqual(counts.false_positive, 2)
        self.assertEqual(counts.false_negative, 1)
        # F1 identity: 2TP / (2TP + FP + FN) = 2 / 5.
        self.assertAlmostEqual(2 * counts.true_positive / (2 * counts.true_positive + counts.false_positive + counts.false_negative), 0.4)

    def test_no_predictions_and_no_references_is_perfect(self):
        counts = match_events(_events([]), _events([]), tolerance=2)
        self.assertEqual(counts.true_positive, 0)

    def test_repeated_prediction_matches_only_once(self):
        reference = _events([("01", "division", 10, 1, 2)])
        predicted = _events([("01", "division", 10, 1, 3), ("01", "division", 11, 1, 4)])
        counts = match_events(predicted, reference, tolerance=2)
        self.assertEqual(counts.true_positive, 1)
        self.assertEqual(counts.false_positive, 1)
        self.assertEqual(counts.false_negative, 0)


class MatchEventsByPositionTest(unittest.TestCase):
    @staticmethod
    def _instances(rows):
        return pd.DataFrame(rows, columns=["track_id", "t", "centroid_y", "centroid_x"])

    def test_division_parent_missing_at_event_frame(self):
        # Division events are stamped at the first frame with children, where
        # the parent track no longer exists; the matcher must fall back to the
        # parent's last existing frame within the temporal tolerance.
        reference_instances = self._instances([
            (1, 9, 50.0, 60.0),          # parent, last frame alive
            (2, 10, 52.0, 58.0),         # child
        ])
        reference = _events([("01", "division", 10, 1, 2)])
        predicted_instances = self._instances([
            (7, 9, 50.5, 60.5),          # remapped parent, slightly shifted
        ])
        predicted = _events([("01", "division", 10, 7, 0)])
        counts = match_events_by_position(
            predicted, reference, predicted_instances, reference_instances,
            tolerance=2, distance_tolerance=0.05,
        )
        self.assertEqual(counts.true_positive, 1)
        self.assertEqual(counts.false_negative, 0)

    def test_distant_position_does_not_match(self):
        reference_instances = self._instances([(1, 9, 50.0, 60.0)])
        reference = _events([("01", "division", 10, 1, 2)])
        predicted_instances = self._instances([(7, 9, 20.0, 30.0)])
        predicted = _events([("01", "division", 10, 7, 0)])
        counts = match_events_by_position(
            predicted, reference, predicted_instances, reference_instances,
            tolerance=2, distance_tolerance=0.05,
        )
        self.assertEqual(counts.true_positive, 0)
        self.assertEqual(counts.false_negative, 1)


class EventEvaluationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        cls.summary = generate_lineage_dataset(
            cls.root, "Toy-Lineage", ("01",), frames=60, initial_cells=12,
            seed=11, division_probability=0.03, death_probability=0.02,
            entry_probability=0.08, velocity_sigma=1.0, radius=0.05,
        )
        cls.sequence_dir = cls.root / "Toy-Lineage" / "01"

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_generated_scenario_has_all_event_types(self):
        events = read_events(self.sequence_dir / "events.csv")
        types = set(events["event_type"])
        self.assertIn("division", types)
        self.assertIn("death", types)
        self.assertIn("entry", types)
        metadata = json.loads((self.sequence_dir / "metadata.json").read_text(encoding="utf-8"))
        self.assertTrue(metadata["death_ground_truth"])
        self.assertGreater(metadata["division_link_count"], 0)
        self.assertGreater(metadata["death_event_count"], 0)

    def test_perfect_prediction_scores_one(self):
        truth = read_events(self.sequence_dir / "events.csv")
        rows = evaluate_events(truth, [self.sequence_dir], {"division": 2, "death": 2})
        by_type = {row["event_type"]: row for row in rows}
        self.assertEqual(by_type["division"]["f1"], 1.0)
        self.assertEqual(by_type["death"]["f1"], 1.0)
        self.assertEqual(by_type["division"]["status"], "scored")

    def test_no_event_prediction_scores_zero_recall(self):
        rows = evaluate_events(_events([]), [self.sequence_dir], {"division": 2, "death": 2})
        by_type = {row["event_type"]: row for row in rows}
        self.assertEqual(by_type["division"]["recall"], 0.0)
        self.assertEqual(by_type["division"]["f1"], 0.0)

    def test_death_is_not_scored_without_death_ground_truth(self):
        # Build a CTC-like sequence directory without death ground truth.
        ctc_like = self.root / "NoDeath" / "01"
        ctc_like.mkdir(parents=True)
        _events([("01", "death", 5, 1, 0)]).to_csv(ctc_like / "events.csv", index=False)
        (ctc_like / "metadata.json").write_text(json.dumps({"death_ground_truth": False}))
        rows = evaluate_events(_events([]), [ctc_like], {"division": 2, "death": 2})
        by_type = {row["event_type"]: row for row in rows}
        self.assertEqual(by_type["death"]["status"], "not_scored_no_death_ground_truth")


if __name__ == "__main__":
    unittest.main()
