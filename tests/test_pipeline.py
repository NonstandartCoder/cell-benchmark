import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

from cellbench.pipeline.corrupt import drop_instances, gaussian_image_noise, jitter_instances
from cellbench.data.ctc import convert_dataset, read_track_file
from cellbench.pipeline.rollout import evaluate_datasets
from cellbench.data.validation import validate_processed_dataset


class PipelineTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.dataset = self.root / "Toy-SIM"
        (self.dataset / "01_GT" / "TRA").mkdir(parents=True)
        (self.dataset / "01").mkdir()
        for t in range(5):
            tifffile.imwrite(self.dataset / "01" / f"t{t:03d}.tif", np.full((32, 32), t, np.uint16))
            mask = np.zeros((32, 32), np.uint16)
            if t < 2:
                mask[5 + t:8 + t, 5:8] = 1
            else:
                mask[7:10, 5:8] = 2
                mask[7:10, 12:15] = 3
            mask[20:23, 20:23] = 4
            tifffile.imwrite(self.dataset / "01_GT" / "TRA" / f"man_track{t:03d}.tif", mask)
        (self.dataset / "01_GT" / "TRA" / "man_track.txt").write_text("1 0 1 0\n2 2 4 1\n3 2 4 1\n4 0 4 0\n")
        self.output = self.root / "processed" / "Toy-SIM"

    def tearDown(self):
        self.temporary.cleanup()

    def test_full_conversion_validation_and_rollout(self):
        summary = convert_dataset(self.dataset, self.output, neighbors=2)
        self.assertEqual(summary["sequences"][0]["division_link_count"], 2)
        validation = validate_processed_dataset(self.output)
        self.assertTrue(validation["valid"], validation["errors"])
        events = pd.read_csv(self.output / "01" / "events.csv")
        self.assertNotIn("death", set(events["event_type"]))
        windows, by_horizon, result = evaluate_datasets(
            self.output.parent, ["Toy-SIM"], [1, 2], ["persistence", "constant_velocity"],
            max_windows=1, stride=1, seed=42,
        )
        self.assertFalse(windows.empty)
        self.assertEqual(set(result["model"]), {"persistence", "constant_velocity"})
        for (model, horizon), group in windows.groupby(["model", "horizon"]):
            aggregate = by_horizon.loc[
                (by_horizon["model"] == model) & (by_horizon["horizon"] == horizon),
                "rmse_normalized",
            ].iloc[0]
            self.assertLessEqual(aggregate, group["rmse_normalized"].max() + 1e-12)

    def test_track_parser_rejects_duplicates(self):
        path = self.dataset / "01_GT" / "TRA" / "man_track.txt"
        path.write_text("1 0 1 0\n1 2 3 0\n")
        with self.assertRaises(ValueError):
            read_track_file(path)

    def test_corruptions_are_deterministic(self):
        image = np.full((8, 8), 100, np.uint8)
        self.assertTrue(np.array_equal(gaussian_image_noise(image, 2, 7), gaussian_image_noise(image, 2, 7)))
        frame = pd.DataFrame({"track_id": [1, 2], "centroid_y": [1.0, 2.0], "centroid_x": [3.0, 4.0]})
        pd.testing.assert_frame_equal(jitter_instances(frame, 2, 7), jitter_instances(frame, 2, 7))
        pd.testing.assert_frame_equal(drop_instances(frame, 0.5, 7), drop_instances(frame, 0.5, 7))


if __name__ == "__main__":
    unittest.main()
