import hashlib
import math
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from cellbench.segmentation.noise_fraction import metric_definition, run_noise_fraction
from cellbench.vendor.segmentation_noise import CLASSIC, noise_components


class NoiseFractionTest(unittest.TestCase):
    def test_identical_feature_values_have_zero_noise(self):
        result = noise_components([0.0, 1.0, 2.0, 3.0], [0.0, 1.0, 2.0, 3.0])
        self.assertAlmostEqual(result["noise"], 0.0)
        self.assertAlmostEqual(result["systematic"], 0.0)
        self.assertAlmostEqual(result["random"], 0.0)

    def test_constant_offset_has_maximum_systematic_noise(self):
        result = noise_components([0.0] * 15, [2.0] * 15)
        self.assertAlmostEqual(result["noise"], 2.0)
        self.assertAlmostEqual(result["systematic"], 2.0)
        self.assertAlmostEqual(result["random"], 0.0)

    def test_components_sum_and_population_variance(self):
        result = noise_components([0, 1, 2, 4, 8], [1, 1, 0, 3, 2])
        self.assertAlmostEqual(result["noise"], result["systematic"] + result["random"])
        self.assertTrue(math.isfinite(result["noise"]))

    def test_reference_script_is_unmodified(self):
        path = Path(__file__).parents[1] / "src/cellbench/vendor/segmentation_noise.py"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        self.assertEqual(digest, "8ad8cb2c1ba4c15aaa4412abefd7ec2c04aac156fd42f399921b7c83f42d9bef")

    def test_csv_wrapper_produces_dataset_and_sequence_classic_means(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            rows = []
            for index in range(20):
                row = {"dataset": "toy", "seq": "01", "t": index, "L": 1}
                for feature in CLASSIC:
                    row[f"{feature}_A"] = float(index + 1)
                    row[f"{feature}_B"] = float(index + 1)
                    row[f"{feature}_GT"] = float(2 * index + 1)
                rows.append(row)
            source = root / "cells_features.csv"
            pd.DataFrame(rows).to_csv(source, index=False)
            output = root / "nf.csv"
            results = run_noise_fraction(source, output, min_pairs=15, by_sequence=True)
            classic = [row for row in results if row["feature"] == "classic_mean"]
            scopes = {(row["scope"], row["pair"]) for row in classic}
            self.assertIn(("dataset", "A vs B"), scopes)
            self.assertIn(("sequence", "A vs B"), scopes)
            identical = next(row for row in classic if row["scope"] == "dataset" and row["pair"] == "A vs B")
            self.assertAlmostEqual(identical["noise"], 0.0)
            self.assertTrue(output.exists())

            from cellbench.segmentation.report import plot_nf
            plotted = plot_nf(output, root / "nf.png")
            self.assertEqual(len(plotted), 3)
            self.assertEqual(set(plotted["scope"]), {"dataset"})
            self.assertTrue((root / "nf.png").exists())

    def test_definition_and_supplied_results_are_present(self):
        definition = metric_definition()
        self.assertFalse(definition["percentage_interpretation"])
        self.assertEqual(definition["variance_ddof"], 0)
        self.assertEqual(definition["direction"], "lower_is_better")
        results_path = Path(__file__).parents[1] / "results/nf_historical.csv"
        results = pd.read_csv(results_path)
        self.assertEqual(len(results), 12)
        ab_u373 = results[(results["dataset"] == "PhC-C2DH-U373") & (results["pair"] == "A vs B")].iloc[0]
        self.assertAlmostEqual(ab_u373["noise"], 0.153)


if __name__ == "__main__":
    unittest.main()
