"""Tests for the masks -> cells_features.csv converter (segmentation axis)."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from cellbench.segmentation.mask_features import (
    build_cells_features,
    frame_features,
    match_frame,
    run_masks_to_features,
)
from cellbench.segmentation.noise_fraction import run_noise_fraction


def _circle(canvas, center_y, center_x, radius, value=1):
    yy, xx = np.ogrid[:canvas.shape[0], :canvas.shape[1]]
    mask = (yy - center_y) ** 2 + (xx - center_x) ** 2 <= radius ** 2
    canvas[mask] = value
    return canvas


class FrameFeaturesTest(unittest.TestCase):
    def test_circle_circularity_and_solidity(self):
        canvas = np.zeros((100, 100), dtype=np.uint8)
        _circle(canvas, 50, 50, 10)
        features = frame_features(canvas)
        self.assertEqual(len(features), 1)
        entry = features[1]
        self.assertAlmostEqual(entry["area"] if "area" in entry else np.exp(entry["log_area"]), np.pi * 100, delta=6)
        self.assertGreater(entry["circularity"], 0.9)   # perfect circle
        self.assertGreater(entry["solidity"], 0.85)     # rasterized convex region
        self.assertAlmostEqual(entry["aspect_ratio"], 1.0, delta=0.1)

    def test_border_contact_detected(self):
        canvas = np.zeros((100, 100), dtype=np.uint8)
        _circle(canvas, 2, 50, 10)  # touches the top border
        entry = frame_features(canvas)[1]
        self.assertTrue(entry["border_contact"])


class MatchFrameTest(unittest.TestCase):
    def test_identical_masks_match_one_to_one(self):
        gt = np.zeros((120, 120), dtype=np.uint8)
        _circle(gt, 30, 30, 8, value=1)
        _circle(gt, 80, 90, 8, value=2)
        matching = match_frame(gt, gt.copy())
        self.assertEqual(matching.gt_count, 2)
        self.assertEqual(len(matching.matched), 2)
        self.assertGreater(min(matching.ious.values()), 0.99)
        self.assertEqual(matching.merged_rate, 0.0)

    def test_shifted_mask_loses_match_below_threshold(self):
        gt = np.zeros((120, 120), dtype=np.uint8)
        _circle(gt, 60, 60, 8, value=1)
        shifted = np.zeros_like(gt)
        _circle(shifted, 60, 78, 8, value=1)  # 18 px apart: no overlap
        matching = match_frame(gt, shifted)
        self.assertEqual(len(matching.matched), 0)

    def test_merged_mask_detected(self):
        gt = np.zeros((120, 120), dtype=np.uint8)
        _circle(gt, 50, 40, 9, value=1)
        _circle(gt, 50, 60, 9, value=2)
        model = np.zeros_like(gt)  # one blob covering both cells
        _circle(model, 50, 50, 18, value=1)
        matching = match_frame(gt, model)
        self.assertEqual(matching.model_count, 1)
        self.assertEqual(matching.merged_rate, 1.0)


def _toy_masks(count=6):
    """(gt_masks, model_a, model_b): A = consistent erosion, B = jittered radii."""
    gt_masks, model_a, model_b = [], [], []
    rng = np.random.default_rng(3)
    for t in range(count):
        gt = np.zeros((100, 100), dtype=np.uint8)
        _circle(gt, 40 + 2 * t, 50, 10, value=1)
        _circle(gt, 70, 20 + t, 7, value=2)
        gt_masks.append(gt)
        a = np.zeros_like(gt)
        _circle(a, 40 + 2 * t, 50, 10 - 1, value=1)
        _circle(a, 70, 20 + t, 7 - 1, value=2)
        model_a.append(a)
        b = np.zeros_like(gt)
        _circle(b, 40 + 2 * t, 50, int(rng.integers(8, 12)), value=1)
        _circle(b, 70, 20 + t, int(rng.integers(6, 9)), value=2)
        model_b.append(b)
    return gt_masks, model_a, model_b


class BuildCellsFeaturesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gt_masks, cls.model_a, cls.model_b = _toy_masks()

    def test_rows_carry_all_model_columns(self):
        features, companion = build_cells_features("Toy", "01", self.gt_masks,
                                                   {"GT": self.gt_masks, "A": self.model_a, "B": self.model_b})
        self.assertEqual(len(features), 12)  # 2 cells x 6 frames
        for column in ("log_area_A", "log_area_B", "log_area_GT",
                       "circularity_A", "solidity_B", "aspect_ratio_GT"):
            self.assertIn(column, features.columns)
        self.assertTrue((features["t"] == features.index // 2).all())

    def test_companion_reports_coverage(self):
        _, companion = build_cells_features("Toy", "01", self.gt_masks,
                                            {"GT": self.gt_masks, "A": self.model_a, "B": self.model_b})
        frame = pd.DataFrame(companion)
        self.assertTrue((frame["coverage_A"] == 1.0).all())
        self.assertTrue((frame["coverage_GT"] == 1.0).all())
        self.assertTrue((frame["matched_A"] == 2).all())
        self.assertGreater(frame["median_iou"].min(), 0.5)

    def test_roundtrip_through_noise_fraction(self):
        features, _ = build_cells_features("Toy", "01", self.gt_masks,
                                           {"GT": self.gt_masks, "A": self.model_a, "B": self.model_b})
        with tempfile.TemporaryDirectory() as temporary:
            csv_path = Path(temporary) / "cells_features.csv"
            nf_path = Path(temporary) / "nf.csv"
            features.to_csv(csv_path, index=False)
            rows = run_noise_fraction(csv_path, nf_path, min_pairs=10, by_sequence=True)
            self.assertTrue(rows)
            produced = pd.read_csv(nf_path)
            self.assertIn("classic_mean", set(produced["feature"]))
            # NF disagreement values must be finite and non-negative; the NF
            # scale (relative to population variance) is asserted only in the
            # joint pilot against real masks.
            self.assertTrue((produced.noise >= 0).all())

    def test_empty_shape_index_when_disabled(self):
        features, _ = build_cells_features("Toy", "01", self.gt_masks,
                                           {"GT": self.gt_masks, "A": self.model_a, "B": self.model_b},
                                           shape_index=None)
        self.assertTrue(features["shape_index_A"].isna().all())

    def test_shape_index_filled_by_default(self):
        features, _ = build_cells_features("Toy", "01", self.gt_masks,
                                           {"GT": self.gt_masks, "A": self.model_a, "B": self.model_b})
        self.assertFalse(features["shape_index_A"].isna().all())


class RunMasksToFeaturesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gt_masks, cls.model_a, cls.model_b = _toy_masks()

    def test_end_to_end_from_tiff_files(self):
        from skimage import io as skio
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            gt_dir, a_dir, b_dir = root / "gt", root / "A", root / "B"
            for directory in (gt_dir, a_dir, b_dir):
                directory.mkdir()
            features_expected = None
            for index, (gt, a, b) in enumerate(zip(self.gt_masks, self.model_a, self.model_b)):
                skio.imsave(gt_dir / f"mask_{index:03d}.tif", gt, check_contrast=False)
                skio.imsave(a_dir / f"mask_{index:03d}.tif", a, check_contrast=False)
                skio.imsave(b_dir / f"mask_{index:03d}.tif", b, check_contrast=False)
            provenance = run_masks_to_features(
                gt_dir, {"GT": gt_dir, "A": a_dir, "B": b_dir}, "Toy", "01",
                root / "cells_features.csv", root / "companion.csv", root / "provenance.json",
            )
            written = pd.read_csv(root / "cells_features.csv")
            self.assertEqual(len(written), 12)
            self.assertIn("assumption", provenance["shape_index_status"])
            report = pd.read_csv(root / "companion.csv")
            self.assertEqual(len(report), 6)
            self.assertTrue((report["matched_A"] == 2).all())
            nf_path = root / "nf.csv"
            run_noise_fraction(root / "cells_features.csv", nf_path, min_pairs=10, by_sequence=True)
            produced = pd.read_csv(nf_path)
            self.assertIn("classic_mean", set(produced["feature"]))


if __name__ == "__main__":
    unittest.main()
