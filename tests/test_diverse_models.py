"""Diversity-ladder additions: per-cell tiers, foundation tier, extension slots."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from cellbench.models import available_models
from cellbench.models.foundation import FoundationTrajectoryModel
from cellbench.models.tabular import FEATURE_NAMES, GradientBoostingModel, local_features
from cellbench.pipeline.rollout import autoregressive_rollout
from cellbench.pipeline.training import train_models

try:
    import torch  # noqa: F401
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def build_toy_dataset(root: Path) -> Path:
    processed = root / "processed" / "Toy-Diversity"
    for sequence in ("01", "02"):
        path = processed / sequence
        path.mkdir(parents=True)
        rows = []
        for track in range(4):
            for t in range(24):
                rows.append({
                    "track_id": track + 1, "t": t,
                    "centroid_x": 10 + track * 12 + 0.8 * t + np.sin(t / 4 + track),
                    "centroid_y": 15 + track * 7 + 0.4 * t + np.cos(t / 5 + track),
                })
        pd.DataFrame(rows).to_csv(path / "instances.csv.gz", index=False)
        (path / "metadata.json").write_text(json.dumps({"image_shape": [96, 128]}))
    return processed.parent


class LocalFeatureTest(unittest.TestCase):
    def test_single_cell_has_finite_no_neighbor_features(self):
        features = local_features(np.array([[0.2, 0.3]]), np.array([[0.01, -0.02]]))
        self.assertEqual(features.shape, (1, len(FEATURE_NAMES)))
        self.assertTrue(np.isfinite(features).all())
        self.assertEqual(features[0, 4], 0)  # no neighbour inside the radius

    def test_neighbor_features_reflect_density(self):
        positions = np.array([[0.0, 0.0], [0.01, 0.0], [0.5, 0.5]])
        features = local_features(positions, np.zeros((3, 2)), radius=0.05)
        self.assertEqual(features[0, 4], 1)  # one neighbour inside 0.05
        self.assertEqual(features[2, 4], 0)


@unittest.skipUnless(HAS_TORCH, "torch-dependent tiers require the optional dependency")
class DiversityLadderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        cls.processed_parent = build_toy_dataset(cls.root)
        settings = {
            "grad_boost": {"max_examples_per_sequence": 8},
            "mlp_history": {"steps": 3, "batch_size": 2, "max_examples_per_sequence": 8},
            "foundation_traj": {"steps": 3, "batch_size": 2, "max_examples_per_sequence": 8},
        }
        cls.models_dir = cls.root / "models"
        train_models(cls.processed_parent, ["Toy-Diversity"], ["grad_boost", "mlp_history", "foundation_traj"],
                     cls.models_dir, settings=settings)
        cls.initial = np.array([[[0.1, 0.1], [0.4, 0.4]], [[0.102, 0.101], [0.403, 0.401]]])

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_new_tiers_are_registered(self):
        for name in ("grad_boost", "mlp_history", "foundation_traj"):
            self.assertIn(name, available_models())

    def test_grad_boost_predicts_and_roundtrips(self):
        from cellbench.models import load_model

        model = load_model(self.models_dir / "grad_boost")
        rollout = autoregressive_rollout(model, self.initial, 3, np.random.default_rng(7))
        self.assertEqual(rollout.shape, (4, 2, 2))  # [h+1, n, 2]: initial plus three steps
        self.assertTrue(np.isfinite(rollout).all())

    def test_mlp_history_is_deterministic_across_reload(self):
        from cellbench.models import load_model

        first = autoregressive_rollout(load_model(self.models_dir / "mlp_history"), self.initial, 3, np.random.default_rng(5))
        second = autoregressive_rollout(load_model(self.models_dir / "mlp_history"), self.initial, 3, np.random.default_rng(5))
        np.testing.assert_allclose(first, second, atol=1e-7)

    def test_foundation_flags_pretrained_backbone_honestly(self):
        from cellbench.models import load_model

        artifact = json.loads((self.models_dir / "foundation_traj" / "model.json").read_text())
        self.assertFalse(artifact["training"]["pretrained_backbone"])
        # A saved checkpoint doubles as a backbone source for the flag flip.
        fine_tuned = FoundationTrajectoryModel(seed=0, pretrained_path=self.models_dir / "foundation_traj")
        fine_tuned.fit([(f"Toy-Diversity/01", self.processed_parent / "Toy-Diversity" / "01")],
                       steps=2, batch_size=1, max_examples_per_sequence=8, seed=0)
        self.assertTrue(fine_tuned.training_summary["pretrained_backbone"])

    def test_foundation_rejects_missing_backbone_path(self):
        fine_tuned = FoundationTrajectoryModel(seed=0, pretrained_path=self.root / "missing")
        with self.assertRaises(FileNotFoundError):
            fine_tuned.fit([(f"Toy-Diversity/01", self.processed_parent / "Toy-Diversity" / "01")],
                           steps=1, max_examples_per_sequence=8, seed=0)


class ExtensionSlotsTest(unittest.TestCase):
    def test_extension_slots_declared_with_blockers(self):
        config = yaml.safe_load(Path("configs/datasets.yaml").read_text(encoding="utf-8"))
        slots = config["extension_slots"]
        self.assertEqual(set(slots), {"lineage_3d", "death_ground_truth", "low_frame_rate"})
        for slot in slots.values():
            self.assertIn("blocker", slot)
            self.assertIn("candidate", slot)
        # The 3D lineage candidate is declared but not core and not yet supported.
        entry = config["datasets"]["Fluo-N3DH-CE"]
        self.assertFalse(entry["core"])
        self.assertEqual(entry["status"], "pending_3d_converter")


if __name__ == "__main__":
    unittest.main()
