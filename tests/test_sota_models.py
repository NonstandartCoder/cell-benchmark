"""Round-trip and correctness tests for the SOTA tier (gns, egnn, foundation_big)."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


class SOTATierTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        cls.processed = cls.root / "processed" / "Toy-Dyn"
        for sequence in ("01", "02"):
            path = cls.processed / sequence
            path.mkdir(parents=True)
            rows = []
            for track in range(6):
                for t in range(30):
                    rows.append({
                        "track_id": track + 1, "t": t,
                        "centroid_x": 20 + track * 15 + 0.7 * t + np.sin(t / 4 + track),
                        "centroid_y": 25 + track * 9 + 0.3 * t + np.cos(t / 5 + track),
                    })
            pd.DataFrame(rows).to_csv(path / "instances.csv.gz", index=False)
            (path / "metadata.json").write_text(json.dumps({"image_shape": [220, 320]}))
        cls.datasets = [("Toy-Dyn/01", cls.processed / "01")]

    def _roundtrip(self, name, settings):
        from cellbench.models import load_model
        from cellbench.pipeline.rollout import autoregressive_rollout
        from cellbench.pipeline.training import train_models
        out = Path(self.temporary.name) / f"sota_{name}"
        train_models(self.processed.parent, ["Toy-Dyn"], [name], out, settings=settings)
        model = load_model(out / name)
        rng = np.random.default_rng(0)
        positions = np.random.default_rng(1).normal(0.5, 0.1, size=(2, 6, 2))
        displacement = model.predict_next(positions[-1], positions[-1] - positions[-2], rng)
        self.assertEqual(displacement.shape, (6, 2))
        self.assertTrue(np.isfinite(displacement).all())
        trajectory = autoregressive_rollout(model, positions, 8, rng)
        self.assertEqual(trajectory.shape, (9, 6, 2))
        self.assertTrue(np.isfinite(trajectory).all())
        return model

    def test_gns_roundtrip(self):
        self._roundtrip("gns", {"gns": {"latent": 32, "blocks": 2, "steps": 25,
                                        "batch_size": 4, "unroll": 2, "max_examples_per_sequence": 48}})

    def test_egnn_roundtrip(self):
        self._roundtrip("egnn", {"egnn": {"latent": 32, "layers": 2, "steps": 25,
                                          "batch_size": 4, "unroll": 2, "max_examples_per_sequence": 48}})

    def test_foundation_big_roundtrip(self):
        model = self._roundtrip("foundation_big", {"foundation_big": {
            "steps": 20, "batch_size": 4, "max_examples_per_sequence": 48,
            "constructor": {"hidden_dim": 32, "layers": 2, "heads": 2}}})
        self.assertEqual(model.name, "foundation_big")

    def test_egnn_rotation_equivariance(self):
        """Rotating positions and velocities by 90 deg must rotate the prediction."""
        import torch
        from cellbench.models.egnn import EGNNModel
        model = EGNNModel(latent=32, layers=2, neighbors=4, seed=0)
        model.network.eval()
        rng = np.random.default_rng(3)
        positions = rng.normal(0.5, 0.15, size=(7, 2)).astype(np.float32)
        velocities = rng.normal(0.0, 0.02, size=(7, 2)).astype(np.float32)
        rotation = np.array([[0.0, -1.0], [1.0, 0.0]], dtype=np.float32)

        def predict(pos, vel):
            from cellbench.models.features import knn_graph
            edges = torch.from_numpy(np.asarray(knn_graph(pos, np.zeros_like(pos), 4).edge_index, dtype=np.int64))
            with torch.no_grad():
                return model.network(torch.from_numpy(vel), torch.from_numpy(pos), edges).numpy()

        direct = predict(positions, velocities)
        rotated = predict(positions @ rotation.T, velocities @ rotation.T)
        np.testing.assert_allclose(rotated, direct @ rotation.T, atol=1e-4)

    def test_registry_lists_sota_tier(self):
        from cellbench.models import available_models
        for name in ("gns", "egnn", "foundation_big"):
            self.assertIn(name, available_models())
