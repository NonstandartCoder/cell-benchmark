import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from cellbench.models import available_models, load_model
from cellbench.models.cpm import CPMModel, LatticeCPM
from cellbench.models.features import FEATURE_DIM, knn_graph
from cellbench.models.neural import ConditionalDiffusionModel
from cellbench.pipeline.rollout import autoregressive_rollout
from cellbench.pipeline.training import train_models, training_datasets


class ConstantModel:
    name = "constant_test"
    def predict_next(self, positions, velocities, rng):
        return np.full_like(positions, 0.01)


class ModelImplementationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        cls.processed = cls.root / "processed" / "Toy-Dynamics"
        for sequence in ("01", "02"):
            path = cls.processed / sequence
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
        settings = {
            "prw": {"max_examples_per_sequence": 6}, "ou": {"max_examples_per_sequence": 6},
            "cpm": {"max_examples_per_sequence": 3, "calibration_examples": 1},
            "gnn": {"steps": 2, "batch_size": 1, "max_examples_per_sequence": 6},
            "diffusion": {"steps": 2, "batch_size": 1, "max_examples_per_sequence": 6},
            "neural_sde": {"steps": 2, "batch_size": 1, "max_examples_per_sequence": 6},
            "grad_boost": {"max_examples_per_sequence": 6},
            "mlp_history": {"steps": 2, "batch_size": 1, "max_examples_per_sequence": 6},
            "foundation_traj": {"steps": 2, "batch_size": 1, "max_examples_per_sequence": 6},
        }
        cls.models_dir = cls.root / "models"
        cls.manifest = train_models(
            cls.processed.parent, ["Toy-Dynamics"], available_models(), cls.models_dir, settings=settings,
        )
        cls.initial = np.array([[[0.1, 0.1], [0.4, 0.4]], [[0.102, 0.101], [0.403, 0.401]]])

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_train_split_contains_only_01(self):
        selected = training_datasets(self.processed.parent, ["Toy-Dynamics"], ("01",))
        self.assertEqual([path.name for _, path in selected], ["01"])
        neural = json.loads((self.models_dir / "gnn" / "model.json").read_text())
        self.assertTrue(all(item.endswith("/01") or item == "Toy-Dynamics" for item in neural["training"]["fit_datasets"]))

    def test_all_checkpoints_roundtrip_and_reproduce_rollout(self):
        for name in available_models():
            with self.subTest(model=name):
                model = load_model(self.models_dir / name)
                first = autoregressive_rollout(model, self.initial, 3, np.random.default_rng(19))
                second = autoregressive_rollout(load_model(self.models_dir / name), self.initial, 3, np.random.default_rng(19))
                self.assertEqual(first.shape, (4, 2, 2))
                self.assertTrue(np.isfinite(first).all())
                np.testing.assert_allclose(first, second, atol=1e-7)

    def test_rollout_is_autoregressive_and_identity_preserving(self):
        result = autoregressive_rollout(ConstantModel(), self.initial, 3, np.random.default_rng(0))
        expected = self.initial[-1][None, :, :] + np.arange(4)[:, None, None] * 0.01
        np.testing.assert_allclose(result, expected)

    def test_ou_is_stable_and_prw_is_fitted(self):
        ou = load_model(self.models_dir / "ou")
        self.assertLessEqual(max(abs(np.linalg.eigvals(ou.transition))), 0.995001)
        prw = load_model(self.models_dir / "prw")
        self.assertGreater(prw.mean[0], 0)
        self.assertTrue(np.all(np.linalg.eigvalsh(prw.covariance) > 0))

    def test_graph_features_include_single_cell(self):
        graph = knn_graph(np.array([[0.2, 0.3]]), np.zeros((1, 2)))
        self.assertEqual(graph.features.shape, (1, FEATURE_DIM))
        self.assertEqual(graph.edge_index.shape, (2, 0))
        self.assertEqual(graph.features[0, -1], 1)

    def test_cpm_copy_attempts_preserve_all_cells(self):
        lattice = LatticeCPM(size=32, radius=2)
        positions = np.array([[0.3, 0.3], [0.6, 0.6], [0.4, 0.7]])
        lattice.initialize(positions, np.random.default_rng(2))
        for _ in range(3):
            lattice.step(np.ones((3, 2)) * 0.01, np.random.default_rng(3))
        self.assertTrue(np.all(lattice.volumes[1:] > 0))
        self.assertEqual(len(np.unique(lattice.field)) - 1, 3)
        self.assertTrue(np.isfinite(lattice.centroids(3)).all())

    def test_diffusion_uses_noisy_state_and_has_valid_schedule(self):
        model = ConditionalDiffusionModel(diffusion_steps=5)
        self.assertTrue(np.all(np.diff(model.alpha_bars) < 0))
        graph = knn_graph(np.array([[0.2, 0.3], [0.4, 0.5]]), np.zeros((2, 2)))
        import torch
        features = torch.from_numpy(graph.features)
        edges = torch.from_numpy(graph.edge_index)
        embedding = torch.zeros((2, model.time_dim))
        zero = torch.zeros((2, 2))
        one = torch.ones((2, 2))
        first = model.network(features, edges, embedding, extra=zero)
        second = model.network(features, edges, embedding, extra=one)
        self.assertFalse(torch.allclose(first, second))


if __name__ == "__main__":
    unittest.main()
