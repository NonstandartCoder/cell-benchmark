"""Per-cell non-graph tiers: deep MLP on motion/density features and classical
gradient-boosted regression.

Both tiers close the model-diversity gap between the stochastic classical
models (PRW, OU) and the graph family: they see per-cell scalar features only
(current velocity, speed, nearest-neighbour distance, neighbour count inside
the protocol radius) and never exchange messages between cells. The feature
builder depends only on the observed context, exactly like the graph features.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .base import DynamicsModel, iter_transitions, read_json, write_json

FEATURE_NAMES = ["vx", "vy", "speed", "nearest_neighbor_distance", "neighbors_within_radius"]


def local_features(positions: np.ndarray, velocities: np.ndarray, radius: float = 0.05) -> np.ndarray:
    """[n, 5] per-cell features from observed positions and velocities.

    Single-cell populations are valid: the distance features degrade to
    ``no neighbour`` constants instead of infinities.
    """
    positions = np.asarray(positions, dtype=float)
    velocities = np.asarray(velocities, dtype=float)
    if positions.ndim != 2 or positions.shape[1] != 2 or positions.shape != velocities.shape:
        raise ValueError("positions and velocities must be [n, 2] arrays of equal shape")
    if len(positions) == 0:
        raise ValueError("Feature extraction requires at least one cell")
    diffs = positions[:, None, :] - positions[None, :, :]
    distances = np.sqrt((diffs ** 2).sum(axis=2))
    np.fill_diagonal(distances, np.inf)
    nearest = distances.min(axis=1)
    nearest = np.where(np.isfinite(nearest), nearest, 1.0)
    neighbors = (distances < radius).sum(axis=1).astype(float)
    speed = np.linalg.norm(velocities, axis=1)
    # float32: torch consumers need it; sklearn converts internally anyway.
    return np.column_stack([
        velocities, speed, nearest, neighbors,
    ]).astype(np.float32)


class _TabularFitMixin:
    """Shared transition collection for the per-cell tiers."""

    local_radius = 0.05
    target_scale = 100.0

    def _collect(self, datasets, max_examples_per_sequence, seed):
        examples = []
        for previous, current, target, info in iter_transitions(
            datasets, max_examples_per_sequence, seed, min_history=2,
        ):
            velocity = current - previous
            examples.append((
                local_features(current, velocity, self.local_radius),
                target,
                info,
            ))
        if not examples:
            raise ValueError(f"{self.name} requires observed two-history transitions")
        return examples


class MLPHistoryModel(DynamicsModel, _TabularFitMixin):
    """Deep non-graph baseline: per-cell MLP on motion and density scalars.

    Deliberately without message passing: any improvement of the graph family
    over this tier must come from relational aggregation, not from depth.
    """

    name = "mlp_history"
    stochastic = False
    hidden_dim = 48

    def __init__(self, hidden_dim=48, local_radius=0.05, seed=0, training=None, graph_mode="knn", graph_radius=0.05):
        from .neural import _require_torch

        _require_torch()
        import torch
        from torch import nn

        self.hidden_dim = int(hidden_dim)
        # local_radius defaults to the protocol graph radius in diagonal units.
        self.local_radius = float(graph_radius if graph_radius is not None else local_radius)
        self.seed = int(seed)
        self.training_summary = training or {}
        torch.manual_seed(self.seed)
        self.network = nn.Sequential(
            nn.Linear(len(FEATURE_NAMES), self.hidden_dim), nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim), nn.SiLU(),
            nn.Linear(self.hidden_dim, 2),
        )

    def parameters_dict(self):
        return {
            "hidden_dim": self.hidden_dim, "local_radius": self.local_radius,
            "seed": self.seed, "training": self.training_summary,
            "graph_mode": "knn", "graph_radius": self.local_radius,
        }

    def fit(self, datasets, steps=200, learning_rate=2e-3, batch_size=4,
            max_examples_per_sequence=192, seed=0, **kwargs):
        import torch

        torch.manual_seed(int(seed))
        torch.set_num_threads(max(1, min(2, torch.get_num_threads())))
        examples = self._collect(datasets, max_examples_per_sequence, int(seed))
        rng = np.random.default_rng(int(seed))
        optimizer = torch.optim.AdamW(self.network.parameters(), lr=learning_rate, weight_decay=1e-5)
        self.network.train()
        losses = []
        for step in range(int(steps)):
            selected = rng.choice(len(examples), size=min(batch_size, len(examples)), replace=False)
            optimizer.zero_grad(set_to_none=True)
            loss = sum(
                torch.nn.functional.mse_loss(
                    self.network(torch.from_numpy(examples[int(index)][0])),
                    torch.from_numpy(examples[int(index)][1].astype(np.float32)) * self.target_scale,
                )
                for index in selected
            ) / len(selected)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 5.0)
            optimizer.step()
            losses.append(float(loss.detach()))
            if not np.isfinite(losses[-1]):
                raise FloatingPointError(f"Non-finite {self.name} loss at step {step}")
        self.network.eval()
        self.training_summary = {
            "steps": int(steps), "batch_size": int(batch_size), "learning_rate": float(learning_rate),
            "n_examples": len(examples), "initial_loss": losses[0],
            "final_loss_20_step_mean": float(np.mean(losses[-20:])),
            "seed": int(seed), "device": "cpu", "target_scale": self.target_scale,
            "local_radius": self.local_radius, "fit_datasets": [name for name, _ in datasets],
        }
        return self.training_summary

    def predict_next(self, positions, velocities, rng):
        import torch

        features = torch.from_numpy(local_features(positions, velocities, self.local_radius))
        with torch.no_grad():
            output = self.network(features).numpy()
        if not np.isfinite(output).all():
            raise FloatingPointError(f"Non-finite {self.name} prediction")
        return output / self.target_scale

    def save(self, directory):
        import torch

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        artifact = self.artifact_dict()
        artifact["parameters"] = self.parameters_dict()
        artifact["training"] = self.training_summary
        write_json(directory / "model.json", artifact)
        torch.save({"state_dict": self.network.state_dict()}, directory / "weights.pt")

    @classmethod
    def load(cls, directory):
        import torch

        artifact = read_json(Path(directory) / "model.json")
        model = cls(**{key: value for key, value in artifact["parameters"].items() if key != "training"})
        state = torch.load(Path(directory) / "weights.pt", map_location="cpu", weights_only=True)
        model.network.load_state_dict(state["state_dict"])
        model.network.eval()
        model.training_summary = artifact.get("training", {})
        return model


class GradientBoostingModel(DynamicsModel, _TabularFitMixin):
    """Classical ML tier: gradient-boosted trees on the same per-cell features.

    Two independent regressors (dx, dy) with the observed context as input.
    The checkpoint stores estimator state only, no executable code.
    """

    name = "grad_boost"
    stochastic = False

    def __init__(self, local_radius=0.05, training=None, graph_mode="knn", graph_radius=0.05, **kwargs):
        self.local_radius = float(graph_radius if graph_radius is not None else local_radius)
        self.training_summary = training or {}
        self.regressors = None

    def parameters_dict(self):
        return {
            "local_radius": self.local_radius, "training": self.training_summary,
            "graph_mode": "knn", "graph_radius": self.local_radius,
        }

    def fit(self, datasets, max_examples_per_sequence=192, seed=0, learning_rate=0.1, **kwargs):
        try:
            from sklearn.ensemble import HistGradientBoostingRegressor
        except ImportError as error:  # pragma: no cover - exercised only without sklearn
            raise ImportError("grad_boost requires the 'scikit-learn' dependency") from error
        examples = self._collect(datasets, max_examples_per_sequence, int(seed))
        features = np.concatenate([item[0] for item in examples], axis=0)
        targets = np.concatenate([item[1] for item in examples], axis=0) * self.target_scale
        if not np.isfinite(features).all() or not np.isfinite(targets).all():
            raise FloatingPointError(f"Non-finite {self.name} training data")
        self.regressors = [
            HistGradientBoostingRegressor(random_state=int(seed), learning_rate=learning_rate)
            for _ in range(2)
        ]
        for axis, regressor in enumerate(self.regressors):
            regressor.fit(features, targets[:, axis])
        self.training_summary = {
            "n_examples": len(examples), "n_cells": int(len(features)),
            "n_estimators_per_axis": [estimator.n_iter_ for estimator in self.regressors],
            "seed": int(seed), "target_scale": self.target_scale,
            "local_radius": self.local_radius, "feature_names": FEATURE_NAMES,
            "fit_datasets": [name for name, _ in datasets],
            "train_loss_axiswise": [
                float(np.mean((regressor.predict(features) - targets[:, axis]) ** 2))
                for axis, regressor in enumerate(self.regressors)
            ],
        }
        return self.training_summary

    def predict_next(self, positions, velocities, rng):
        if self.regressors is None:
            raise ValueError(f"{self.name} must be fitted or loaded before prediction")
        features = local_features(positions, velocities, self.local_radius)
        output = np.column_stack([
            regressor.predict(features) for regressor in self.regressors
        ])
        if not np.isfinite(output).all():
            raise FloatingPointError(f"Non-finite {self.name} prediction")
        return output / self.target_scale

    def save(self, directory):
        import pickle

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        artifact = self.artifact_dict()
        artifact["parameters"] = self.parameters_dict()
        artifact["training"] = self.training_summary
        write_json(directory / "model.json", artifact)
        if self.regressors is not None:
            with open(directory / "regressors.pkl", "wb") as handle:
                pickle.dump(self.regressors, handle, protocol=5)

    @classmethod
    def load(cls, directory):
        import pickle

        artifact = read_json(Path(directory) / "model.json")
        model = cls(**{key: value for key, value in artifact["parameters"].items() if key != "training"})
        weights = Path(directory) / "regressors.pkl"
        if weights.exists():
            with open(weights, "rb") as handle:
                model.regressors = pickle.load(handle)
        model.training_summary = artifact.get("training", {})
        return model
