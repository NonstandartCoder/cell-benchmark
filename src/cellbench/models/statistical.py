"""Executable persistence, constant-velocity, PRW and OU models."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .base import DynamicsModel, iter_transitions, read_json, write_json


def _covariance(values: np.ndarray, floor: float = 1e-10) -> np.ndarray:
    if len(values) < 2:
        return np.eye(2) * floor
    covariance = np.cov(values, rowvar=False, ddof=1)
    covariance = np.atleast_2d(covariance) + np.eye(2) * floor
    return covariance


def _json_parameters(value: Any):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {key: _json_parameters(item) for key, item in value.items()}
    return value


class PersistenceModel(DynamicsModel):
    name = "persistence"
    requires_training = False

    def fit(self, datasets, **kwargs):
        return {"model": self.name, "fitted": False, "datasets": [name for name, _ in datasets]}

    def predict_next(self, positions, velocities, rng):
        return np.zeros_like(positions, dtype=float)

    def save(self, directory):
        write_json(Path(directory) / "model.json", self.artifact_dict())

    @classmethod
    def load(cls, directory):
        read_json(Path(directory) / "model.json")
        return cls()


class ConstantVelocityModel(PersistenceModel):
    name = "constant_velocity"

    def predict_next(self, positions, velocities, rng):
        return np.asarray(velocities, dtype=float).copy()


class PRWModel(DynamicsModel):
    name = "prw"
    stochastic = True

    def __init__(self, mean=None, covariance=None):
        self.mean = np.zeros(2) if mean is None else np.asarray(mean, dtype=float)
        self.covariance = np.eye(2) * 1e-10 if covariance is None else np.asarray(covariance, dtype=float)

    def fit(self, datasets, max_examples_per_sequence=256, seed=0, **kwargs):
        values = [target for _, _, target, _ in iter_transitions(datasets, max_examples_per_sequence, seed, min_history=1)]
        if not values:
            raise ValueError("PRW requires at least one observed transition")
        increments = np.concatenate(values, axis=0)
        self.mean = increments.mean(axis=0)
        self.covariance = _covariance(increments - self.mean)
        return {
            "model": self.name, "n_increments": len(increments), "n_datasets": len(datasets),
            "mean_normalized_displacement": self.mean.tolist(),
            "covariance_normalized_displacement": self.covariance.tolist(),
        }

    def predict_next(self, positions, velocities, rng):
        return rng.multivariate_normal(self.mean, self.covariance, size=len(positions))

    def save(self, directory):
        artifact = self.artifact_dict()
        artifact["parameters"] = _json_parameters({"mean": self.mean, "covariance": self.covariance})
        write_json(Path(directory) / "model.json", artifact)

    @classmethod
    def load(cls, directory):
        artifact = read_json(Path(directory) / "model.json")
        return cls(**artifact["parameters"])


class OUModel(PRWModel):
    """Two-dimensional velocity AR(1), the discrete Ornstein-Uhlenbeck process."""

    name = "ou"

    def __init__(self, mean=None, covariance=None, stationary_mean=None, transition=None):
        super().__init__(mean, covariance)
        self.stationary_mean = np.zeros(2) if stationary_mean is None else np.asarray(stationary_mean, dtype=float)
        self.transition = np.zeros((2, 2)) if transition is None else np.asarray(transition, dtype=float)

    def fit(self, datasets, max_examples_per_sequence=256, seed=0, ridge=1e-6, **kwargs):
        pairs = []
        increments = []
        for previous, current, target, _ in iter_transitions(datasets, max_examples_per_sequence, seed, min_history=2):
            pairs.append(np.concatenate([current - previous, target], axis=1))
            increments.append(target)
        if not pairs:
            raise ValueError("OU requires at least one pair of consecutive velocities")
        pair_array = np.concatenate(pairs, axis=0)
        x, y = pair_array[:, :2], pair_array[:, 2:]
        self.stationary_mean = x.mean(axis=0)
        centered = x - self.stationary_mean
        # Full matrix permits cross-axis coupling. Ridge is scaled to the data.
        scale = max(float(np.trace(centered.T @ centered)) / max(1, len(x)), 1e-12)
        self.transition = np.linalg.solve(
            centered.T @ centered + np.eye(2) * ridge * scale,
            centered.T @ (y - self.stationary_mean),
        ).T
        eigenvalues = np.linalg.eigvals(self.transition)
        radius = float(np.max(np.abs(eigenvalues))) if len(eigenvalues) else 0.0
        if radius > 0.995:
            self.transition *= 0.995 / radius
        residual = y - self.stationary_mean - centered @ self.transition.T
        self.mean = self.stationary_mean
        self.covariance = _covariance(residual)
        return {
            "model": self.name, "n_velocity_pairs": len(pair_array), "n_datasets": len(datasets),
            "spectral_radius": min(radius, 0.995),
            "stationary_mean_normalized_velocity": self.stationary_mean.tolist(),
            "transition_matrix": self.transition.tolist(),
            "residual_covariance": self.covariance.tolist(),
        }

    def predict_next(self, positions, velocities, rng):
        mean = self.stationary_mean + (velocities - self.stationary_mean) @ self.transition.T
        return mean + rng.multivariate_normal(np.zeros(2), self.covariance, size=len(positions))

    def save(self, directory):
        artifact = self.artifact_dict()
        artifact["parameters"] = _json_parameters({
            "mean": self.mean, "covariance": self.covariance,
            "stationary_mean": self.stationary_mean, "transition": self.transition,
        })
        write_json(Path(directory) / "model.json", artifact)

    @classmethod
    def load(cls, directory):
        artifact = read_json(Path(directory) / "model.json")
        return cls(**artifact["parameters"])
