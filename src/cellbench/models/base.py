"""Common model contract.

All positions, velocities and displacements in this module are normalized by the
image diagonal. A model consumes only the observed/predicted context and never
receives future ground truth during a rollout.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd

MODEL_API_VERSION = 1


@dataclass
class TrainingExample:
    """One observed one-step graph transition."""

    dataset: str
    sequence: str
    frame: int
    features: np.ndarray
    edge_index: np.ndarray
    target: np.ndarray


class DynamicsModel(ABC):
    """Fit/save/load and autoregressive next-displacement interface."""

    name = "abstract"
    stochastic = False
    requires_training = True
    capabilities = {
        "positions": True,
        "fixed_population": True,
        "division": False,
        "death": False,
        "dense_masks": False,
    }

    @abstractmethod
    def fit(self, datasets: list[tuple[str, Path]], **kwargs: Any) -> dict[str, Any]:
        """Fit on canonical datasets and return a JSON-serializable summary."""

    @abstractmethod
    def predict_next(
        self,
        positions: np.ndarray,
        velocities: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Return an [n_cells, 2] displacement for one frame."""

    @abstractmethod
    def save(self, directory: Path) -> None:
        """Save a self-contained model artifact."""

    @classmethod
    @abstractmethod
    def load(cls, directory: Path) -> "DynamicsModel":
        """Load a model artifact without code in the checkpoint."""

    def artifact_dict(self) -> dict[str, Any]:
        return {
            "api_version": MODEL_API_VERSION,
            "model": self.name,
            "stochastic": self.stochastic,
            "capabilities": self.capabilities,
        }


def sequence_arrays(sequence_dir: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    instances = pd.read_csv(sequence_dir / "instances.csv.gz")
    metadata = json.loads((sequence_dir / "metadata.json").read_text(encoding="utf-8"))
    required = {"track_id", "t", "centroid_x", "centroid_y"}
    if not required.issubset(instances.columns):
        raise ValueError(f"Missing columns {required - set(instances.columns)} in {sequence_dir}")
    if instances.duplicated(["track_id", "t"]).any():
        raise ValueError(f"Duplicate track/frame rows in {sequence_dir}")
    return instances, metadata


def iter_transitions(
    datasets: list[tuple[str, Path]],
    max_examples_per_sequence: int = 256,
    seed: int = 0,
    min_history: int = 2,
) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]]:
    """Yield positions, previous velocities, next displacements and provenance.

    Sampling is at transition level; every transition retains all visible cells.
    Tracks need two observed positions so a previous velocity is well-defined.
    """
    rng = np.random.default_rng(seed)
    for dataset, root in datasets:
        sequence_dirs = [root] if (root / "metadata.json").exists() else sorted(path for path in root.iterdir() if path.is_dir())
        for sequence_dir in sequence_dirs:
            instances, metadata = sequence_arrays(sequence_dir)
            diagonal = float(metadata.get("frame_diagonal_px", np.hypot(*metadata["image_shape"])))
            if not np.isfinite(diagonal) or diagonal <= 0:
                raise ValueError(f"Invalid frame diagonal in {sequence_dir}")
            pivot = instances.pivot(index="t", columns="track_id", values=["centroid_x", "centroid_y"]).sort_index()
            x_values, y_values = pivot["centroid_x"], pivot["centroid_y"]
            frames = pivot.index.to_numpy()
            candidates: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []
            for index in range(min_history, len(frames) - 1):
                current_t, next_t = frames[index], frames[index + 1]
                if next_t != current_t + 1:
                    continue
                previous_t = frames[index - 1]
                active = pivot["centroid_x"].iloc[index].notna() & pivot["centroid_y"].iloc[index].notna()
                active &= pivot["centroid_x"].iloc[index + 1].notna() & pivot["centroid_y"].iloc[index + 1].notna()
                active &= pivot["centroid_x"].iloc[index - 1].notna() & pivot["centroid_y"].iloc[index - 1].notna()
                columns = pivot["centroid_x"].columns[active.to_numpy()]
                if len(columns) == 0:
                    continue
                previous = np.column_stack([x_values.loc[previous_t, columns], y_values.loc[previous_t, columns]])
                current = np.column_stack([x_values.loc[current_t, columns], y_values.loc[current_t, columns]])
                following = np.column_stack([x_values.loc[next_t, columns], y_values.loc[next_t, columns]])
                if not np.isfinite(previous).all() or not np.isfinite(current).all() or not np.isfinite(following).all():
                    continue
                candidates.append((index, previous / diagonal, current / diagonal, (following - current) / diagonal))
            if not candidates:
                continue
            if len(candidates) > max_examples_per_sequence:
                chosen = set(rng.choice(len(candidates), max_examples_per_sequence, replace=False).tolist())
                candidates = [item for i, item in enumerate(candidates) if i in chosen]
            for index, previous, current, target in candidates:
                info = {"dataset": dataset, "sequence": sequence_dir.name, "frame": int(frames[index]), "diagonal": diagonal}
                yield previous, current, target, info


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))
