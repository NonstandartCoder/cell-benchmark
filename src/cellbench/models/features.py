"""Backward-compatible facade over :mod:`cellbench.graphs`.

The graph builders moved to ``cellbench.graphs`` so that conversion, models
and metrics share one adjacency implementation (kNN, radius, or union).
This module keeps the historical import path and extends ``training_example``
with the graph-mode options used by the neural models.
"""
from __future__ import annotations

import numpy as np

from ..metrics.graphs import (
    DEFAULT_NEIGHBORS,
    DEFAULT_RADIUS,
    FEATURE_DIM,
    FEATURE_NAMES,
    GRAPH_MODES,
    GraphFeatures,
    build_graph,
    knn_graph,
    radius_graph,
)

__all__ = [
    "DEFAULT_NEIGHBORS",
    "DEFAULT_RADIUS",
    "FEATURE_DIM",
    "FEATURE_NAMES",
    "GRAPH_MODES",
    "GraphFeatures",
    "build_graph",
    "knn_graph",
    "radius_graph",
    "training_example",
]


def training_example(
    previous: np.ndarray,
    current: np.ndarray,
    target: np.ndarray,
    info: dict,
    neighbors: int = DEFAULT_NEIGHBORS,
    graph_mode: str = "knn",
    graph_radius: float = DEFAULT_RADIUS,
):
    from .base import TrainingExample

    graph = build_graph(current, current - previous, graph_mode, neighbors, graph_radius)
    return TrainingExample(
        dataset=info["dataset"], sequence=info["sequence"], frame=info["frame"],
        features=graph.features, edge_index=graph.edge_index,
        target=np.asarray(target, dtype=np.float32),
    )
