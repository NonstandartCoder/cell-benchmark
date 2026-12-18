"""Graph construction: kNN and radius graphs over normalized cell positions.

Both builders share the same normalized feature layout as models.features so a
model can be configured with either adjacency rule without changing its inputs.
The radius is expressed in units of the frame diagonal, matching the package
coordinate normalization.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

FEATURE_NAMES = (
    "x", "y", "vx", "vy", "speed", "log_degree",
    "mean_relative_x", "mean_relative_y", "mean_neighbor_distance",
    "mean_neighbor_vx", "mean_neighbor_vy", "mean_vx_difference",
    "mean_vy_difference", "local_density", "isolated",
)
FEATURE_DIM = len(FEATURE_NAMES)

GRAPH_MODES = ("knn", "radius", "knn_or_radius")
DEFAULT_RADIUS = 0.05
DEFAULT_NEIGHBORS = 6


@dataclass
class GraphFeatures:
    features: np.ndarray
    edge_index: np.ndarray
    neighbors: np.ndarray
    distances: np.ndarray


def _validate_state(positions: np.ndarray, velocities: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    positions = np.asarray(positions, dtype=np.float64)
    velocities = np.asarray(velocities, dtype=np.float64)
    if positions.ndim != 2 or positions.shape[1] != 2:
        raise ValueError(f"Expected [n,2] positions, got {positions.shape}")
    if velocities.shape != positions.shape:
        raise ValueError("Velocity and position shapes differ")
    if not np.isfinite(positions).all() or not np.isfinite(velocities).all():
        raise ValueError("Non-finite graph state")
    return positions, velocities


def _empty_graph() -> GraphFeatures:
    return GraphFeatures(
        np.empty((0, FEATURE_DIM)), np.empty((2, 0), dtype=np.int64),
        np.empty((0, 0), dtype=int), np.empty((0, 0)),
    )


def _assemble(positions, velocities, neighbor_mask, neighbor_distances):
    """Build features and edge_index from an [n,k] boolean neighbor mask."""
    n, k = neighbor_mask.shape
    safe_indices = np.where(neighbor_mask, np.tile(np.arange(n)[:, None], (1, k)), np.arange(n)[:, None])
    safe_distances = np.where(neighbor_mask, neighbor_distances, 0.0)
    relative = positions[safe_indices] - positions[:, None, :]
    neighbor_velocities = velocities[safe_indices]
    degree = neighbor_mask.sum(axis=1)
    denominator = np.maximum(degree, 1)[:, None]
    mean_relative = (relative * neighbor_mask[..., None]).sum(axis=1) / denominator
    mean_distance = (safe_distances * neighbor_mask).sum(axis=1) / denominator[:, 0]
    mean_neighbor_velocity = (neighbor_velocities * neighbor_mask[..., None]).sum(axis=1) / denominator
    mean_velocity_difference = mean_neighbor_velocity - velocities
    weights = np.exp(-0.5 * (safe_distances / 0.05) ** 2) * neighbor_mask
    density = weights.sum(axis=1) / max(1, k)
    speed = np.linalg.norm(velocities, axis=1)
    log_degree = np.log1p(degree) / np.log1p(max(1, k))
    features = np.column_stack([
        positions,
        velocities,
        speed,
        log_degree,
        mean_relative,
        mean_distance,
        mean_neighbor_velocity,
        mean_velocity_difference,
        density,
        (degree == 0).astype(float),
    ]).astype(np.float32)
    sources = np.repeat(np.arange(n), k)
    targets = safe_indices.reshape(-1)
    keep = neighbor_mask.reshape(-1)
    edge_index = np.stack([sources[keep], targets[keep]]).astype(np.int64)
    return GraphFeatures(features, edge_index, safe_indices, safe_distances)


def knn_graph(positions: np.ndarray, velocities: np.ndarray, neighbors: int = DEFAULT_NEIGHBORS) -> GraphFeatures:
    """Directed k-nearest-neighbour graph (self-loops excluded)."""
    positions, velocities = _validate_state(positions, velocities)
    n = len(positions)
    if n == 0:
        return _empty_graph()
    k = min(max(1, neighbors), max(1, n - 1))
    if n == 1:
        return _assemble(positions, velocities, np.zeros((1, 1), dtype=bool), np.zeros((1, 1)))
    distances, indices = cKDTree(positions).query(positions, k=k + 1)
    distances, indices = distances[:, 1:], indices[:, 1:]
    valid = indices != np.arange(n)[:, None]
    safe_indices = np.where(valid, indices, np.arange(n)[:, None])
    safe_distances = np.where(valid, distances, 0.0)
    return _assemble(positions, velocities, valid, safe_distances)


def _radius_pairs_mask(positions: np.ndarray, radius: float) -> np.ndarray:
    """Boolean [n,n] mask of pairs strictly within radius (diagonal-normalized)."""
    n = len(positions)
    mask = np.zeros((n, n), dtype=bool)
    if n < 2 or radius <= 0:
        return mask
    tree = cKDTree(positions)
    for i, j in tree.query_pairs(radius, output_type="ndarray"):
        mask[i, j] = True
        mask[j, i] = True
    return mask


def radius_graph(
    positions: np.ndarray,
    velocities: np.ndarray,
    radius: float = DEFAULT_RADIUS,
) -> GraphFeatures:
    """Undirected graph over all pairs closer than radius (frame-diagonal units).

    Unlike kNN the degree is data-driven: isolated cells have zero neighbours,
    dense clusters are not truncated, which keeps neighbour counts honest when
    the biology implies a physical interaction range.
    """
    positions, velocities = _validate_state(positions, velocities)
    n = len(positions)
    if n == 0:
        return _empty_graph()
    if radius <= 0:
        raise ValueError("Radius must be positive")
    mask = _radius_pairs_mask(positions, radius)
    full_distances = np.linalg.norm(positions[:, None, :] - positions[None, :, :], axis=2)
    distances = np.where(mask, full_distances, 0.0)
    if mask.any():
        width = int(mask.sum(axis=1).max())
        padded_mask = np.zeros((n, width), dtype=bool)
        padded_distances = np.zeros((n, width))
        for row in range(n):
            columns = np.flatnonzero(mask[row])
            padded_mask[row, :len(columns)] = True
            padded_distances[row, :len(columns)] = distances[row, columns]
    else:
        padded_mask = np.zeros((n, 1), dtype=bool)
        padded_distances = np.zeros((n, 1))
    return _assemble(positions, velocities, padded_mask, padded_distances)


def build_graph(
    positions: np.ndarray,
    velocities: np.ndarray,
    mode: str = "knn",
    neighbors: int = DEFAULT_NEIGHBORS,
    radius: float = DEFAULT_RADIUS,
) -> GraphFeatures:
    """Dispatch on graph mode: 'knn', 'radius' or 'knn_or_radius' (union)."""
    if mode not in GRAPH_MODES:
        raise ValueError(f"Unknown graph mode '{mode}'. Available: {', '.join(GRAPH_MODES)}")
    positions, velocities = _validate_state(positions, velocities)
    if len(positions) == 0:
        return _empty_graph()
    if mode == "knn":
        return knn_graph(positions, velocities, neighbors)
    if mode == "radius":
        return radius_graph(positions, velocities, radius)
    # Union adjacency: every kNN edge plus every pair within radius. The padded
    # neighbour width is per-cell, so assemble directly from a boolean matrix.
    n = len(positions)
    full_distances = np.linalg.norm(positions[:, None, :] - positions[None, :, :], axis=2)
    tree = cKDTree(positions)
    mask = np.zeros((n, n), dtype=bool)
    for i, j in tree.query_pairs(radius, output_type="ndarray"):
        mask[i, j] = True
        mask[j, i] = True
    k = min(max(1, neighbors), max(1, n - 1))
    if n > 1:
        _, indices = cKDTree(positions).query(positions, k=k + 1)
        for source in range(n):
            for target in indices[source, 1:]:
                mask[source, int(target)] = True
    np.fill_diagonal(mask, False)
    if mask.any():
        width = int(mask.sum(axis=1).max())
        padded_mask = np.zeros((n, width), dtype=bool)
        padded_distances = np.zeros((n, width))
        for row in range(n):
            columns = np.flatnonzero(mask[row])
            padded_mask[row, :len(columns)] = True
            padded_distances[row, :len(columns)] = full_distances[row, columns]
    else:
        padded_mask = np.zeros((n, 1), dtype=bool)
        padded_distances = np.zeros((n, 1))
    return _assemble(positions, velocities, padded_mask, padded_distances)
