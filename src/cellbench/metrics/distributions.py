"""Distributional dynamics metrics: MSD, VACF, neighbour exchange, topology.

Point-wise RMSE asks where each tracked cell is. The metrics in this module
instead ask whether the *population* behaves like the reference: does it
diffuse at the same rate (MSD), keep momentum the same way (velocity
autocorrelation), rearrange its neighbourhood at the same pace (neighbour
exchange) and preserve the scene's adjacency structure (topology consistency).
A model can match every matched-track position poorly yet reproduce the
distributions, or the opposite; the benchmark reports both, never one hidden
inside the other.

Conventions: trajectories are ``[T, n, 2]`` arrays in normalized coordinates
(frame diagonal = 1). Missing observations are NaN; every metric skips NaN
pairs instead of imputing them. Curves are lag-indexed starting at lag 0.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import ks_2samp, wasserstein_distance

from .graphs import _radius_pairs_mask

EPS = 1e-12
DEFAULT_RADIUS = 0.05
DEFAULT_MATCH_DISTANCE = 0.05


def trajectory_from_positions(
    positions: dict[int, "np.ndarray | None"],
    track_ids,
    times: list[int],
) -> np.ndarray:
    """Stack per-frame positions into a NaN-filled ``[T, n, 2]`` trajectory.

    ``positions`` maps frame time to an ``[n, 2]`` array (or None) already
    aligned to ``track_ids``; missing cells become NaN rows.
    """
    trajectory = np.full((len(times), len(track_ids), 2), np.nan)
    for index, time in enumerate(times):
        frame = positions.get(time)
        if frame is None:
            continue
        trajectory[index] = np.asarray(frame, dtype=float)
    return trajectory


def aligned_pair(positions: dict, track_ids: list, start: int, horizon: int) -> tuple[np.ndarray, list[int]]:
    """Truth trajectory over one window for tracks alive at window start."""
    times = [start + step for step in range(horizon + 1)]
    columns = {
        time: positions[time].reindex(track_ids).to_numpy() if time in positions else None
        for time in times
    }
    return trajectory_from_positions(columns, track_ids, times), times


def msd_curve(trajectory: np.ndarray, max_lag: int | None = None) -> np.ndarray:
    """Mean squared displacement per lag, averaged over cells and starts."""
    trajectory = np.asarray(trajectory, dtype=float)
    if trajectory.ndim != 3 or trajectory.shape[2] != 2:
        raise ValueError("Expected [T,n,2] trajectory")
    frames = len(trajectory)
    max_lag = min(max_lag if max_lag is not None else frames - 1, frames - 1)
    curve = np.zeros(max_lag + 1)
    for lag in range(1, max_lag + 1):
        delta = trajectory[lag:] - trajectory[:-lag]
        squared = np.sum(delta ** 2, axis=2)
        finite = np.isfinite(squared)
        curve[lag] = float(squared[finite].mean()) if finite.any() else np.nan
    return curve


def velocity_series(trajectory: np.ndarray) -> np.ndarray:
    """Per-step velocities ``[T-1, n, 2]``; NaN where either endpoint is NaN."""
    trajectory = np.asarray(trajectory, dtype=float)
    if len(trajectory) < 2:
        return np.empty((0, *trajectory.shape[1:]))
    velocity = trajectory[1:] - trajectory[:-1]
    broken = ~np.isfinite(trajectory[1:]) | ~np.isfinite(trajectory[:-1])
    velocity[broken] = np.nan
    return velocity


def vacf_curve(trajectory: np.ndarray, max_lag: int | None = None) -> np.ndarray:
    """Normalized velocity autocorrelation; VACF(0) = 1.

    VACF(k) is the mean dot product v(t)·v(t+k) over cells and time,
    normalized by the mean squared speed, so a constant-velocity trajectory
    stays at 1 and uncorrelated increments drop toward 0.
    """
    trajectory = np.asarray(trajectory, dtype=float)
    if trajectory.ndim != 3:
        raise ValueError("Expected [T,n,2] trajectory")
    velocity = velocity_series(trajectory)
    steps = len(velocity)
    if steps == 0:
        return np.array([np.nan])
    max_lag = min(max_lag if max_lag is not None else steps - 1, steps - 1)
    finite = np.isfinite(velocity).all(axis=2)
    speed_squared = np.sum(velocity * velocity, axis=2)
    denominator = float(speed_squared[finite].mean()) if finite.any() else np.nan
    if not np.isfinite(denominator) or denominator <= EPS:
        # No motion at all: autocorrelation is undefined for every lag.
        return np.full(max_lag + 1, np.nan)
    curve = np.ones(max_lag + 1)
    for lag in range(1, max_lag + 1):
        dots = np.sum(velocity[:-lag] * velocity[lag:], axis=2)
        both = finite[:-lag] & finite[lag:]
        curve[lag] = float(dots[both].mean() / denominator) if both.any() else np.nan
    return curve


def neighbor_sets(points: np.ndarray, radius: float) -> list[set[int]]:
    """Radius-based neighbour index sets for one frame."""
    points = np.asarray(points, dtype=float)
    n = len(points)
    mask = _radius_pairs_mask(points, radius)
    return [{int(j) for j in np.flatnonzero(mask[i])} for i in range(n)]


def neighbor_exchange_samples(
    trajectory: np.ndarray,
    radius: float = DEFAULT_RADIUS,
    dt: int = 1,
) -> np.ndarray:
    """Per-cell Jaccard retention of radius-neighbour sets across ``dt``.

    A retention of 1 means the neighbourhood is unchanged, 0 means it was
    fully replaced. The distribution over cells and times is the quantity of
    interest; its Wasserstein distance between prediction and reference is
    reported as one number elsewhere.
    """
    trajectory = np.asarray(trajectory, dtype=float)
    frames = len(trajectory)
    if frames <= dt:
        return np.empty(0)
    values = []
    for index in range(frames - dt):
        current, later = trajectory[index], trajectory[index + dt]
        present = np.isfinite(current).all(axis=1) & np.isfinite(later).all(axis=1)
        if present.sum() < 1:
            continue
        current_sets = neighbor_sets(current[present], radius)
        later_sets = neighbor_sets(later[present], radius)
        for first, second in zip(current_sets, later_sets):
            union = first | second
            if not union:
                continue
            values.append(len(first & second) / len(union))
    return np.asarray(values, dtype=float)


def speed_samples(trajectory: np.ndarray) -> np.ndarray:
    """Flattened per-step speeds ``[T-1, n]``."""
    velocity = velocity_series(trajectory)
    if len(velocity) == 0:
        return np.empty(0)
    speeds = np.linalg.norm(velocity, axis=2)
    return speeds[np.isfinite(speeds)]


def match_nodes(predicted: np.ndarray, truth: np.ndarray, match_distance: float) -> np.ndarray:
    """One-to-one Hungarian matching; returns ``[k, 2]`` index pairs."""
    predicted = np.asarray(predicted, dtype=float)
    truth = np.asarray(truth, dtype=float)
    if len(predicted) == 0 or len(truth) == 0:
        return np.empty((0, 2), dtype=int)
    distances = np.linalg.norm(predicted[:, None, :] - truth[None, :, :], axis=2)
    rows, columns = linear_sum_assignment(distances)
    pairs = [
        (int(row), int(column))
        for row, column in zip(rows, columns)
        if distances[row, column] <= match_distance
    ]
    return np.asarray(pairs, dtype=int).reshape(-1, 2)


def topology_consistency(
    predicted: np.ndarray,
    truth: np.ndarray,
    radius: float = DEFAULT_RADIUS,
    match_distance: float = DEFAULT_MATCH_DISTANCE,
) -> dict[str, float]:
    """Adjacency agreement between predicted and reference scene graphs.

    Nodes are matched one-to-one by position (Hungarian, distance-capped).
    Over matched nodes the radius adjacency edge sets are compared as a
    binary classification: edge precision, recall, F1 and Jaccard. Edges that
    touch an unmatched reference node count as false negatives and edges of
    an unmatched predicted node as false positives, so a model that loses or
    invents cells is penalized instead of silently evaluated on a subset. A
    model that moves every cell slightly can keep topology perfect while a
    model with modest point error but wrong neighbour structure scores low.
    """
    predicted = np.asarray(predicted, dtype=float)
    truth = np.asarray(truth, dtype=float)
    empty = {
        "topology_matched_nodes": 0.0,
        "topology_edge_precision": np.nan,
        "topology_edge_recall": np.nan,
        "topology_edge_f1": np.nan,
        "topology_edge_jaccard": np.nan,
    }
    if len(predicted) < 2 or len(truth) < 2:
        return empty
    pairs = match_nodes(predicted, truth, match_distance)
    if len(pairs) < 2:
        return {**empty, "topology_matched_nodes": float(len(pairs))}
    pred_index = {int(truth_index): int(pred_index) for pred_index, truth_index in pairs}
    pred_mask = _radius_pairs_mask(predicted, radius)
    truth_mask = _radius_pairs_mask(truth, radius)
    true_positive = false_positive = false_negative = 0
    n_truth, n_pred = len(truth), len(predicted)
    matched_truth = set(pred_index)
    matched_pred = set(pred_index.values())
    for left in range(n_truth):
        for right in range(left + 1, n_truth):
            truth_edge = bool(truth_mask[left, right])
            if not truth_edge:
                continue
            if left not in matched_truth or right not in matched_truth:
                false_negative += 1  # reference edge with a lost/unmatched cell
                continue
            left_pred, right_pred = pred_index[left], pred_index[right]
            if pred_mask[left_pred, right_pred]:
                true_positive += 1
            else:
                false_negative += 1
    for left in range(n_pred):
        for right in range(left + 1, n_pred):
            if not pred_mask[left, right]:
                continue
            if left not in matched_pred or right not in matched_pred:
                false_positive += 1  # predicted edge anchored on an unmatched cell
    denominator = true_positive + false_positive + false_negative
    if denominator == 0:
        precision = recall = f1 = jaccard = np.nan
    else:
        precision = true_positive / (true_positive + false_positive) if (true_positive + false_positive) else 0.0
        recall = true_positive / (true_positive + false_negative) if (true_positive + false_negative) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        jaccard = true_positive / denominator
    return {
        "topology_matched_nodes": float(len(pairs)),
        "topology_edge_precision": float(precision) if precision == precision else np.nan,
        "topology_edge_recall": float(recall) if recall == recall else np.nan,
        "topology_edge_f1": float(f1) if f1 == f1 else np.nan,
        "topology_edge_jaccard": float(jaccard) if jaccard == jaccard else np.nan,
    }


def curve_relative_error(predicted: np.ndarray, truth: np.ndarray) -> float:
    """Mean relative absolute difference between two lag curves."""
    predicted = np.asarray(predicted, dtype=float)
    truth = np.asarray(truth, dtype=float)
    if predicted.shape != truth.shape:
        raise ValueError(f"Curve shapes differ: {predicted.shape} vs {truth.shape}")
    if len(truth) <= 1:
        return np.nan
    both = np.isfinite(predicted) & np.isfinite(truth)
    if not both.any():
        return np.nan
    relative = np.abs(predicted[both] - truth[both]) / np.maximum(np.abs(truth[both]), EPS)
    return float(relative.mean())


def curve_rmse(predicted: np.ndarray, truth: np.ndarray) -> float:
    """RMSE between two lag curves."""
    predicted = np.asarray(predicted, dtype=float)
    truth = np.asarray(truth, dtype=float)
    if predicted.shape != truth.shape:
        raise ValueError(f"Curve shapes differ: {predicted.shape} vs {truth.shape}")
    if len(truth) <= 1:
        return np.nan
    both = np.isfinite(predicted) & np.isfinite(truth)
    if not both.any():
        return np.nan
    return float(np.sqrt(np.mean((predicted[both] - truth[both]) ** 2)))


def compare_distributions(predicted: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    """Wasserstein-1 (mean over axes) and KS statistic between samples.

    Accepts 1-D or 2-D sample arrays; 2-D samples are compared per axis and
    averaged so the result stays a single interpretable number per metric.
    """
    predicted = np.asarray(predicted, dtype=float)
    truth = np.asarray(truth, dtype=float)
    if predicted.ndim > 2 or truth.ndim > 2:
        raise ValueError("Expected 1-D or 2-D sample arrays")
    predicted = predicted.reshape(-1, 1) if predicted.ndim == 1 else predicted
    truth = truth.reshape(-1, 1) if truth.ndim == 1 else truth
    predicted = predicted[np.isfinite(predicted).all(axis=1)]
    truth = truth[np.isfinite(truth).all(axis=1)]
    if len(predicted) == 0 or len(truth) == 0:
        return {"wasserstein_1": np.nan, "ks_statistic": np.nan}
    width = min(predicted.shape[1], truth.shape[1])
    w1_values, ks_values = [], []
    for axis in range(width):
        w1_values.append(wasserstein_distance(predicted[:, axis], truth[:, axis]))
        ks_values.append(ks_2samp(predicted[:, axis], truth[:, axis]).statistic)
    return {
        "wasserstein_1": float(np.mean(w1_values)),
        "ks_statistic": float(np.mean(ks_values)),
    }


def window_distributional_metrics(
    predicted_trajectory: np.ndarray,
    truth_trajectory: np.ndarray,
    radius: float = DEFAULT_RADIUS,
) -> dict[str, float]:
    """One window's distributional comparison between prediction and truth.

    Both trajectories span the same window in normalized coordinates. MSD and
    VACF are compared as lag curves, neighbour exchange and speed as sample
    distributions via Wasserstein-1.
    """
    predicted_trajectory = np.asarray(predicted_trajectory, dtype=float)
    truth_trajectory = np.asarray(truth_trajectory, dtype=float)
    result: dict[str, float] = {
        "msd_rel_error": np.nan,
        "msd_curve_rmse": np.nan,
        "vacf_curve_rmse": np.nan,
        "neighbor_exchange_w1": np.nan,
        "speed_w1": np.nan,
    }
    if predicted_trajectory.ndim != 3 or truth_trajectory.ndim != 3:
        return result
    if len(predicted_trajectory) != len(truth_trajectory) or len(predicted_trajectory) < 3:
        return result
    max_lag = len(predicted_trajectory) - 1
    pred_msd = msd_curve(predicted_trajectory, max_lag)
    truth_msd = msd_curve(truth_trajectory, max_lag)
    result["msd_rel_error"] = curve_relative_error(pred_msd[1:], truth_msd[1:])
    result["msd_curve_rmse"] = curve_rmse(pred_msd[1:], truth_msd[1:])
    pred_vacf = vacf_curve(predicted_trajectory, max_lag - 1)
    truth_vacf = vacf_curve(truth_trajectory, max_lag - 1)
    result["vacf_curve_rmse"] = curve_rmse(pred_vacf[1:], truth_vacf[1:]) if len(pred_vacf) > 2 else np.nan
    pred_exchange = neighbor_exchange_samples(predicted_trajectory, radius, dt=1)
    truth_exchange = neighbor_exchange_samples(truth_trajectory, radius, dt=1)
    if len(pred_exchange) and len(truth_exchange):
        result["neighbor_exchange_w1"] = compare_distributions(pred_exchange, truth_exchange)["wasserstein_1"]
    pred_speeds, truth_speeds = speed_samples(predicted_trajectory), speed_samples(truth_trajectory)
    if len(pred_speeds) and len(truth_speeds):
        result["speed_w1"] = compare_distributions(pred_speeds, truth_speeds)["wasserstein_1"]
    return result
