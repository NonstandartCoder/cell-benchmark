"""One-directional position errors between predicted and reference cells.

The rollout RMSE in this package is computed over matched track IDs, which
preserves identity but silently ignores cells that were never matched. The
metrics here are identity-free: every prediction is scored against its nearest
reference cell (pred -> truth) and every reference cell against its nearest
prediction (truth -> pred). The two directions answer different questions:
pred -> truth penalizes misplaced or spurious predictions, truth -> pred
penalizes missing coverage of the real population, so neither can be traded
against the other by dropping detections.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def _pair_distances(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    source = np.asarray(source, dtype=float)
    target = np.asarray(target, dtype=float)
    if source.size == 0 or target.size == 0:
        return np.empty(0)
    if source.shape[1] != 2 or target.shape[1] != 2:
        raise ValueError("Expected [n,2] point arrays")
    distances, _ = cKDTree(target).query(source, k=1)
    return np.asarray(distances, dtype=float)


def directional_errors(predicted: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    """Identity-free one-way errors in normalized coordinates.

    Returns per-frame means for both directions plus the max over the
    pred -> truth direction (a directed Hausdorff-style diagnostic). Empty
    inputs yield NaN so downstream aggregation can distinguish 'no objects'
    from 'zero error'.
    """
    predicted = np.asarray(predicted, dtype=float)
    truth = np.asarray(truth, dtype=float)
    if predicted.ndim != 2 or truth.ndim != 2:
        raise ValueError("Expected [n,2] point arrays")
    if len(predicted) == 0 or len(truth) == 0:
        return {
            "pred_to_truth_mean": np.nan,
            "truth_to_pred_mean": np.nan,
            "pred_to_truth_max": np.nan,
        }
    pred_to_truth = _pair_distances(predicted, truth)
    truth_to_pred = _pair_distances(truth, predicted)
    return {
        "pred_to_truth_mean": float(pred_to_truth.mean()),
        "truth_to_pred_mean": float(truth_to_pred.mean()),
        "pred_to_truth_max": float(pred_to_truth.max()),
    }


def frame_directional_row(
    prediction: np.ndarray,
    truth: np.ndarray,
    prefix: str = "",
) -> dict[str, float]:
    """Flat dict for one frame, ready to merge into a windows table row."""
    values = directional_errors(prediction, truth)
    return {f"{prefix}{key}": value for key, value in values.items()}
