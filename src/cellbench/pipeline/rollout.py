"""Shared-window autoregressive rollout evaluation for every model type.

The v0.2 result schema and corruption semantics are preserved; model objects
extend the original persistence/constant-velocity evaluator. v0.4 adds the
identity-free directional errors, per-horizon topology consistency and
per-window distributional metrics (MSD, VACF, neighbour exchange, speed) to
every windows row, plus an ensemble-based calibration evaluator for
stochastic models. The legacy RMSE-on-matched-IDs column is untouched so
older CSVs remain directly comparable.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.integrate import trapezoid

from .calibration import calibration_summary
from ..metrics.distributions import topology_consistency, trajectory_from_positions, window_distributional_metrics
from ..metrics.matching import directional_errors

DEFAULT_GRAPH_RADIUS = 0.05


def _positions(instances: pd.DataFrame) -> dict[int, pd.DataFrame]:
    return {
        int(t): frame.set_index("track_id")[["centroid_y", "centroid_x"]].astype(float)
        for t, frame in instances.groupby("t")
    }


def _select_windows(available: list[int], max_horizon: int, stride: int, limit: int) -> list[int]:
    candidates = [t for t in available if t - 1 in available and t + max_horizon in available]
    if not candidates or limit <= 0:
        return []
    strided = candidates[::max(1, stride)]
    pool = strided if len(strided) >= limit else candidates
    indices = np.linspace(0, len(pool) - 1, min(limit, len(pool)))
    return sorted({pool[int(round(index))] for index in indices})


def autoregressive_rollout(model, initial_positions, max_horizon, rng):
    """Return [h+1,n,2] normalized positions without future teacher forcing.

    Only the initial observed pair supplies position and velocity. Every later
    step consumes the model's own prediction. Track order and population size
    remain fixed for all current methods.
    """
    initial_positions = np.asarray(initial_positions, dtype=float)
    if initial_positions.shape[0] < 2:
        raise ValueError("At least two initial positions are required")
    if not np.isfinite(initial_positions).all():
        raise ValueError("Initial positions must be finite")
    current = initial_positions[-1].copy()
    velocity = initial_positions[-1] - initial_positions[-2]
    result = [current.copy()]
    for _ in range(max_horizon):
        displacement = np.asarray(model.predict_next(current, velocity, rng), dtype=float)
        if displacement.shape != current.shape:
            raise ValueError(f"{model.name} returned {displacement.shape}, expected {current.shape}")
        if not np.isfinite(displacement).all():
            raise FloatingPointError(f"{model.name} returned non-finite displacement")
        current = current + displacement
        velocity = displacement
        result.append(current.copy())
    return np.stack(result)


def _model_rng(seed, dataset, sequence, start, model, member=0):
    key = f"{seed}|{dataset}|{sequence}|{start}|{model}|{member}".encode("utf-8")
    return np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8], "little"))


def _window_truth_trajectory(positions: dict[int, pd.DataFrame], window_ids, start: int, max_horizon: int, diagonal: float) -> np.ndarray:
    """Ground-truth trajectory over one window, NaN-filled, normalized."""
    window_times = [start + step for step in range(max_horizon + 1)]
    frames = {
        time: positions[time].reindex(window_ids).to_numpy() / diagonal if time in positions else None
        for time in window_times
    }
    return trajectory_from_positions(frames, window_ids, window_times)


def evaluate_sequence(
    dataset: str,
    sequence_dir: Path,
    horizons: list[int],
    models: list[str],
    max_windows: int,
    stride: int,
    seed: int = 42,
    corruption: dict | None = None,
    model_objects=None,
    graph_radius: float = DEFAULT_GRAPH_RADIUS,
    topology_match_distance: float = 0.05,
) -> list[dict]:
    instances = pd.read_csv(sequence_dir / "instances.csv.gz")
    metadata = json.loads((sequence_dir / "metadata.json").read_text(encoding="utf-8"))
    height, width = metadata["image_shape"]
    diagonal = float(np.hypot(height, width))
    positions = _positions(instances)
    available = sorted(positions)
    max_horizon = max(horizons)
    windows = _select_windows(available, max_horizon, stride, max_windows)
    corruption = corruption or {"jitter_px": 0, "drop_fraction": 0, "label": "clean"}
    label = corruption.get("label", "clean")
    rows = []
    model_objects = model_objects or {}

    for start in windows:
        original = positions[start].copy()
        previous = positions[start - 1]
        corruption_rng = np.random.default_rng(seed + start)
        current = original.copy()
        if corruption.get("drop_fraction", 0) > 0 and len(current):
            keep = corruption_rng.random(len(current)) >= corruption["drop_fraction"]
            current = current.loc[keep]
        sigma = corruption.get("jitter_px", 0)
        if sigma:
            current = current + corruption_rng.normal(0, sigma, current.shape)
        previous_used = previous.loc[previous.index.intersection(current.index)].copy()
        if sigma and len(previous_used):
            previous_used = previous_used + corruption_rng.normal(0, sigma, previous_used.shape)
        # Cells without a previous marker start with zero velocity, as in v0.2.
        previous_aligned = previous_used.reindex(current.index).fillna(current)
        initial = np.stack([previous_aligned.to_numpy(), current.to_numpy()]) / diagonal
        if len(current) == 0:
            continue
        window_ids = list(current.index)
        truth_trajectory = _window_truth_trajectory(positions, window_ids, start, max_horizon, diagonal)

        for model in models:
            if model in model_objects:
                predictor = model_objects[model]
            else:
                from ..models import create_model
                if model not in {"persistence", "constant_velocity"}:
                    raise ValueError(f"Model '{model}' requires a fitted artifact in model_objects")
                predictor = create_model(model)
            started = time.perf_counter()
            trajectory = autoregressive_rollout(
                predictor, initial, max_horizon,
                _model_rng(seed, dataset, sequence_dir.name, start, model),
            )
            rollout_runtime = time.perf_counter() - started
            distributional = window_distributional_metrics(trajectory, truth_trajectory, graph_radius)
            for horizon in horizons:
                target_t = start + horizon
                if target_t not in positions:
                    continue
                truth = positions[target_t]
                prediction = pd.DataFrame(trajectory[horizon], index=current.index, columns=current.columns)
                matched_ids = prediction.index.intersection(truth.index)
                if len(matched_ids):
                    delta = prediction.loc[matched_ids].to_numpy() - truth.loc[matched_ids].to_numpy() / diagonal
                    squared = float(np.sum(delta ** 2))
                    rmse = float(np.sqrt(np.mean(np.sum(delta ** 2, axis=1))))
                else:
                    squared, rmse = 0.0, np.nan
                if len(truth):
                    truth_normalized = truth.to_numpy() / diagonal
                    directional = directional_errors(prediction.to_numpy(), truth_normalized)
                    topology = topology_consistency(
                        prediction.to_numpy(), truth_normalized,
                        radius=graph_radius, match_distance=topology_match_distance,
                    )
                else:
                    directional = {
                        "pred_to_truth_mean": np.nan, "truth_to_pred_mean": np.nan,
                        "pred_to_truth_max": np.nan,
                    }
                    topology = {
                        "topology_matched_nodes": 0.0, "topology_edge_precision": np.nan,
                        "topology_edge_recall": np.nan, "topology_edge_f1": np.nan,
                        "topology_edge_jaccard": np.nan,
                    }
                rows.append({
                    "dataset": dataset,
                    "sequence_id": sequence_dir.name,
                    "start_t": int(start),
                    "model": model,
                    "corruption": label,
                    "jitter_px": float(sigma),
                    "drop_fraction": float(corruption.get("drop_fraction", 0)),
                    "horizon": int(horizon),
                    "rmse_normalized": rmse,
                    "squared_error_sum": squared,
                    "matched_tracks": int(len(matched_ids)),
                    "start_tracks": int(len(original)),
                    "predicted_tracks": int(len(prediction)),
                    "truth_tracks": int(len(truth)),
                    "coverage": float(len(matched_ids) / len(original)) if len(original) else np.nan,
                    "count_abs_error": int(abs(len(prediction) - len(truth))),
                    "runtime_seconds": rollout_runtime / len(horizons),
                    "teacher_forcing": False,
                    "pred_to_truth_mean": directional["pred_to_truth_mean"],
                    "truth_to_pred_mean": directional["truth_to_pred_mean"],
                    "pred_to_truth_max": directional["pred_to_truth_max"],
                    "topology_matched_nodes": topology["topology_matched_nodes"],
                    "topology_edge_precision": topology["topology_edge_precision"],
                    "topology_edge_recall": topology["topology_edge_recall"],
                    "topology_edge_f1": topology["topology_edge_f1"],
                    "topology_edge_jaccard": topology["topology_edge_jaccard"],
                    "msd_rel_error": distributional["msd_rel_error"],
                    "msd_curve_rmse": distributional["msd_curve_rmse"],
                    "vacf_curve_rmse": distributional["vacf_curve_rmse"],
                    "neighbor_exchange_w1": distributional["neighbor_exchange_w1"],
                    "speed_w1": distributional["speed_w1"],
                })
    return rows


def aggregate_rollouts(windows: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    group_columns = ["dataset", "model", "corruption", "jitter_px", "drop_fraction", "horizon"]
    by_horizon = windows.groupby(group_columns, dropna=False).agg(
        squared_error_sum=("squared_error_sum", "sum"),
        matched_tracks=("matched_tracks", "sum"),
        coverage=("coverage", "mean"),
        count_mae=("count_abs_error", "mean"),
        windows=("start_t", "nunique"),
        runtime_seconds=("runtime_seconds", "sum"),
        pred_to_truth_mean=("pred_to_truth_mean", "mean"),
        truth_to_pred_mean=("truth_to_pred_mean", "mean"),
        pred_to_truth_max=("pred_to_truth_max", "mean"),
        topology_edge_f1=("topology_edge_f1", "mean"),
        topology_edge_jaccard=("topology_edge_jaccard", "mean"),
        msd_rel_error=("msd_rel_error", "mean"),
        msd_curve_rmse=("msd_curve_rmse", "mean"),
        vacf_curve_rmse=("vacf_curve_rmse", "mean"),
        neighbor_exchange_w1=("neighbor_exchange_w1", "mean"),
        speed_w1=("speed_w1", "mean"),
    ).reset_index()
    by_horizon["rmse_normalized"] = np.sqrt(
        by_horizon["squared_error_sum"] / by_horizon["matched_tracks"].replace(0, np.nan)
    )

    summaries = []
    summary_groups = ["dataset", "model", "corruption", "jitter_px", "drop_fraction"]
    for keys, group in by_horizon.groupby(summary_groups, dropna=False):
        group = group.sort_values("horizon")
        x = group["horizon"].to_numpy(dtype=float)
        y = group["rmse_normalized"].to_numpy(dtype=float)
        short = y[group["horizon"].to_numpy() <= 5]
        long = y[group["horizon"].to_numpy() >= 20]
        summaries.append(dict(zip(summary_groups, keys)) | {
            "auc_error": float(trapezoid(y, x) / (x[-1] - x[0])) if len(x) > 1 else float(y[0]),
            "long_short_growth": float(np.mean(long) / np.mean(short)) if len(long) and len(short) and np.mean(short) > 0 else np.nan,
            "mean_coverage": float(group["coverage"].mean()),
            "mean_count_mae": float(group["count_mae"].mean()),
            "runtime_seconds": float(group["runtime_seconds"].sum()),
            "mean_pred_to_truth": float(group["pred_to_truth_mean"].mean()),
            "mean_truth_to_pred": float(group["truth_to_pred_mean"].mean()),
            "mean_topology_edge_f1": float(group["topology_edge_f1"].mean()),
            "mean_msd_rel_error": float(group["msd_rel_error"].mean()),
            "mean_vacf_curve_rmse": float(group["vacf_curve_rmse"].mean()),
            "mean_neighbor_exchange_w1": float(group["neighbor_exchange_w1"].mean()),
            "mean_speed_w1": float(group["speed_w1"].mean()),
        })
    return by_horizon, pd.DataFrame(summaries)


def evaluate_datasets(
    processed_root: Path,
    datasets: list[str],
    horizons: list[int],
    models: list[str],
    max_windows: int,
    stride: int,
    seed: int,
    corruption: dict | None = None,
    model_dirs=None,
    sequence_selector=None,
    graph_radius: float = DEFAULT_GRAPH_RADIUS,
    topology_match_distance: float = 0.05,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    model_objects = {}
    model_dirs = model_dirs or {}
    from ..models import load_model
    for model in models:
        if model in model_dirs:
            model_objects[model] = load_model(model_dirs[model])
    rows = []
    for dataset in datasets:
        for metadata_path in sorted((Path(processed_root) / dataset).glob("*/metadata.json")):
            if sequence_selector is not None and metadata_path.parent.name not in sequence_selector:
                continue
            rows.extend(evaluate_sequence(
                dataset, metadata_path.parent, horizons, models, max_windows, stride, seed,
                corruption, model_objects, graph_radius, topology_match_distance,
            ))
    if not rows:
        raise ValueError("No eligible rollout windows; convert data and check horizon lengths")
    windows = pd.DataFrame(rows)
    by_horizon, summary = aggregate_rollouts(windows)
    return windows, by_horizon, summary


def evaluate_calibration_sequence(
    dataset: str,
    sequence_dir: Path,
    horizons: list[int],
    models: list[str],
    max_windows: int,
    stride: int,
    seed: int = 42,
    members: int = 8,
    model_objects=None,
    levels=(0.5, 0.8, 0.9, 0.95),
) -> list[dict]:
    """Ensemble calibration rows for stochastic models.

    Each window runs ``members`` independent rollouts (fresh randomness per
    member, identical initial state); the ensemble is scored against the
    reference at every horizon by central-interval coverage and empirical
    CRPS. Deterministic models are skipped explicitly rather than producing
    degenerate 0/1 coverage rows.
    """
    instances = pd.read_csv(sequence_dir / "instances.csv.gz")
    metadata = json.loads((sequence_dir / "metadata.json").read_text(encoding="utf-8"))
    height, width = metadata["image_shape"]
    diagonal = float(np.hypot(height, width))
    positions = _positions(instances)
    available = sorted(positions)
    max_horizon = max(horizons)
    windows = _select_windows(available, max_horizon, stride, max_windows)
    rows = []
    model_objects = model_objects or {}
    if members < 2:
        raise ValueError("Calibration requires at least two ensemble members")

    for start in windows:
        current = positions[start]
        previous = positions[start - 1]
        previous_aligned = previous.reindex(current.index).fillna(current)
        initial = np.stack([previous_aligned.to_numpy(), current.to_numpy()]) / diagonal
        if len(current) < 1:
            continue

        for model in models:
            if model in model_objects:
                predictor = model_objects[model]
            else:
                from ..models import create_model
                if model not in {"persistence", "constant_velocity"}:
                    raise ValueError(f"Model '{model}' requires a fitted artifact in model_objects")
                predictor = create_model(model)
            if not getattr(predictor, "stochastic", False):
                continue
            trajectories = []
            for member in range(members):
                trajectories.append(autoregressive_rollout(
                    predictor, initial, max_horizon,
                    _model_rng(seed, dataset, sequence_dir.name, start, model, member),
                ))
            ensemble = np.stack(trajectories)  # [members, T+1, n, 2]
            for horizon in horizons:
                target_t = start + horizon
                if target_t not in positions:
                    continue
                truth = positions[target_t].reindex(current.index)
                summary = calibration_summary(
                    ensemble[:, horizon, :, :], truth.to_numpy() / diagonal, levels,
                )
                rows.append({
                    "dataset": dataset,
                    "sequence_id": sequence_dir.name,
                    "start_t": int(start),
                    "model": model,
                    "horizon": int(horizon),
                    "members": int(members),
                    **summary,
                })
    return rows


def aggregate_calibration(windows: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-horizon and per-model calibration aggregation."""
    metric_columns = [column for column in windows.columns if column.startswith("coverage_")] + ["crps", "ensemble_mean_spread"]
    by_horizon = windows.groupby(["dataset", "model", "horizon"], dropna=False).agg(
        **{column: (column, "mean") for column in metric_columns},
        n_cells=("n_cells", "mean"),
        windows=("start_t", "nunique"),
    ).reset_index()
    summaries = []
    for keys, group in by_horizon.groupby(["dataset", "model"], dropna=False):
        row = dict(zip(["dataset", "model"], keys))
        for column in metric_columns:
            row[f"mean_{column}"] = float(group[column].mean())
        row["windows"] = int(group["windows"].sum())
        summaries.append(row)
    return by_horizon, pd.DataFrame(summaries)


def evaluate_calibration_datasets(
    processed_root: Path,
    datasets: list[str],
    horizons: list[int],
    models: list[str],
    max_windows: int,
    stride: int,
    seed: int,
    members: int = 8,
    model_dirs=None,
    sequence_selector=None,
    levels=(0.5, 0.8, 0.9, 0.95),
    model_objects=None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    model_objects = dict(model_objects or {})
    model_dirs = model_dirs or {}
    from ..models import load_model
    for model in models:
        if model in model_dirs and model not in model_objects:
            model_objects[model] = load_model(model_dirs[model])
    rows = []
    for dataset in datasets:
        for metadata_path in sorted((Path(processed_root) / dataset).glob("*/metadata.json")):
            if sequence_selector is not None and metadata_path.parent.name not in sequence_selector:
                continue
            rows.extend(evaluate_calibration_sequence(
                dataset, metadata_path.parent, horizons, models,
                max_windows, stride, seed, members, model_objects, levels,
            ))
    if not rows:
        raise ValueError("No eligible calibration windows or stochastic models; convert data first")
    windows = pd.DataFrame(rows)
    by_horizon, summary = aggregate_calibration(windows)
    return windows, by_horizon, summary
