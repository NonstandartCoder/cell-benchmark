"""Uncertainty calibration for stochastic rollout models.

A stochastic model that predicts point trajectories wastes its main promise:
quantifying where the population *could* go. The protocol here runs an
ensemble of independent rollouts per window (fresh randomness per member,
fixed window), then asks whether the reference actually falls inside the
predicted spread. Calibration is reported as empirical marginal coverage of
central prediction intervals at nominal levels (per axis, averaged), plus an
empirical CRPS that penalizes both bias and over/under-dispersion.

A deterministic model (or a single-member ensemble) can only attain 0 or 1
coverage, which is itself diagnostic.
"""
from __future__ import annotations

import numpy as np

DEFAULT_LEVELS = (0.5, 0.8, 0.9, 0.95)


def _central_interval(samples: np.ndarray, level: float) -> tuple[np.ndarray, np.ndarray]:
    """Per-axis central interval bounds for ``[members, n, 2]`` samples."""
    lower = np.quantile(samples, (1 - level) / 2, axis=0)
    upper = np.quantile(samples, 1 - (1 - level) / 2, axis=0)
    return lower, upper


def coverage_at_levels(
    ensemble: np.ndarray,
    truth: np.ndarray,
    levels=DEFAULT_LEVELS,
) -> dict[str, float]:
    """Empirical marginal central-interval coverage per nominal level.

    ``ensemble`` is ``[members, n, 2]``, ``truth`` is ``[n, 2]``. Coverage is
    computed per axis and averaged, so a perfectly calibrated ensemble
    attains the nominal level (requiring both axes jointly would scale the
    nominal value by the axis correlation and make levels unreadable). NaN
    truth cells are skipped.
    """
    ensemble = np.asarray(ensemble, dtype=float)
    truth = np.asarray(truth, dtype=float)
    if ensemble.ndim != 3 or truth.ndim != 2:
        raise ValueError("Expected [members,n,2] ensemble and [n,2] truth")
    if ensemble.shape[1:] != truth.shape:
        raise ValueError("Ensemble and truth population shapes differ")
    finite = np.isfinite(truth).all(axis=1) & np.isfinite(ensemble).all(axis=0).all(axis=1)
    if not finite.any():
        return {f"coverage_{int(level * 100)}": np.nan for level in levels}
    usable = ensemble[:, finite, :]
    reference = truth[finite]
    result = {}
    for level in levels:
        lower, upper = _central_interval(usable, level)
        inside = ((reference >= lower) & (reference <= upper))
        result[f"coverage_{int(level * 100)}"] = float(inside.mean())
    return result


def empirical_crps(ensemble: np.ndarray, truth: np.ndarray) -> float:
    """Empirical CRPS averaged over cells and axes.

    ``CRPS = E|X - y| - 0.5 E|X - X'|`` with both expectations taken over the
    ensemble members (the pairwise term is the exact ordered-pair mean, not
    an approximation). It reduces to MAE when the ensemble collapses to a
    point and to zero only for a perfect point forecast.
    """
    ensemble = np.asarray(ensemble, dtype=float)
    truth = np.asarray(truth, dtype=float)
    if ensemble.ndim != 3 or truth.ndim != 2:
        raise ValueError("Expected [members,n,2] ensemble and [n,2] truth")
    finite = np.isfinite(truth).all(axis=1) & np.isfinite(ensemble).all(axis=0).all(axis=1)
    if not finite.any():
        return np.nan
    usable = ensemble[:, finite, :]
    reference = truth[finite][None, :, :]
    members = len(usable)
    if members < 2:
        return np.nan
    absolute_error = np.abs(usable - reference).mean()
    # Mean over all (member pair, cell, axis) entries — the same population
    # as absolute_error, so CRPS >= 0 by the triangle inequality.
    spread = float(np.abs(usable[:, None, :, :] - usable[None, :, :, :]).mean())
    return float(absolute_error - 0.5 * spread)


def calibration_summary(ensemble: np.ndarray, truth: np.ndarray, levels=DEFAULT_LEVELS) -> dict[str, float]:
    """Coverage per level, CRPS and ensemble mean spread."""
    summary = coverage_at_levels(ensemble, truth, levels)
    summary["crps"] = empirical_crps(ensemble, truth)
    ensemble = np.asarray(ensemble, dtype=float)
    truth = np.asarray(truth, dtype=float)
    finite = np.isfinite(truth).all(axis=1) & np.isfinite(ensemble).all(axis=0).all(axis=1)
    summary["ensemble_mean_spread"] = (
        float(np.abs(ensemble - ensemble.mean(axis=0, keepdims=True))[:, finite].mean())
        if finite.any() else np.nan
    )
    summary["n_cells"] = int(finite.sum())
    summary["members"] = int(len(ensemble))
    return summary


def calibration_curve_points(
    ensemble: np.ndarray,
    truth: np.ndarray,
    levels=None,
) -> list[dict[str, float]]:
    """Reliability-diagram points: nominal vs empirical coverage."""
    levels = levels or np.linspace(0.1, 0.95, 18)
    points = []
    for level in levels:
        key = f"coverage_{int(round(level * 100))}"
        value = coverage_at_levels(ensemble, truth, (level,))[key]
        points.append({"nominal": float(level), "empirical": value})
    return points
