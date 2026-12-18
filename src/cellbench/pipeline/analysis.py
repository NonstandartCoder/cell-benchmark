"""Cross-cutting analyses over saved rollout artifacts.

Two analyses turn the leaderboard into findings:

1. ``rank_disconnect`` — Spearman correlation between the one-step error
   (smallest evaluated horizon) and the rollout AUC across models. A low
   correlation is the headline claim: single-step accuracy does not predict
   autoregressive stability, so reporting only one-step scores is misleading.

2. ``horizon_decomposition`` — per-horizon growth of positional, count and
   topology error components relative to the first horizon: *what* degrades
   during long rollouts, not only *how much*.

Both operate on CSVs written by ``cellbench evaluate`` (``*_summary.csv`` and
``*_by_horizon.csv``); nothing here re-runs models, so the analyses are cheap
post-processing and stay reproducible from the run artifacts alone.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

GROUP_COLUMNS = ["dataset", "model", "corruption", "jitter_px", "drop_fraction"]

# component name -> by_horizon column; entries in INVERTED_COMPONENTS store
# the "good" metric (higher is better) and are converted to a loss (1 - x).
DEFAULT_COMPONENTS = {
    "position_rmse": "rmse_normalized",
    "count_mae": "count_mae",
    "topology_loss": "topology_edge_f1",
    "pred_to_truth": "pred_to_truth_mean",
}
INVERTED_COMPONENTS = {"topology_loss"}


def load_run_tables(
    summary_paths: list[Path] | tuple[Path, ...] = (),
    by_horizon_paths: list[Path] | tuple[Path, ...] = (),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stack evaluate outputs from one or several runs.

    Every row is tagged with a ``run`` label derived from the file stem, so
    multi-seed runs can be pooled and later aggregated per (dataset, model).
    """
    def _stack(paths: list[Path]) -> pd.DataFrame:
        frames = []
        for path in paths:
            frame = pd.read_csv(path)
            frame["run"] = Path(path).stem
            frames.append(frame)
        if not frames:
            return pd.DataFrame()
        return pd.concat(frames, ignore_index=True)

    return _stack(list(summary_paths)), _stack(list(by_horizon_paths))


def _first_horizon_rmse(by_horizon: pd.DataFrame) -> pd.Series:
    ordered = by_horizon.sort_values("horizon")
    first = ordered.groupby(GROUP_COLUMNS, dropna=False).head(1)
    return first.set_index(GROUP_COLUMNS)["rmse_normalized"].rename("first_horizon_rmse")


def rank_disconnect(
    summary: pd.DataFrame,
    by_horizon: pd.DataFrame,
    *,
    corruption: str = "clean",
    min_models: int = 4,
    value_column: str = "auc_error",
) -> pd.DataFrame:
    """Spearman rho between first-horizon RMSE and rollout AUC across models.

    Rows are (dataset, model) pairs of one corruption level; repeated runs of
    the same model are averaged first, so extra seeds do not fake significance.
    ``POOLED`` row correlates over all (dataset, model) pairs at once. Groups
    with fewer than ``min_models`` distinct models are skipped — a rank
    correlation over two or three points says nothing.
    """
    if summary.empty or by_horizon.empty:
        raise ValueError("Both summary and by-horizon tables are required")
    summary = summary[summary["corruption"] == corruption].copy()
    horizon = by_horizon[by_horizon["corruption"] == corruption].copy()
    merged = summary.merge(_first_horizon_rmse(horizon).reset_index(), on=GROUP_COLUMNS, how="inner")
    merged = merged.dropna(subset=["first_horizon_rmse", value_column])
    per_model = merged.groupby(GROUP_COLUMNS, dropna=False)[["first_horizon_rmse", value_column]].mean().reset_index()

    rows = []
    for dataset, group in list(per_model.groupby("dataset")) + [("POOLED", per_model)]:
        if group["model"].nunique() < min_models:
            continue
        rho, pvalue = spearmanr(group["first_horizon_rmse"], group[value_column])
        rows.append({
            "dataset": dataset,
            "n_models": int(group["model"].nunique()),
            "spearman_rho": float(rho) if np.isfinite(rho) else np.nan,
            "p_value": float(pvalue) if np.isfinite(pvalue) else np.nan,
            "value_column": value_column,
            "corruption": corruption,
        })
    return pd.DataFrame(rows)


def _growth_and_delta(value: float, base: float) -> tuple[float, float]:
    growth = value / base if np.isfinite(base) and base > 0 and np.isfinite(value) else np.nan
    delta = value - base if np.isfinite(base) and np.isfinite(value) else np.nan
    return growth, delta


def horizon_decomposition(
    by_horizon: pd.DataFrame,
    *,
    corruption: str = "clean",
    components: dict[str, str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Growth of each error component relative to the first horizon.

    Returns ``(long, dominant)``. ``long`` holds one row per
    (dataset, model, horizon, component) with the raw value, the ratio
    ``value / value_at_first_horizon`` and the absolute ``delta``. ``dominant``
    names the fastest growing component at each group's largest evaluated
    horizon. Groups where every component has a positive first-horizon base
    are ranked by growth factor; groups where any component starts from zero
    (common for count error) are ranked by absolute change instead, because a
    ratio from zero is meaningless — the ``criterion`` column records which
    scale was used. ``topology_loss`` is stored as ``1 - F1`` so growth always
    means degradation.
    """
    components = dict(DEFAULT_COMPONENTS if components is None else components)
    frame = by_horizon[by_horizon["corruption"] == corruption].copy()
    if frame.empty:
        raise ValueError(f"No rows with corruption='{corruption}'")
    for name, column in components.items():
        frame[name] = 1.0 - frame[column] if name in INVERTED_COMPONENTS else frame[column]

    long_rows: list[dict] = []
    dominant_rows: list[dict] = []
    for keys, group in frame.groupby(GROUP_COLUMNS, dropna=False):
        group = group.sort_values("horizon")
        first_row = group.iloc[0]
        last_row = group.iloc[-1]
        base = {name: first_row[name] for name in components}
        for _, row in group.iterrows():
            for name in components:
                value = row[name]
                if not np.isfinite(value):
                    continue
                growth, delta = _growth_and_delta(float(value), float(base[name]))
                long_rows.append(dict(zip(GROUP_COLUMNS, keys)) | {
                    "horizon": int(row["horizon"]),
                    "component": name,
                    "value": float(value),
                    "growth_factor": growth,
                    "delta": delta,
                })
        by_growth = {name: _growth_and_delta(float(last_row[name]), float(base[name]))[0] for name in components}
        by_delta = {name: _growth_and_delta(float(last_row[name]), float(base[name]))[1] for name in components}
        zero_base = any(np.isfinite(base[name]) and base[name] <= 0 for name in components)
        if zero_base:
            finite_delta = {name: value for name, value in by_delta.items() if np.isfinite(value)}
            if not finite_delta:
                continue
            best = max(finite_delta, key=finite_delta.get)
            criterion = "delta"
            score = finite_delta[best]
        else:
            finite_growth = {name: value for name, value in by_growth.items() if np.isfinite(value)}
            if not finite_growth:
                continue
            best = max(finite_growth, key=finite_growth.get)
            criterion = "growth_factor"
            score = finite_growth[best]
        dominant_rows.append(dict(zip(GROUP_COLUMNS, keys)) | {
            "horizon": int(last_row["horizon"]),
            "dominant_component": best,
            "criterion": criterion,
            "dominant_score": float(score),
            **{f"growth_{name}": float(value) if np.isfinite(value) else np.nan for name, value in by_growth.items()},
            **{f"delta_{name}": float(value) if np.isfinite(value) else np.nan for name, value in by_delta.items()},
        })
    return pd.DataFrame(long_rows), pd.DataFrame(dominant_rows)
