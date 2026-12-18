"""Tests for cross-cutting analyses: rank disconnect and horizon decomposition."""
from __future__ import annotations

import pandas as pd
import pytest

from cellbench.pipeline.analysis import load_run_tables, rank_disconnect, horizon_decomposition


def _summary_row(dataset, model, auc, corruption="clean"):
    return {"dataset": dataset, "model": model, "corruption": corruption,
            "jitter_px": 0, "drop_fraction": 0, "auc_error": auc}


def _horizon_row(dataset, model, horizon, rmse, corruption="clean", count_mae=1.0, f1=1.0,
                 pred_to_truth=0.1):
    return {"dataset": dataset, "model": model, "corruption": corruption,
            "jitter_px": 0, "drop_fraction": 0, "horizon": horizon,
            "rmse_normalized": rmse, "count_mae": count_mae,
            "topology_edge_f1": f1, "pred_to_truth_mean": pred_to_truth}


def _tables(models_aucs_h1):
    summary = pd.DataFrame([_summary_row("D", model, auc)
                            for model, auc, _ in models_aucs_h1])
    horizons = pd.DataFrame([_horizon_row("D", model, h, rmse * (1.0 + 0.1 * h))
                             for model, _, rmse in models_aucs_h1
                             for h in (1, 5, 10)])
    return summary, horizons


def test_rank_disconnect_perfect_correlation():
    models = [(f"m{i}", 0.5 + 0.5 * i, 0.1 + 0.05 * i) for i in range(5)]
    summary, horizons = _tables(models)
    result = rank_disconnect(summary, horizons)
    dataset_row = result[result["dataset"] == "D"].iloc[0]
    assert dataset_row["n_models"] == 5
    assert dataset_row["spearman_rho"] == pytest.approx(1.0)
    pooled = result[result["dataset"] == "POOLED"].iloc[0]
    assert pooled["spearman_rho"] == pytest.approx(1.0)


def test_rank_disconnect_inverse_and_min_models():
    # one-step error descends while rollout AUC grows: rho must be -1
    models = [(f"m{i}", 0.5 + 0.5 * i, 0.6 - 0.05 * i) for i in range(5)]
    summary, horizons = _tables(models)
    result = rank_disconnect(summary, horizons)
    assert result[result["dataset"] == "D"].iloc[0]["spearman_rho"] == pytest.approx(-1.0)
    # with more models than available the whole analysis is empty, not wrong
    assert rank_disconnect(summary, horizons, min_models=6).empty


def test_rank_disconnect_averages_repeated_runs_and_filters_corruption():
    noisy = pd.DataFrame([_summary_row("D", "m", 1.0, corruption="jitter_2px")])
    horizons = pd.DataFrame([_horizon_row("D", "m", 1, 0.1, corruption="jitter_2px")])
    models = [(f"m{i}", 0.5 + 0.5 * i, 0.1 + 0.05 * i) for i in range(4)]
    summary, horizons = _tables(models)
    summary = pd.concat([summary, summary], ignore_index=True)  # same run twice
    result = rank_disconnect(summary, horizons)
    assert result[result["dataset"] == "D"].iloc[0]["n_models"] == 4
    assert rank_disconnect(pd.concat([summary, noisy]), pd.concat([horizons, horizons]),
                           corruption="clean").iloc[0]["n_models"] == 4


def test_horizon_decomposition_growth_and_dominant():
    rows = [
        _horizon_row("D", "gnn", 1, 0.1, count_mae=0.0, f1=1.0, pred_to_truth=0.2),
        _horizon_row("D", "gnn", 10, 0.3, count_mae=4.0, f1=0.5, pred_to_truth=0.2),
    ]
    long, dominant = horizon_decomposition(pd.DataFrame(rows))
    position = long[(long["model"] == "gnn") & (long["component"] == "position_rmse")
                    & (long["horizon"] == 10)].iloc[0]
    assert position["growth_factor"] == pytest.approx(3.0)
    assert position["delta"] == pytest.approx(0.2)
    count = long[(long["model"] == "gnn") & (long["component"] == "count_mae")
                 & (long["horizon"] == 10)].iloc[0]
    # zero base makes the ratio meaningless: NaN growth, honest delta
    assert pd.isna(count["growth_factor"])
    assert count["delta"] == pytest.approx(4.0)
    row = dominant.iloc[0]
    assert row["dominant_component"] == "count_mae"
    assert row["criterion"] == "delta"
    assert row["dominant_score"] == pytest.approx(4.0)


def test_horizon_decomposition_inverts_topology_and_picks_delta_when_needed():
    rows = [
        _horizon_row("D", "m", 1, 0.1, count_mae=0.0, f1=1.0, pred_to_truth=0.1),
        _horizon_row("D", "m", 10, 0.1, count_mae=0.0, f1=0.5, pred_to_truth=0.1),
    ]
    long, dominant = horizon_decomposition(pd.DataFrame(rows))
    topology = long[(long["component"] == "topology_loss") & (long["horizon"] == 10)].iloc[0]
    # F1 1.0 -> 0.5 is stored as loss 0.0 -> 0.5: growth means degradation
    assert topology["value"] == pytest.approx(0.5)
    assert pd.isna(topology["growth_factor"])
    assert topology["delta"] == pytest.approx(0.5)
    row = dominant.iloc[0]
    assert row["dominant_component"] == "topology_loss"
    assert row["criterion"] == "delta"


def test_horizon_decomposition_ignores_other_corruption():
    rows = [_horizon_row("D", "m", 1, 0.1), _horizon_row("D", "m", 10, 0.3),
            _horizon_row("D", "m", 1, 9.9, corruption="jitter_2px")]
    long, dominant = horizon_decomposition(pd.DataFrame(rows))
    assert set(long["model"]) == {"m"}
    assert len(dominant) == 1


def test_load_run_tables_stacks_and_labels(tmp_path):
    first = tmp_path / "run_a_summary.csv"
    second = tmp_path / "run_b_summary.csv"
    _tables([("m0", 1.0, 0.1)])[0].to_csv(first, index=False)
    _tables([("m1", 2.0, 0.2)])[0].to_csv(second, index=False)
    summary, horizons = load_run_tables([first, second], [])
    assert sorted(summary["run"].unique()) == ["run_a_summary", "run_b_summary"]
    assert len(summary) == 2
    assert horizons.empty
