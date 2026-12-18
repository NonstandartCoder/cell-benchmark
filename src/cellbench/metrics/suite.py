"""Machine-readable registry of the benchmark metric suite.

One place that defines, for every reported number: what it measures, its
direction, its units, and when it is valid. ``cellbench metrics-definitions``
prints this structure so papers, the leaderboard and reviews can cite exact
semantics instead of prose. The registry is data; the implementations live in
rollout/matching/distributions/events/calibration and must stay in sync —
the keys here are the CSV column names.
"""
from __future__ import annotations

METRIC_SUITE = {
    "suite_version": "0.4",
    "coordinates": "positions normalized by frame diagonal unless stated otherwise",
    "groups": {
        "rollout_position": {
            "title": "Rollout position error (matched track IDs)",
            "metrics": {
                "rmse_normalized": {
                    "direction": "lower_is_better",
                    "units": "frame_diagonal",
                    "definition": "RMSE over cells whose track ID is matched between prediction and reference at the evaluated horizon.",
                    "valid_when": "autoregressive rollout without teacher forcing; fixed-population methods.",
                },
                "auc_error": {
                    "direction": "lower_is_better",
                    "units": "frame_diagonal",
                    "definition": "Trapezoid area under the RMSE(h) curve over evaluated horizons, divided by the horizon span.",
                },
                "long_short_growth": {
                    "direction": "lower_is_better",
                    "units": "ratio",
                    "definition": "Mean RMSE at h>=20 divided by mean RMSE at h<=5; how much the long horizon degrades relative to short.",
                },
                "coverage": {
                    "direction": "higher_is_better",
                    "units": "fraction",
                    "definition": "Fraction of window-start tracks still matched to a reference track at the horizon.",
                },
                "count_mae": {
                    "direction": "lower_is_better",
                    "units": "cells",
                    "definition": "Mean absolute error of population count between prediction and reference.",
                },
            },
        },
        "directional": {
            "title": "One-directional position errors (identity-free)",
            "metrics": {
                "pred_to_truth_mean": {
                    "direction": "lower_is_better",
                    "units": "frame_diagonal",
                    "definition": "Mean distance from each predicted cell to its nearest reference cell; penalizes misplaced and spurious predictions.",
                    "source": "cellbench.matching.directional_errors",
                },
                "truth_to_pred_mean": {
                    "direction": "lower_is_better",
                    "units": "frame_diagonal",
                    "definition": "Mean distance from each reference cell to its nearest prediction; penalizes missing cells.",
                    "source": "cellbench.matching.directional_errors",
                },
                "pred_to_truth_max": {
                    "direction": "lower_is_better",
                    "units": "frame_diagonal",
                    "definition": "Directed Hausdorff-style worst case over predicted cells.",
                },
            },
        },
        "distributions": {
            "title": "Distributional dynamics reproduction",
            "rationale": "Point errors alone cannot distinguish a model that reproduces population behaviour from one that only fits matched positions.",
            "metrics": {
                "msd_rel_error": {
                    "direction": "lower_is_better",
                    "units": "relative",
                    "definition": "Mean relative absolute difference between predicted and reference MSD curves over lags.",
                },
                "msd_curve_rmse": {
                    "direction": "lower_is_better",
                    "units": "frame_diagonal_squared",
                    "definition": "RMSE between predicted and reference mean-squared-displacement curves.",
                },
                "vacf_curve_rmse": {
                    "direction": "lower_is_better",
                    "units": "normalized",
                    "definition": "RMSE between predicted and reference normalized velocity autocorrelation curves (VACF(0)=1).",
                },
                "neighbor_exchange_w1": {
                    "direction": "lower_is_better",
                    "units": "jaccard_fraction",
                    "definition": "Wasserstein-1 distance between the distributions of per-cell neighbour-set retention (Jaccard) of prediction and reference.",
                },
                "speed_w1": {
                    "direction": "lower_is_better",
                    "units": "frame_diagonal",
                    "definition": "Wasserstein-1 distance between predicted and reference per-step speed distributions.",
                },
            },
        },
        "topology": {
            "title": "Scene topology consistency",
            "metrics": {
                "topology_edge_f1": {
                    "direction": "higher_is_better",
                    "units": "fraction",
                    "definition": "F1 of the radius-adjacency edge set between prediction and reference over Hungarian-matched nodes at the horizon.",
                },
                "topology_edge_jaccard": {
                    "direction": "higher_is_better",
                    "units": "fraction",
                    "definition": "Jaccard of the same matched-node radius-adjacency edge sets.",
                },
                "topology_matched_nodes": {
                    "direction": "higher_is_better",
                    "units": "cells",
                    "definition": "Number of one-to-one matched nodes used by the topology comparison.",
                },
            },
        },
        "events": {
            "title": "Population events",
            "metrics": {
                "division_f1": {
                    "direction": "higher_is_better",
                    "units": "fraction",
                    "definition": "F1 of division events matched one-to-one by parent track within a temporal tolerance (default 2 frames).",
                    "valid_when": "models that emit events; current fixed-population methods emit none and score recall 0.",
                    "source": "cellbench.events",
                },
                "death_f1": {
                    "direction": "higher_is_better",
                    "units": "fraction",
                    "definition": "F1 of death events matched one-to-one by parent track within a temporal tolerance; only scored when death ground truth exists.",
                    "valid_when": "metadata death_ground_truth is true (synthetic lineage, PhysiCell, audited ALFI); never CTC track ends.",
                },
            },
        },
        "calibration": {
            "title": "Uncertainty calibration (stochastic models)",
            "metrics": {
                "coverage_{50,80,90,95}": {
                    "direction": "closer_to_nominal_is_better",
                    "units": "fraction",
                    "definition": "Empirical marginal central-interval coverage of the ensemble at the nominal level, computed per axis and averaged; a calibrated ensemble attains the nominal value.",
                    "source": "cellbench.calibration",
                },
                "crps": {
                    "direction": "lower_is_better",
                    "units": "frame_diagonal",
                    "definition": "Empirical continuous ranked probability score over the ensemble members, penalizing bias and dispersion error jointly.",
                },
                "ensemble_mean_spread": {
                    "direction": "context",
                    "units": "frame_diagonal",
                    "definition": "Mean absolute deviation of ensemble members from the ensemble mean; reported alongside coverage for interpreting over/under-dispersion.",
                },
            },
        },
        "segmentation_noise": {
            "title": "Paired segmentation Noise Fraction (unchanged formula)",
            "metrics": {
                "noise_fraction_classic_mean": {
                    "direction": "lower_is_better",
                    "units": "unitless",
                    "definition": "Unweighted mean over five shape features of population variance (ddof=0) of the model-vs-reference feature differences; 0 means identical.",
                    "source": "cellbench.vendor.segmentation_noise",
                },
            },
        },
    },
}


def metric_suite() -> dict:
    """Return the metric suite registry (JSON-serializable)."""
    return METRIC_SUITE
