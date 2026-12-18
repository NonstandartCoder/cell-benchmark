#!/usr/bin/env python3
"""Tune ``distance_tolerance`` for position-based event matching.

Protocol (docs/NEXT_STEPS.md item: "tune distance_tolerance on
Synthetic-Lineage"): the reference events of the synthetic test sequence are
re-predicted by a simulated imperfect tracker — every instance position is
perturbed with Gaussian noise of ``k`` cell radii, track identities are
remapped (incomparable, as for real cross-model predictions), each event is
kept with probability ``detection_rate`` and shifted by up to +-tolerance
frames, and extra false-positive events are added at random real cells. The
sweep then scores ``match_events_by_position`` over a grid of distance
tolerances and reports precision/recall/F1 per level.

Recommendation: the smallest tolerance whose mean F1 at the primary noise
level (k = 1 cell radius) reaches 95% of that level's best mean F1. Large
tolerances inflate F1 by letting false positives match reference events at
unrelated positions, so the recommendation is deliberately based on
saturation, not on the global maximum.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from cellbench.metrics.events import match_events_by_position, read_events
from cellbench.data.synthetic import NOMINAL_RADIUS_PX

SEQUENCE = Path("data/processed/Synthetic-Lineage/02")
OUTPUT = Path("results/distance_tolerance_sweep.csv")
RNG_SEED = 2026
DETECTION_RATE = 0.9
FP_RATE = 0.10
TEMPORAL_TOLERANCE = 2
GRID = np.round(np.arange(0.0025, 0.1001, 0.0025), 4)
NOISE_LEVELS = [0.5, 1.0, 2.0]  # in units of one nominal cell radius
REPETITIONS = 5


def simulate_predictions(
    instances: pd.DataFrame,
    reference: pd.DataFrame,
    sigma: float,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (predicted_instances, predicted_events) for one noise level."""
    predicted_instances = instances.copy()
    ids = predicted_instances["track_id"].unique()
    remap = dict(zip(ids, rng.permutation(np.arange(1, len(ids) + 1))))
    predicted_instances["track_id"] = predicted_instances["track_id"].map(remap)
    noise = rng.normal(0.0, sigma, size=(len(predicted_instances), 2))
    predicted_instances["centroid_y"] += noise[:, 0]
    predicted_instances["centroid_x"] += noise[:, 1]

    kept = reference.sample(frac=DETECTION_RATE, random_state=int(rng.integers(2**32)))
    jitter = rng.integers(-TEMPORAL_TOLERANCE, TEMPORAL_TOLERANCE + 1, size=len(kept))
    predicted_events = kept.copy()
    predicted_events["track_id"] = predicted_events["track_id"].map(remap)
    predicted_events["t"] = np.clip(predicted_events["t"] + jitter, 0, int(instances["t"].max()))
    predicted_events["child_track_id"] = 0

    n_fp = int(round(FP_RATE * len(reference)))
    if n_fp:
        frames = predicted_instances["t"].unique()
        rows = []
        for _ in range(n_fp):
            row = predicted_instances.iloc[int(rng.integers(len(predicted_instances)))]
            t = int(rng.choice(frames))
            rows.append({
                "sequence_id": row["sequence_id"], "event_type": reference["event_type"].iloc[0],
                "t": t, "track_id": int(row["track_id"]), "child_track_id": 0,
            })
        predicted_events = pd.concat([predicted_events, pd.DataFrame(rows)], ignore_index=True)
    return predicted_instances, predicted_events.reset_index(drop=True)


def main() -> int:
    rng = np.random.default_rng(RNG_SEED)
    instances = pd.read_csv(SEQUENCE / "instances.csv.gz")
    diagonal = float(np.hypot(
        instances["centroid_y"].max(), instances["centroid_x"].max()
    ))
    cell_radius = NOMINAL_RADIUS_PX / diagonal

    rows = []
    for event_type in ("division", "death"):
        reference = read_events(SEQUENCE / "events.csv", event_type)
        for k in NOISE_LEVELS:
            sigma = k * cell_radius
            for repetition in range(REPETITIONS):
                predicted_instances, predicted_events = simulate_predictions(
                    instances, reference, sigma, rng
                )
                for distance_tolerance in GRID:
                    counts = match_events_by_position(
                        predicted_events, reference,
                        predicted_instances, instances,
                        tolerance=TEMPORAL_TOLERANCE,
                        distance_tolerance=float(distance_tolerance),
                    )
                    total_p = counts.true_positive + counts.false_positive
                    total_r = counts.true_positive + counts.false_negative
                    precision = counts.true_positive / total_p if total_p else float("nan")
                    recall = counts.true_positive / total_r if total_r else float("nan")
                    f1 = (2 * precision * recall / (precision + recall)
                          if precision == precision and recall == recall and (precision + recall) else 0.0)
                    rows.append({
                        "event_type": event_type,
                        "noise_radii": k,
                        "repetition": repetition,
                        "detection_rate": DETECTION_RATE,
                        "fp_rate": FP_RATE,
                        "distance_tolerance": float(distance_tolerance),
                        "true_positives": counts.true_positive,
                        "false_positives": counts.false_positive,
                        "false_negatives": counts.false_negative,
                        "precision": round(precision, 4),
                        "recall": round(recall, 4),
                        "f1": round(f1, 4),
                    })

    frame = pd.DataFrame(rows)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUTPUT, index=False)
    print(f"written {OUTPUT} ({len(frame)} rows)")

    means = frame.groupby(["event_type", "noise_radii", "distance_tolerance"]).f1.mean().reset_index()
    print(f"\n{'type':<9}{'k(radii)':>9}{'best F1':>9}{'tol@best':>10}{'rec. tol':>10}{'F1@rec':>8}")
    recommendations = {}
    for event_type in ("division", "death"):
        for k in NOISE_LEVELS:
            sub = means[(means.event_type == event_type) & (means.noise_radii == k)]
            best = sub.loc[sub.f1.idxmax()]
            within = sub[sub.f1 >= 0.95 * sub.f1.max() - 1e-9]
            rec = within.iloc[0]
            recommendations[(event_type, k)] = rec.distance_tolerance
            print(f"{event_type:<9}{k:>9.1f}{best.f1:>9.3f}{best.distance_tolerance:>10.4f}"
                  f"{rec.distance_tolerance:>10.4f}{rec.f1:>8.3f}")

    primary = recommendations[("division", 1.0)]
    death_primary = recommendations[("death", 1.0)]
    print(f"\nprimary recommendation (k=1, saturation criterion):")
    print(f"  divisions: distance_tolerance = {primary}")
    print(f"  deaths:    distance_tolerance = {death_primary}")
    print("  (large tolerances inflate F1 by matching false positives at")
    print("   unrelated positions; saturation at realistic noise is the criterion)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
