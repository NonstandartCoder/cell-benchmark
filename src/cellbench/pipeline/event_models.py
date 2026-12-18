"""Event-generating baselines: branching processes over simulated populations.

The eight position dynamics models keep the population composition fixed, so
they honestly score division/death recall of zero. This module adds the
missing piece of the event axis: a branching-process baseline that *predicts*
events. It fits per-cell-frame hazard rates (division, death, entry) on the
training sequences, then simulates a persistent-random-walk population from
the evaluation sequence's first frame, emitting predicted division, death and
entry events with the same schema as the synthetic ground truth.

Scoring uses position-based matching (``match_events_by_position``) because
simulated track identities are not comparable with the reference ones; the
distance tolerance is in frame-diagonal units, calibrated by
``scripts/tune_distance_tolerance.py``.

A neural birth/death head on top of the GNN stays future work until full
GPU runs: the metrics in ``events.py`` already accept its predictions.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..metrics.events import DEATH, DIVISION, EVENT_COLUMNS, match_events_by_position, read_events
from ..data.synthetic import NOMINAL_RADIUS_PX, _Population

ENTRY = "entry"


@dataclass
class BranchingProcess:
    """Per-cell-frame hazard rates fitted on reference events."""

    division_rate: float
    death_rate: float
    entry_rate: float

    def as_dict(self) -> dict[str, float]:
        return {
            "division_rate": self.division_rate,
            "death_rate": self.death_rate,
            "entry_rate": self.entry_rate,
        }


def fit_branching_process(
    instances: pd.DataFrame,
    events: pd.DataFrame,
) -> BranchingProcess:
    """Fit hazard rates from one or more training sequences.

    Divisions are counted as distinct (t, track_id) parent events — the
    generator emits one row per child, so naive row counts would double the
    rate. Death is fitted only where real death ground truth exists; callers
    working with CTC data (``unknown_termination`` markers) must not treat
    track ends as deaths.
    """
    cell_frames = max(len(instances), 1)
    frames = max(int(instances["t"].nunique()), 1)
    divisions = len(events[events["event_type"] == DIVISION].drop_duplicates(subset=["t", "track_id"]))
    deaths = len(events[events["event_type"] == DEATH].drop_duplicates(subset=["t", "track_id"]))
    entries = len(events[events["event_type"] == ENTRY])
    return BranchingProcess(
        division_rate=divisions / cell_frames,
        death_rate=deaths / cell_frames,
        entry_rate=entries / frames,
    )


def simulate_branching_process(
    params: BranchingProcess,
    sequence_id: str,
    initial_instances: pd.DataFrame,
    frames: int,
    image_shape: tuple[int, int],
    rng: np.random.Generator,
    velocity_sigma: float,
    persistence: float,
    max_cells: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Simulate a branching population and return (events, instances).

    The population starts from the evaluation sequence's first-frame positions
    (the same initial condition convention as the position rollouts) and moves
    with the persistent random walk used by the synthetic generator.
    """
    population = _Population(rng, image_shape, velocity_sigma, persistence)
    first_frame = initial_instances[initial_instances["t"] == initial_instances["t"].min()]
    for row in first_frame.itertuples():
        population.spawn(np.array([row.centroid_y, row.centroid_x]), velocity=np.zeros(2))

    events: list[dict] = []
    instances: list[dict] = []

    def record(time: int) -> None:
        for track_id, cell in sorted(population.cells.items()):
            y, x = cell["position"]
            instances.append({
                "sequence_id": sequence_id, "t": int(time), "track_id": int(track_id),
                "centroid_y": float(y), "centroid_x": float(x),
            })

    for t in range(frames):
        population.step()
        record(t)
        if t == frames - 1:
            break
        dying = [tid for tid in population.cells if rng.random() < params.death_rate]
        dividing = [
            tid for tid in population.cells
            if tid not in dying and rng.random() < params.division_rate
            and len(population.cells) + 1 < max_cells
        ]
        arrivals = 1 if (
            rng.random() < params.entry_rate
            and len(population.cells) + len(dividing) < max_cells
        ) else 0
        for tid in dying:
            events.append({
                "sequence_id": sequence_id, "event_type": DEATH, "t": int(t),
                "track_id": int(tid), "child_track_id": 0,
                "evidence": "branching_process_baseline",
            })
            del population.cells[tid]
        for tid in dividing:
            parent = population.cells.pop(tid)
            separation = rng.uniform(1.5 * NOMINAL_RADIUS_PX, 3.0 * NOMINAL_RADIUS_PX)
            direction = rng.normal(size=2)
            direction /= np.linalg.norm(direction) + 1e-9
            first = population.spawn(parent["position"] + separation * direction, parent["velocity"].copy())
            second = population.spawn(parent["position"] - separation * direction, parent["velocity"].copy())
            for child in (first, second):
                events.append({
                    "sequence_id": sequence_id, "event_type": DIVISION, "t": int(t + 1),
                    "track_id": int(tid), "child_track_id": int(child),
                    "evidence": "branching_process_baseline",
                })
        for _ in range(arrivals):
            entry_id = population.spawn(np.array([
                rng.uniform(0, image_shape[0]), rng.uniform(0, image_shape[1])
            ]))
            events.append({
                "sequence_id": sequence_id, "event_type": ENTRY, "t": int(t + 1),
                "track_id": int(entry_id), "child_track_id": 0,
                "evidence": "branching_process_baseline",
            })

    event_frame = pd.DataFrame(events, columns=EVENT_COLUMNS + ["evidence"])
    instance_frame = pd.DataFrame(
        instances, columns=["sequence_id", "t", "track_id", "centroid_y", "centroid_x"]
    )
    return event_frame, instance_frame


def score_events_by_position(
    predicted: pd.DataFrame,
    reference: pd.DataFrame,
    predicted_instances: pd.DataFrame,
    reference_instances: pd.DataFrame,
    tolerance: int = 2,
    distance_tolerance: float = 0.005,
) -> dict:
    """Precision/recall/F1 of one event type via position-based matching."""
    counts = match_events_by_position(
        predicted, reference, predicted_instances, reference_instances,
        tolerance=tolerance, distance_tolerance=distance_tolerance,
    )
    total_p = counts.true_positive + counts.false_positive
    total_r = counts.true_positive + counts.false_negative
    precision = counts.true_positive / total_p if total_p else float("nan")
    recall = counts.true_positive / total_r if total_r else float("nan")
    f1 = (2 * precision * recall / (precision + recall)
          if precision == precision and recall == recall and (precision + recall) else 0.0)
    return {
        "reference_events": int(len(reference)),
        "predicted_events": int(len(predicted)),
        "count_ratio": (len(predicted) / len(reference)) if len(reference) else float("nan"),
        "true_positives": counts.true_positive,
        "false_positives": counts.false_positive,
        "false_negatives": counts.false_negative,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def run_branching_baseline(
    dataset_root: Path,
    train_sequences: list[str],
    eval_sequences: list[str],
    seed: int = 2026,
    tolerance: int = 2,
    distance_tolerance: float = 0.005,
    results_dir: Path | None = None,
) -> tuple[dict, list[dict]]:
    """Fit on ``train_sequences``, simulate and score ``eval_sequences``.

    Predicted event tables are written to ``results_dir`` (default: the
    standard layout ``<package root>/results`` for datasets living under
    ``<package root>/data/processed/<dataset>``). Returns (fitted params
    dict, per-sequence/per-type summary).
    """
    dataset_root = Path(dataset_root)
    metadata = json.loads((dataset_root / "metadata.json").read_text(encoding="utf-8"))
    settings = metadata.get("generator", {})
    image_shape = tuple(settings.get("image_shape", [768, 1024]))
    frames = int(settings.get("frames", 64))
    max_cells = int(settings.get("max_cells", 160))
    velocity_sigma = float(settings.get("velocity_sigma_px", 2.0))
    persistence = float(settings.get("velocity_persistence", 0.85))

    train_instances, train_events = [], []
    for sequence_id in train_sequences:
        directory = dataset_root / sequence_id
        train_instances.append(pd.read_csv(directory / "instances.csv.gz"))
        train_events.append(read_events(directory / "events.csv"))
    params = fit_branching_process(
        pd.concat(train_instances, ignore_index=True),
        pd.concat(train_events, ignore_index=True),
    )

    rng = np.random.default_rng(seed)
    summary: list[dict] = []
    for sequence_id in eval_sequences:
        directory = dataset_root / sequence_id
        reference_instances = pd.read_csv(directory / "instances.csv.gz")
        reference_events = read_events(directory / "events.csv")
        predicted_events, predicted_instances = simulate_branching_process(
            params, sequence_id, reference_instances, frames, image_shape,
            rng, velocity_sigma, persistence, max_cells,
        )
        for event_type in (DIVISION, DEATH):
            reference = reference_events[reference_events["event_type"] == event_type]
            predicted = predicted_events[predicted_events["event_type"] == event_type]
            row = {
                "sequence_id": sequence_id,
                "event_type": event_type,
                "temporal_tolerance": tolerance,
                "distance_tolerance": distance_tolerance,
                **score_events_by_position(
                    predicted, reference, predicted_instances, reference_instances,
                    tolerance=tolerance, distance_tolerance=distance_tolerance,
                ),
            }
            summary.append(row)
        results_directory = Path(results_dir) if results_dir is not None else dataset_root.parent.parent.parent / "results"
        results_directory.mkdir(parents=True, exist_ok=True)
        predicted_events.to_csv(
            results_directory / f"events_baseline_{sequence_id}.csv",
            index=False,
        )
    return params.as_dict(), summary
