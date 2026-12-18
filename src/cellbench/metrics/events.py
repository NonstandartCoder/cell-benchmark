"""Division and death event metrics with explicit temporal tolerance.

Event ground truth lives in ``events.csv``. CTC conversion emits ``division``
links and ``unknown_termination`` markers; it never fabricates death labels.
Real death ground truth only exists where a source provides it (the synthetic
lineage generator shipped in this package, PhysiCell scenarios or audited ALFI
data). The metrics therefore refuse to score death on datasets whose metadata
says ``death_ground_truth`` is false, instead of silently scoring noise.

Matching protocol: a predicted event matches a reference event of the same
type when both agree on the parent track identity and the predicted time is
within ``tolerance`` frames of the reference time. Position-based matching is
offered as a fallback for models whose track identities are not comparable
with the reference. Each reference event matches at most one prediction; the
earliest matching prediction wins. Precision, recall and F1 follow from the
matched counts.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path

import numpy as np
import pandas as pd

EVENT_COLUMNS = ["sequence_id", "event_type", "t", "track_id", "child_track_id"]
DIVISION = "division"
DEATH = "death"


@dataclass
class EventCounts:
    true_positive: int = 0
    false_positive: int = 0
    false_negative: int = 0
    matched_pairs: list[dict] = field(default_factory=list)


def _prf(counts: EventCounts) -> dict[str, float]:
    tp, fp, fn = counts.true_positive, counts.false_positive, counts.false_negative
    if tp == 0 and fp == 0 and fn == 0:
        # Nothing to predict and nothing missed: the degenerate perfect case.
        precision, recall, f1 = 1.0, 1.0, 1.0
    elif tp == 0:
        # Missed everything: F1 is 0 even when precision is undefined
        # (no predictions at all).
        precision = tp / (tp + fp) if (tp + fp) else float("nan")
        recall = tp / (tp + fn) if (tp + fn) else float("nan")
        f1 = 0.0
    else:
        precision = tp / (tp + fp) if (tp + fp) else float("nan")
        recall = tp / (tp + fn) if (tp + fn) else float("nan")
        if precision != precision or recall != recall:
            f1 = float("nan")
        else:
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "true_positives": int(tp),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def read_events(path: str | Path, event_type: str | None = None) -> pd.DataFrame:
    events = pd.read_csv(path)
    missing = set(EVENT_COLUMNS) - set(events.columns)
    if missing:
        raise ValueError(f"Event table is missing columns {sorted(missing)}")
    if event_type is not None:
        events = events[events["event_type"] == event_type].copy()
    return events.reset_index(drop=True)


def match_events(
    predicted: pd.DataFrame,
    reference: pd.DataFrame,
    tolerance: int = 2,
) -> EventCounts:
    """Greedy one-to-one temporal matching on parent track identity."""
    predicted = predicted.reset_index(drop=True)
    reference = reference.reset_index(drop=True)
    if predicted.empty and reference.empty:
        return EventCounts(0, 0, 0, [])
    if predicted.empty:
        return EventCounts(0, 0, len(reference), [])
    if reference.empty:
        return EventCounts(0, len(predicted), 0, [])
    candidates = []
    for pred_index, prediction in predicted.iterrows():
        for ref_index, reference_row in reference.iterrows():
            delta = abs(int(prediction["t"]) - int(reference_row["t"]))
            if delta <= tolerance and int(prediction["track_id"]) == int(reference_row["track_id"]):
                candidates.append((int(delta), int(pred_index), int(ref_index)))
    candidates.sort()
    used_pred, used_ref, pairs = set(), set(), []
    for delta, pred_index, ref_index in candidates:
        if pred_index in used_pred or ref_index in used_ref:
            continue
        used_pred.add(pred_index)
        used_ref.add(ref_index)
        pairs.append({
            "predicted_t": int(predicted.loc[pred_index, "t"]),
            "reference_t": int(reference.loc[ref_index, "t"]),
            "track_id": int(reference.loc[ref_index, "track_id"]),
            "delta_frames": delta,
        })
    return EventCounts(
        true_positive=len(pairs),
        false_positive=len(predicted) - len(pairs),
        false_negative=len(reference) - len(pairs),
        matched_pairs=pairs,
    )


def _positions_by_track(instances: pd.DataFrame) -> dict[int, dict[int, np.ndarray]]:
    lookup: dict[int, dict[int, np.ndarray]] = {}
    for track_id, track in instances.groupby("track_id"):
        lookup[int(track_id)] = {
            int(row.t): np.array([row.centroid_y, row.centroid_x], dtype=float)
            for row in track.itertuples()
        }
    return lookup


def _position_near(
    lookup: dict[int, dict[int, np.ndarray]],
    track_id: int,
    t: int,
) -> np.ndarray | None:
    """Position of a track at ``t``, or its nearest existing frame.

    Division events are stamped at the first frame with children, where the
    parent no longer exists in the instance table (the parent is last seen at
    ``t - 1``). Predicted events may additionally carry a temporal jitter of
    up to ``tolerance`` frames, so the parent can sit up to ``tolerance + 1``
    frames away from the stamped time. The closest frame where the track
    actually exists is therefore used instead of a bounded window.
    """
    track = lookup.get(track_id, {})
    if t in track:
        return track[t]
    if not track:
        return None
    nearest = min(track, key=lambda frame: (abs(frame - t), frame))
    return track[nearest]


def _frame_diagonal(*frames: pd.DataFrame) -> float:
    """Frame-diagonal estimate from the largest observed centroid coordinates."""
    y = max(float(frame["centroid_y"].max()) for frame in frames)
    x = max(float(frame["centroid_x"].max()) for frame in frames)
    return float(np.hypot(y, x))


def match_events_by_position(
    predicted: pd.DataFrame,
    reference: pd.DataFrame,
    predicted_instances: pd.DataFrame,
    reference_instances: pd.DataFrame,
    tolerance: int = 2,
    distance_tolerance: float = 0.10,
) -> EventCounts:
    """Position-based matching for incomparable track identities.

    An event matches when the predicted parent position (taken at the event
    frame, or the closest frame where the parent exists within the temporal
    tolerance) is within ``distance_tolerance`` — a fraction of the frame
    diagonal, estimated from the largest observed centroids — of the reference
    parent position. Greedy nearest-first matching.
    """
    predicted = predicted.reset_index(drop=True)
    reference = reference.reset_index(drop=True)
    if predicted.empty and reference.empty:
        return EventCounts(0, 0, 0, [])
    if predicted.empty:
        return EventCounts(0, 0, len(reference), [])
    if reference.empty:
        return EventCounts(0, len(predicted), 0, [])
    diagonal = _frame_diagonal(predicted_instances, reference_instances)
    predicted_lookup = _positions_by_track(predicted_instances)
    reference_lookup = _positions_by_track(reference_instances)
    candidates = []
    for pred_index, prediction in predicted.iterrows():
        pred_position = _position_near(
            predicted_lookup, int(prediction["track_id"]), int(prediction["t"])
        )
        if pred_position is None:
            continue
        for ref_index, reference_row in reference.reset_index(drop=True).iterrows():
            delta = abs(int(prediction["t"]) - int(reference_row["t"]))
            if delta > tolerance:
                continue
            ref_position = _position_near(
                reference_lookup, int(reference_row["track_id"]), int(reference_row["t"])
            )
            if ref_position is None:
                continue
            distance = float(np.linalg.norm(pred_position - ref_position)) / diagonal
            if distance <= distance_tolerance:
                candidates.append((distance, int(pred_index), int(ref_index)))
    candidates.sort()
    used_pred, used_ref, pairs = set(), set(), []
    for distance, pred_index, ref_index in candidates:
        if pred_index in used_pred or ref_index in used_ref:
            continue
        used_pred.add(pred_index)
        used_ref.add(ref_index)
        pairs.append({
            "predicted_t": int(predicted.loc[pred_index, "t"]),
            "reference_t": int(reference.loc[ref_index, "t"]),
            "track_id": int(reference.loc[ref_index, "track_id"]),
            "parent_distance": distance,
        })
    return EventCounts(
        true_positive=len(pairs),
        false_positive=len(predicted) - len(pairs),
        false_negative=len(reference) - len(pairs),
        matched_pairs=pairs,
    )


def _reference_events(sequence_dir: Path, event_type: str) -> pd.DataFrame:
    events_path = Path(sequence_dir) / "events.csv"
    if not events_path.exists():
        raise FileNotFoundError(events_path)
    return read_events(events_path, event_type)


def death_ground_truth_available(sequence_dir: Path) -> bool:
    metadata = json.loads((Path(sequence_dir) / "metadata.json").read_text(encoding="utf-8"))
    return bool(metadata.get("death_ground_truth", False))


def evaluate_event_type(
    predicted: pd.DataFrame,
    sequence_dir: Path,
    event_type: str,
    tolerance: int = 2,
) -> dict:
    """Score one event type against a converted sequence directory."""
    reference = _reference_events(sequence_dir, event_type)
    result = {
        "sequence_id": Path(sequence_dir).name,
        "event_type": event_type,
        "tolerance_frames": int(tolerance),
        "reference_events": int(len(reference)),
        "predicted_events": int(len(predicted)),
    }
    if event_type in {DEATH, "apoptosis", "necrosis"} and not death_ground_truth_available(sequence_dir):
        result.update({
            "status": "not_scored_no_death_ground_truth",
            "precision": float("nan"),
            "recall": float("nan"),
            "f1": float("nan"),
        })
        return result
    counts = match_events(predicted, reference, tolerance)
    result.update(_prf(counts))
    result["status"] = "scored"
    result["matched"] = counts.matched_pairs
    return result


def evaluate_events(
    predicted: pd.DataFrame,
    sequence_dirs: list[Path],
    tolerances: dict[str, int] | None = None,
) -> list[dict]:
    """Evaluate division and death events over several sequences."""
    tolerances = tolerances or {}
    rows = []
    for sequence_dir in sequence_dirs:
        for event_type in (DIVISION, DEATH):
            subset = predicted[predicted["event_type"] == event_type] if not predicted.empty else predicted
            rows.append(evaluate_event_type(
                subset, sequence_dir, event_type,
                tolerances.get(event_type, 2),
            ))
    return rows
