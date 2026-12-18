from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

EDGE_MODES = {"knn", "radius"}


def _validate_events(events: pd.DataFrame, instances: pd.DataFrame, sequence_name: str, metadata: dict, last_frame: int) -> list[str]:
    errors = []
    known_tracks = set(instances["track_id"].unique())
    death_gt = bool(metadata.get("death_ground_truth", False))
    track_last = instances.groupby("track_id")["t"].max().to_dict()
    track_first = instances.groupby("track_id")["t"].min().to_dict()
    for event in events.itertuples():
        if event.event_type == "division":
            if event.track_id not in known_tracks or event.child_track_id not in known_tracks:
                errors.append(f"{sequence_name}: division references unknown track")
                continue
            if track_first.get(event.child_track_id) != event.t:
                errors.append(f"{sequence_name}: division time differs from child start")
        elif event.event_type in {"death", "apoptosis", "necrosis"}:
            if not death_gt:
                errors.append(f"{sequence_name}: track terminations were incorrectly labelled as death without death ground truth")
                continue
            if event.track_id not in known_tracks:
                errors.append(f"{sequence_name}: death references unknown track")
                continue
            if track_last.get(event.track_id) != event.t:
                errors.append(f"{sequence_name}: death time differs from track's last observed frame")
            if event.t >= last_frame:
                errors.append(f"{sequence_name}: death at the final frame is indistinguishable from a track end")
        elif event.event_type == "entry":
            if event.track_id not in known_tracks:
                errors.append(f"{sequence_name}: entry references unknown track")
            elif track_first.get(event.track_id) != event.t:
                errors.append(f"{sequence_name}: entry time differs from track's first observed frame")
        elif event.event_type == "unknown_termination":
            continue
        else:
            errors.append(f"{sequence_name}: unknown event type '{event.event_type}'")
    return errors


def validate_processed_dataset(dataset_dir: Path) -> dict:
    errors = []
    sequence_summaries = []
    for metadata_path in sorted(dataset_dir.glob("*/metadata.json")):
        sequence_dir = metadata_path.parent
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        frames = pd.read_csv(sequence_dir / "frames.csv")
        instances = pd.read_csv(sequence_dir / "instances.csv.gz")
        events = pd.read_csv(sequence_dir / "events.csv")
        if frames["t"].duplicated().any():
            errors.append(f"{sequence_dir.name}: duplicate frame numbers")
        if instances[["t", "track_id"]].duplicated().any():
            errors.append(f"{sequence_dir.name}: duplicate track/frame instances")
        edges_path = sequence_dir / "edges.csv.gz"
        edge_modes: set[str] = set()
        if edges_path.exists():
            edges = pd.read_csv(edges_path)
            if "edge_mode" in edges.columns:
                edge_modes = set(edges["edge_mode"].dropna().unique())
                invalid = edge_modes - EDGE_MODES
                if invalid:
                    errors.append(f"{sequence_dir.name}: unknown edge modes {sorted(invalid)}")
                if not edge_modes:
                    errors.append(f"{sequence_dir.name}: edges table has an edge_mode column but no modes")
        errors.extend(_validate_events(events, instances, sequence_dir.name, metadata, int(frames["t"].max())))
        divisions = events[events["event_type"] == "division"]
        deaths = events[events["event_type"].isin(["death", "apoptosis", "necrosis"])]
        sequence_summaries.append({
            "sequence_id": sequence_dir.name,
            "frames": len(frames),
            "instances": len(instances),
            "tracks": int(instances["track_id"].nunique()),
            "division_links": len(divisions),
            "death_events": len(deaths),
            "edge_modes": sorted(edge_modes),
        })
    if not sequence_summaries:
        errors.append("No converted sequences")
    return {
        "dataset": dataset_dir.name,
        "valid": not errors,
        "errors": errors,
        "sequences": sequence_summaries,
    }
