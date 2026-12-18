"""
Synthetic lineage scenarios with complete birth/division/death ground truth.

CTC tracking data has no death labels: a track that ends may have left the
field, been lost by the tracker or actually died. Event metrics for death
therefore need a source whose terminations *are* deaths by construction. This
generator produces scenarios in the same canonical five-table format as the
CTC conversion, with a persistent-random-walk cell population in which
divisions, deaths and entries are simulated events with exact times, so
division/death F1 and the distributional metrics can be exercised end to end
without touching real data.

The morphology fields (bbox, mask_area) are nominal constants, not biology:
the scenarios are position/lineage ground truth only. PhysiCell-exported
scenarios remain the planned physical reference; this generator covers the
protocol gap until then.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .ctc import _frame_edges

DEFAULT_IMAGE_SHAPE = (768, 1024)
NOMINAL_RADIUS_PX = 5


def _reflect(value: float, velocity: float, low: float, high: float) -> tuple[float, float]:
    """Clamp a coordinate into [low, high] and reflect the velocity on hit."""
    if value < low:
        return low, abs(velocity)
    if value > high:
        return high, -abs(velocity)
    return value, velocity


class _Population:
    """Persistent-random-walk cells with division, death and entry events."""

    def __init__(self, rng: np.random.Generator, image_shape: tuple[int, int], velocity_sigma: float, persistence: float):
        self.rng = rng
        self.height, self.width = image_shape
        self.velocity_sigma = float(velocity_sigma)
        self.persistence = float(persistence)
        self.cells: dict[int, dict] = {}
        self.next_id = 1

    def spawn(self, position: np.ndarray, velocity: np.ndarray | None = None) -> int:
        track_id = self.next_id
        self.next_id += 1
        if velocity is None:
            angle = self.rng.uniform(0, 2 * np.pi)
            speed = abs(self.rng.normal(0, self.velocity_sigma)) + self.velocity_sigma * 0.2
            velocity = np.array([np.sin(angle), np.cos(angle)]) * speed
        margin = NOMINAL_RADIUS_PX
        position = np.clip(position, margin, [self.height - 1 - margin, self.width - 1 - margin])
        self.cells[track_id] = {
            "position": np.asarray(position, dtype=float),
            "velocity": np.asarray(velocity, dtype=float),
        }
        return track_id

    def step(self) -> None:
        """Advance every cell one frame with a persistent random walk."""
        for cell in self.cells.values():
            innovation = self.rng.normal(0, self.velocity_sigma * np.sqrt(max(0.0, 1.0 - self.persistence ** 2)), 2)
            cell["velocity"] = self.persistence * cell["velocity"] + innovation
            y, x = cell["position"] + cell["velocity"]
            y, vy = _reflect(y, cell["velocity"][0], NOMINAL_RADIUS_PX, self.height - 1 - NOMINAL_RADIUS_PX)
            x, vx = _reflect(x, cell["velocity"][1], NOMINAL_RADIUS_PX, self.width - 1 - NOMINAL_RADIUS_PX)
            cell["position"] = np.array([y, x])
            cell["velocity"] = np.array([vy, vx])


def generate_lineage_sequence(
    sequence_id: str,
    output_dir: Path,
    frames: int,
    initial_cells: int,
    image_shape: tuple[int, int],
    seed,
    division_probability: float,
    death_probability: float,
    entry_probability: float,
    velocity_sigma: float,
    persistence: float,
    max_cells: int,
    neighbors: int,
    radius: float,
) -> dict:
    rng = np.random.default_rng(seed)
    population = _Population(rng, image_shape, velocity_sigma, persistence)
    for _ in range(initial_cells):
        population.spawn(
            np.array([
                rng.uniform(0, image_shape[0]),
                rng.uniform(0, image_shape[1]),
            ])
        )

    instances: list[dict] = []
    events: list[dict] = []
    diagonal = float(np.hypot(*image_shape))
    radius_px = float(radius) * diagonal

    def record(time: int) -> None:
        for track_id, cell in sorted(population.cells.items()):
            y, x = cell["position"]
            instances.append({
                "sequence_id": sequence_id,
                "t": int(time),
                "track_id": int(track_id),
                "centroid_y": float(y),
                "centroid_x": float(x),
                "bbox_y_min": int(round(y)) - NOMINAL_RADIUS_PX,
                "bbox_y_max": int(round(y)) + NOMINAL_RADIUS_PX,
                "bbox_x_min": int(round(x)) - NOMINAL_RADIUS_PX,
                "bbox_x_max": int(round(x)) + NOMINAL_RADIUS_PX,
                "mask_area": (2 * NOMINAL_RADIUS_PX + 1) ** 2,
                "parent_id": 0,
                "annotation_type": "synthetic_lineage",
                "is_annotated": True,
            })

    for t in range(frames):
        population.step()
        record(t)

        if t == frames - 1:
            break

        # Decide terminations and arrivals for the transition t -> t + 1.
        dying = [
            track_id for track_id in population.cells
            if rng.random() < death_probability
        ]
        dividing = [
            track_id for track_id in population.cells
            if track_id not in dying and rng.random() < division_probability
            and len(population.cells) + 1 < max_cells
        ]
        arrivals = int(rng.random() < entry_probability and len(population.cells) + len(dividing) < max_cells)

        for track_id in dying:
            events.append({
                "sequence_id": sequence_id, "event_type": "death", "t": int(t),
                "track_id": int(track_id), "child_track_id": 0,
                "evidence": "synthetic_lineage_ground_truth",
            })
            del population.cells[track_id]
        for track_id in dividing:
            parent = population.cells.pop(track_id)
            separation = rng.uniform(1.5 * NOMINAL_RADIUS_PX, 3.0 * NOMINAL_RADIUS_PX)
            direction = rng.normal(size=2)
            direction /= np.linalg.norm(direction) + 1e-9
            first = population.spawn(parent["position"] + separation * direction, parent["velocity"].copy())
            second = population.spawn(parent["position"] - separation * direction, parent["velocity"].copy())
            for child in (first, second):
                events.append({
                    "sequence_id": sequence_id, "event_type": "division", "t": int(t + 1),
                    "track_id": int(track_id), "child_track_id": int(child),
                    "evidence": "synthetic_lineage_division",
                })
        for _ in range(arrivals):
            entry_id = population.spawn(np.array([
                rng.uniform(0, image_shape[0]), rng.uniform(0, image_shape[1])
            ]))
            events.append({
                "sequence_id": sequence_id, "event_type": "entry", "t": int(t + 1),
                "track_id": int(entry_id), "child_track_id": 0,
                "evidence": "synthetic_lineage_entry",
            })

    edges: list[dict] = []
    instances_df = pd.DataFrame(
        instances, columns=["sequence_id", "t", "track_id", "centroid_y", "centroid_x",
                            "bbox_y_min", "bbox_y_max", "bbox_x_min", "bbox_x_max",
                            "mask_area", "parent_id", "annotation_type", "is_annotated"]
    )
    for t, frame in instances_df.groupby("t"):
        for edge in _frame_edges(frame, neighbors, radius_px, ("knn", "radius")):
            edge.update({"sequence_id": sequence_id, "t": int(t)})
            edges.append(edge)

    # Children's parent_id: divisions emit one link per child track.
    parent_of = {
        int(event["child_track_id"]): int(event["track_id"])
        for event in events if event["event_type"] == "division"
    }
    instances_df["parent_id"] = instances_df["track_id"].map(parent_of).fillna(0).astype(int)

    sequence_dir = Path(output_dir)
    sequence_dir.mkdir(parents=True, exist_ok=True)
    frames_rows = [{
        "sequence_id": sequence_id, "t": int(t),
        "image_path": None, "archive_image": None,
        "tracking_mask_path": None, "segmentation_mask_path": None,
        "has_tracking_gt": True, "has_segmentation_gt": False,
        "height": image_shape[0], "width": image_shape[1],
    } for t in range(frames)]
    event_columns = ["sequence_id", "event_type", "t", "track_id", "child_track_id", "evidence"]
    edge_columns = ["sequence_id", "t", "source_track_id", "target_track_id", "distance", "edge_mode"]
    pd.DataFrame(frames_rows).to_csv(sequence_dir / "frames.csv", index=False)
    instances_df.to_csv(sequence_dir / "instances.csv.gz", index=False, compression="gzip")
    pd.DataFrame(edges, columns=edge_columns).to_csv(sequence_dir / "edges.csv.gz", index=False, compression="gzip")
    pd.DataFrame(events, columns=event_columns).to_csv(sequence_dir / "events.csv", index=False)

    metadata = {
        "dataset": Path(output_dir).parent.name,
        "sequence_id": sequence_id,
        "image_shape": list(image_shape),
        "frame_count": int(frames),
        "annotated_frame_count": int(frames),
        "segmentation_frame_count": 0,
        "instance_count": int(len(instances_df)),
        "track_count": int(instances_df["track_id"].nunique()),
        "division_link_count": int(sum(event["event_type"] == "division" for event in events)),
        "death_event_count": int(sum(event["event_type"] == "death" for event in events)),
        "entry_event_count": int(sum(event["event_type"] == "entry" for event in events)),
        "annotation_type": "synthetic_lineage",
        "death_ground_truth": True,
        "graph": {"neighbors": int(neighbors), "radius_normalized": float(radius), "radius_px": radius_px, "modes": ["knn", "radius"]},
    }
    (sequence_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return metadata


def generate_lineage_dataset(
    output_root: Path,
    dataset_name: str = "Synthetic-Lineage",
    sequences: tuple[str, ...] = ("01", "02"),
    frames: int = 64,
    initial_cells: int = 24,
    image_shape: tuple[int, int] = DEFAULT_IMAGE_SHAPE,
    seed: int = 7,
    division_probability: float = 0.02,
    death_probability: float = 0.01,
    entry_probability: float = 0.01,
    velocity_sigma: float = 2.0,
    persistence: float = 0.85,
    max_cells: int = 160,
    neighbors: int = 6,
    radius: float = 0.05,
) -> dict:
    """Generate a whole synthetic lineage dataset in the canonical format."""
    dataset_dir = Path(output_root) / dataset_name
    generator_settings = {
        "frames": int(frames), "initial_cells": int(initial_cells),
        "image_shape": list(image_shape), "seed": int(seed),
        "division_probability": float(division_probability),
        "death_probability": float(death_probability),
        "entry_probability": float(entry_probability),
        "velocity_sigma_px": float(velocity_sigma),
        "velocity_persistence": float(persistence),
        "max_cells": int(max_cells),
        "nominal_radius_px": int(NOMINAL_RADIUS_PX),
    }
    summaries = []
    for index, sequence_id in enumerate(sequences):
        summaries.append(generate_lineage_sequence(
            sequence_id, dataset_dir / sequence_id, frames, initial_cells,
            image_shape, [seed, index], division_probability, death_probability,
            entry_probability, velocity_sigma, persistence, max_cells,
            neighbors, radius,
        ))
    dataset_summary = {
        "dataset": dataset_name,
        "format_version": "0.1",
        "source_type": "synthetic_lineage",
        "death_ground_truth": True,
        "generator": generator_settings,
        "sequences": summaries,
    }
    (dataset_dir / "metadata.json").write_text(
        json.dumps(dataset_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return dataset_summary
