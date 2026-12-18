from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage
from scipy.spatial import cKDTree

FRAME_RE = re.compile(r"t(\d+)")
TRAILING_FRAME_RE = re.compile(r"(\d+)$")


def frame_number(path: Path) -> int:
    match = FRAME_RE.search(path.stem) or TRAILING_FRAME_RE.search(path.stem)
    if not match:
        raise ValueError(f"Cannot read frame number from {path.name}")
    return int(match.group(1))


def safe_extract(archive: Path, destination: Path) -> Path:
    """Extract a CTC archive without permitting path traversal."""
    target = destination / archive.stem
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zf:
        root = target.resolve()
        for member in zf.infolist():
            resolved = (target / member.filename).resolve()
            if root != resolved and root not in resolved.parents:
                raise ValueError(f"Unsafe archive member: {member.filename}")
        zf.extractall(target)
    return target


def read_track_file(path: Path) -> pd.DataFrame:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            fields = line.split()
            if not fields:
                continue
            if len(fields) != 4:
                raise ValueError(f"{path}:{line_number}: expected 'L B E P'")
            track_id, start, end, parent = map(int, fields)
            rows.append((track_id, start, end, parent))
    tracks = pd.DataFrame(rows, columns=["track_id", "start", "end", "parent_id"])
    if tracks.empty or tracks["track_id"].duplicated().any():
        raise ValueError(f"Empty or duplicate track records in {path}")
    return tracks


def _mask_instances(mask: np.ndarray) -> list[dict]:
    if mask.ndim != 2:
        raise ValueError(f"Version 0.1 accepts 2D masks, received {mask.shape}")
    labels = np.unique(mask)
    labels = labels[labels != 0]
    if not len(labels):
        return []
    areas = np.bincount(mask.ravel())
    objects = ndimage.find_objects(mask)
    yy, xx = np.indices(mask.shape)
    sums_y = ndimage.sum_labels(yy, mask, labels)
    sums_x = ndimage.sum_labels(xx, mask, labels)
    rows = []
    for index, label in enumerate(labels):
        slices = objects[int(label) - 1]
        if slices is None:
            continue
        y_slice, x_slice = slices
        area = int(areas[label])
        rows.append({
            "track_id": int(label),
            "centroid_y": float(sums_y[index] / area),
            "centroid_x": float(sums_x[index] / area),
            "bbox_y_min": int(y_slice.start),
            "bbox_y_max": int(y_slice.stop - 1),
            "bbox_x_min": int(x_slice.start),
            "bbox_x_max": int(x_slice.stop - 1),
            "mask_area": area,
        })
    return rows


def _frame_edges(
    frame_instances: pd.DataFrame,
    neighbors: int = 6,
    radius_px: float | None = None,
    modes: tuple[str, ...] = ("knn",),
) -> list[dict]:
    """Per-frame cell edges in the requested adjacency modes.

    ``knn`` edges connect each cell to its ``neighbors`` nearest cells;
    ``radius`` edges connect every pair closer than ``radius_px`` pixels.
    The ``edge_mode`` column keeps both families distinguishable so a single
    edges table can serve graph statistics and radius-based models at once.
    """
    if len(frame_instances) < 2:
        return []
    ids = frame_instances["track_id"].to_numpy(dtype=int)
    points = frame_instances[["centroid_y", "centroid_x"]].to_numpy(dtype=float)
    tree = cKDTree(points)
    rows: dict[tuple[int, int, str], float] = {}
    if "knn" in modes:
        k = min(neighbors + 1, len(points))
        distances, indices = tree.query(points, k=k)
        for source in range(len(points)):
            for position in range(1, k):
                target = int(indices[source, position])
                a, b = sorted((int(ids[source]), int(ids[target])))
                rows[(a, b, "knn")] = float(distances[source, position])
    if "radius" in modes:
        if radius_px is None or radius_px <= 0:
            raise ValueError("Radius edges require a positive radius_px")
        for i, j in tree.query_pairs(radius_px, output_type="ndarray"):
            a, b = sorted((int(ids[i]), int(ids[j])))
            rows[(a, b, "radius")] = float(np.linalg.norm(points[i] - points[j]))
    return [
        {"source_track_id": a, "target_track_id": b, "distance": distance, "edge_mode": mode}
        for (a, b, mode), distance in sorted(rows.items())
    ]


def convert_dataset(
    dataset_dir: Path,
    output_dir: Path,
    neighbors: int = 6,
    radius: float = 0.05,
    graph_modes: tuple[str, ...] = ("knn", "radius"),
) -> dict:
    """Convert one extracted CTC training dataset to CSV/JSON canonical form.

    Tracking masks define trajectory identity. Their area/bbox must not be treated
    as dense morphology for real CTC gold tracking truth. The frame graph is
    emitted in every mode of ``graph_modes``; ``radius`` is expressed in units of
    the frame diagonal and converted to pixels per dataset.
    """
    dataset_name = dataset_dir.name
    output_dir.mkdir(parents=True, exist_ok=True)
    sequence_dirs = sorted(
        path for path in dataset_dir.iterdir()
        if path.is_dir() and path.name.isdigit() and (dataset_dir / f"{path.name}_GT").exists()
    )
    if not sequence_dirs:
        children = [path for path in dataset_dir.iterdir() if path.is_dir()]
        if len(children) == 1:
            dataset_dir = children[0]
            sequence_dirs = sorted(
                path for path in dataset_dir.iterdir()
                if path.is_dir() and path.name.isdigit() and (dataset_dir / f"{path.name}_GT").exists()
            )
    if not sequence_dirs:
        raise ValueError(f"No CTC training sequences found in {dataset_dir}")

    dataset_summary = {
        "dataset": dataset_name,
        "format_version": "0.1",
        "source_type": "synthetic_absolute" if "SIM" in dataset_name else "real_gold_tracking",
        "death_ground_truth": False,
        "sequences": [],
    }

    for sequence_dir in sequence_dirs:
        sequence_id = sequence_dir.name
        tracking_dir = dataset_dir / f"{sequence_id}_GT" / "TRA"
        segmentation_dir = dataset_dir / f"{sequence_id}_GT" / "SEG"
        track_file = tracking_dir / "man_track.txt"
        if not track_file.exists():
            continue
        tracks = read_track_file(track_file).set_index("track_id")
        image_files = {frame_number(p): p for p in sequence_dir.glob("*.tif*")}
        tracking_files = {frame_number(p): p for p in tracking_dir.glob("man_track*.tif*")}
        segmentation_files = {frame_number(p): p for p in segmentation_dir.glob("man_seg*.tif*")}
        if not image_files or not tracking_files:
            raise ValueError(f"Missing images or tracking masks in {sequence_dir}")

        first_image = tifffile.imread(image_files[min(image_files)])
        image_shape = tuple(map(int, first_image.shape))
        if len(image_shape) != 2:
            raise ValueError(f"Version 0.1 accepts 2D images, received {image_shape}")
        diagonal = float(np.hypot(*image_shape))
        radius_px = float(radius) * diagonal
        graph_config = {
            "neighbors": int(neighbors),
            "radius_normalized": float(radius),
            "radius_px": radius_px,
            "modes": list(graph_modes),
        }

        frames, instances, edges = [], [], []
        for t in sorted(tracking_files):
            mask_path = tracking_files[t]
            mask = tifffile.imread(mask_path)
            if mask.shape != image_shape:
                raise ValueError(f"Image/mask shape mismatch at {sequence_id}/t{t:03d}")
            rows = _mask_instances(mask)
            for row in rows:
                track_id = row["track_id"]
                if track_id not in tracks.index:
                    raise ValueError(f"Track {track_id} is absent from {track_file}")
                row.update({
                    "sequence_id": sequence_id,
                    "t": int(t),
                    "parent_id": int(tracks.loc[track_id, "parent_id"]),
                    "annotation_type": dataset_summary["source_type"],
                    "is_annotated": True,
                })
                instances.append(row)
            frame_df = pd.DataFrame(rows)
            for edge in _frame_edges(frame_df, neighbors, radius_px, tuple(graph_modes)):
                edge.update({"sequence_id": sequence_id, "t": int(t)})
                edges.append(edge)

        for t, image_path in sorted(image_files.items()):
            frames.append({
                "sequence_id": sequence_id,
                "t": int(t),
                "image_path": str(image_path.resolve()),
                "archive_image": f"{sequence_id}/{image_path.name}",
                "tracking_mask_path": str(tracking_files[t].resolve()) if t in tracking_files else None,
                "segmentation_mask_path": str(segmentation_files[t].resolve()) if t in segmentation_files else None,
                "has_tracking_gt": t in tracking_files,
                "has_segmentation_gt": t in segmentation_files,
                "height": image_shape[0],
                "width": image_shape[1],
            })

        events = []
        for track_id, row in tracks.iterrows():
            if int(row["parent_id"]) > 0:
                events.append({
                    "sequence_id": sequence_id,
                    "event_type": "division",
                    "t": int(row["start"]),
                    "track_id": int(row["parent_id"]),
                    "child_track_id": int(track_id),
                    "evidence": "CTC man_track parent link",
                })
            if int(row["end"]) < max(image_files):
                events.append({
                    "sequence_id": sequence_id,
                    "event_type": "unknown_termination",
                    "t": int(row["end"]),
                    "track_id": int(track_id),
                    "child_track_id": 0,
                    "evidence": "track end is not death ground truth",
                })

        sequence_out = output_dir / sequence_id
        sequence_out.mkdir(exist_ok=True)
        pd.DataFrame(frames).to_csv(sequence_out / "frames.csv", index=False)
        pd.DataFrame(instances).to_csv(sequence_out / "instances.csv.gz", index=False, compression="gzip")
        edge_columns = ["sequence_id", "t", "source_track_id", "target_track_id", "distance", "edge_mode"]
        event_columns = ["sequence_id", "event_type", "t", "track_id", "child_track_id", "evidence"]
        pd.DataFrame(edges, columns=edge_columns).to_csv(sequence_out / "edges.csv.gz", index=False, compression="gzip")
        pd.DataFrame(events, columns=event_columns).to_csv(sequence_out / "events.csv", index=False)
        metadata = {
            "dataset": dataset_name,
            "sequence_id": sequence_id,
            "image_shape": image_shape,
            "frame_count": len(frames),
            "annotated_frame_count": len(tracking_files),
            "segmentation_frame_count": len(segmentation_files),
            "instance_count": len(instances),
            "track_count": int(len(tracks)),
            "division_link_count": int(sum(event["event_type"] == "division" for event in events)),
            "annotation_type": dataset_summary["source_type"],
            "death_ground_truth": False,
            "graph": graph_config,
        }
        (sequence_out / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        dataset_summary["sequences"].append(metadata)

    if not dataset_summary["sequences"]:
        raise ValueError(f"No convertible sequences in {dataset_dir}")
    (output_dir / "metadata.json").write_text(
        json.dumps(dataset_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return dataset_summary
