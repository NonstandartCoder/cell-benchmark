"""Segmentation masks -> cells_features.csv for the Noise Fraction axis.

The historical pooled NF numbers were supplied, not computed: the pipeline
"masks -> cells_features.csv" was the missing reproducible half of the
segmentation axis (docs/NEXT_STEPS.md section 2). This module closes it
for 2D label masks (GT and one or more model segmentations):

1. per-label features from ``skimage.measure.regionprops``: ``log_area``,
   ``aspect_ratio`` (major/minor axis), ``circularity`` (4*pi*A/P^2) and
   ``solidity`` — all four recoverable exactly;
2. one-to-one GT<->model mask matching per frame by IoU (greedy
   nearest-first, mirroring the project's matching conventions);
3. rows keyed by ``(dataset, seq, t, L)`` with ``<feature>_<model>`` columns
   that ``noise_fraction.run_noise_fraction`` consumes unchanged;
4. the mandatory companion report (matched n, coverage, median IoU, missing,
   merged, border-contact) alongside every NF run.

``shape_index`` is the one classic feature whose reference definition was not supplied; it lives in the external
own pipeline and was not supplied; the classic NF aggregation in the vendor
code requires all five classic features, so the converter defaults to the
isoperimetric formula ``P / (2*sqrt(pi*A))`` and the provenance report flags
it as an assumption to confirm in the joint pilot. ``shape_index=None``
emits an empty column and disables the ``classic_mean`` row.
"""
from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from skimage.measure import label as sk_label, regionprops

CLASSIC_FEATURES = ("log_area", "aspect_ratio", "circularity", "solidity")
IOU_THRESHOLD = 0.5
MERGED_COVER = 0.5  # fraction of a GT instance covered by a model mask


@dataclass
class FrameMatching:
    matched: dict[int, int] = field(default_factory=dict)   # gt_label -> model_label
    ious: dict[int, float] = field(default_factory=dict)    # gt_label -> IoU
    gt_count: int = 0
    model_count: int = 0
    model_border_rate: float = 0.0
    merged_rate: float = 0.0


def label_mask(mask: np.ndarray) -> np.ndarray:
    """Relabel a raw mask into per-instance labels (binary input -> connected components)."""
    mask = np.asarray(mask)
    if mask.max() > 1:  # already instance-labelled
        return mask.astype(int)
    return sk_label(mask > 0)


def frame_features(mask: np.ndarray, shape_index: str | None = None) -> dict[int, dict[str, float]]:
    """Per-label classic features for one labelled frame."""
    labeled = label_mask(mask)
    height, width = labeled.shape
    features: dict[int, dict[str, float]] = {}
    for region in regionprops(labeled):
        label_id = int(region.label)
        area = float(region.area)
        perimeter = float(region.perimeter or 0.0)
        minor = float(region.axis_minor_length or 0.0)
        major = float(region.axis_major_length or 0.0)
        min_row, min_col, max_row, max_col = region.bbox
        entry = {
            "log_area": float(np.log(area)) if area > 0 else float("nan"),
            "aspect_ratio": (major / minor) if minor > 0 else float("nan"),
            "circularity": (4.0 * np.pi * area / perimeter**2) if perimeter > 0 else float("nan"),
            "solidity": float(region.solidity) if area > 0 else float("nan"),
            "border_contact": bool(min_row == 0 or min_col == 0 or max_row == height or max_col == width),
        }
        if shape_index == "isoperimetric":
            entry["shape_index"] = (perimeter / (2.0 * np.sqrt(np.pi * area))) if area > 0 else float("nan")
        elif shape_index is None:
            entry["shape_index"] = float("nan")
        else:
            raise ValueError(f"Unknown shape-index formula: {shape_index}")
        features[label_id] = entry
    return features


def match_frame(gt_mask: np.ndarray, model_mask: np.ndarray,
                iou_threshold: float = IOU_THRESHOLD) -> FrameMatching:
    """One-to-one GT<->model instance matching by IoU for a single frame."""
    gt = label_mask(gt_mask)
    model = label_mask(model_mask)
    gt_areas = np.bincount(gt.ravel())
    model_areas = np.bincount(model.ravel())
    both = (gt > 0) & (model > 0)
    result = FrameMatching(
        gt_count=int((gt_areas[1:] > 0).sum()),
        model_count=int((model_areas[1:] > 0).sum()),
    )
    overlaps: dict[int, dict[int, int]] = defaultdict(dict)  # model -> gt -> inter
    if both.any():
        pairs = pd.crosstab(gt[both], model[both])
        candidates = []
        for gt_label, row in pairs.iterrows():
            for model_label, intersection in row.items():
                intersection = float(intersection)
                union = gt_areas[gt_label] + model_areas[model_label] - intersection
                iou = intersection / union
                candidates.append((iou, int(gt_label), int(model_label)))
                overlaps[int(model_label)][int(gt_label)] = intersection
        candidates.sort(reverse=True)
        used_gt: set[int] = set()
        used_model: set[int] = set()
        for iou, gt_label, model_label in candidates:
            if iou < iou_threshold or gt_label in used_gt or model_label in used_model:
                continue
            used_gt.add(gt_label)
            used_model.add(model_label)
            result.matched[gt_label] = model_label
            result.ious[gt_label] = float(iou)
    # merged heuristic: one model mask covering >=2 GT instances by >=50% each
    merged = sum(
        1
        for model_label, gt_overlaps in overlaps.items()
        if sum(1 for intersection, gt_area in (
            (inter, gt_areas[gt]) for gt, inter in gt_overlaps.items()
        ) if intersection / gt_area >= MERGED_COVER) >= 2
    )
    result.merged_rate = merged / max(result.model_count, 1)
    border_hits = 0
    for region in regionprops(model):
        min_row, min_col, max_row, max_col = region.bbox
        if min_row == 0 or min_col == 0 or max_row == model.shape[0] or max_col == model.shape[1]:
            border_hits += 1
    result.model_border_rate = border_hits / max(result.model_count, 1)
    return result


def read_mask(path: Path) -> np.ndarray:
    """Load a mask image as integer label array (TIFF/PNG, 16-bit safe)."""
    from skimage import io as skio
    return np.asarray(skio.imread(str(path)))


def mask_files(directory: Path, pattern: str = "*.tif*") -> list[Path]:
    """Frame mask files in deterministic order (filenames carry the frame index)."""
    return sorted(Path(directory).glob(pattern))


def build_cells_features(
    dataset: str,
    sequence: str,
    gt_masks: list[np.ndarray],
    model_masks: dict[str, list[np.ndarray]],
    iou_threshold: float = IOU_THRESHOLD,
    shape_index: str | None = "isoperimetric",
) -> tuple[pd.DataFrame, list[dict]]:
    """Match masks frame by frame and emit (features table, companion report).

    ``model_masks`` must include the ground-truth model (name ``GT``) together
    with the segmentations under test — NF pairs are model-vs-model, and the
    ``_GT`` columns identify the reference. Rows carry ``L`` = GT instance
    label; a model contributes values only for cells it matched.
    """
    feature_rows: list[dict] = []
    companion: list[dict] = []
    model_names = list(model_masks)
    for t, gt_mask in enumerate(gt_masks):
        gt_features = frame_features(gt_mask, shape_index=shape_index)
        matchings = {
            name: match_frame(gt_mask, masks[t], iou_threshold=iou_threshold)
            for name, masks in model_masks.items()
        }
        matched_model_features: dict[str, dict[int, dict[str, float]]] = {}
        for name in model_names:
            model_features = frame_features(model_masks[name][t], shape_index=shape_index)
            matched_model_features[name] = {
                gt_label: model_features[model_label]
                for gt_label, model_label in matchings[name].matched.items()
                if model_label in model_features
            }
        for gt_label in gt_features:
            row: dict = {"dataset": dataset, "seq": sequence, "t": t, "L": gt_label}
            for name in model_names:
                values = matched_model_features[name].get(gt_label)
                for feature in (*CLASSIC_FEATURES, "shape_index"):
                    row[f"{feature}_{name}"] = values[feature] if values else None
            feature_rows.append(row)
        all_ious = [iou for m in matchings.values() for iou in m.ious.values()]
        first = matchings[model_names[0]] if model_names else None
        companion.append({
            "dataset": dataset, "seq": sequence, "t": t,
            "gt_instances": first.gt_count if first else 0,
            "median_iou": float(np.median(all_ious)) if all_ious else float("nan"),
            **{f"matched_{name}": len(matchings[name].matched) for name in model_names},
            **{f"coverage_{name}": len(matchings[name].matched) / max(matchings[name].gt_count, 1)
               for name in model_names},
            **{f"missing_rate_{name}": 1.0 - len(matchings[name].matched) / max(matchings[name].gt_count, 1)
               for name in model_names},
            **{f"merged_rate_{name}": matchings[name].merged_rate for name in model_names},
            **{f"border_rate_{name}": matchings[name].model_border_rate for name in model_names},
        })
    return pd.DataFrame(feature_rows), companion


def run_masks_to_features(
    gt_dir: Path,
    model_dirs: dict[str, Path],
    dataset: str,
    sequence: str,
    output: Path,
    companion_output: Path | None = None,
    provenance_output: Path | None = None,
    iou_threshold: float = IOU_THRESHOLD,
    shape_index: str | None = "isoperimetric",
) -> dict:
    """Load masks from directories, build cells_features.csv and the companion report."""
    gt_files = mask_files(gt_dir)
    if not gt_files:
        raise FileNotFoundError(f"No mask images under {gt_dir}")
    gt_masks = [read_mask(path) for path in gt_files]
    model_masks = {}
    for name, directory in model_dirs.items():
        files = mask_files(directory)
        if len(files) != len(gt_files):
            raise ValueError(f"Model {name}: {len(files)} masks, expected {len(gt_files)} to match GT")
        model_masks[name] = [read_mask(path) for path in files]
    features, companion = build_cells_features(
        dataset, sequence, gt_masks, model_masks,
        iou_threshold=iou_threshold, shape_index=shape_index,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(output, index=False)
    if companion_output is not None:
        companion_output.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(companion).to_csv(companion_output, index=False)
    provenance = {
        "dataset": dataset, "sequence": sequence,
        "frames": len(gt_masks),
        "models": sorted(model_masks),
        "iou_threshold": iou_threshold,
        "shape_index_formula": shape_index,
        "shape_index_status": (
            "assumption (isoperimetric); confirm with the reference definition in the joint pilot"
            if shape_index else "not computed: definition was not supplied"
        ),
        "feature_definitions": {
            "log_area": "ln(instance area in pixels)",
            "aspect_ratio": "axis_major_length / axis_minor_length",
            "circularity": "4*pi*area / perimeter^2",
            "solidity": "area / convex_area (skimage regionprops)",
            "matching": "greedy one-to-one IoU >= {t}".format(t=iou_threshold),
        },
    }
    if provenance_output is not None:
        provenance_output.parent.mkdir(parents=True, exist_ok=True)
        provenance_output.write_text(
            json.dumps(provenance, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return provenance
