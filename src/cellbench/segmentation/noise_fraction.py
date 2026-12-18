from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

from ..vendor.segmentation_noise import (
    OUTPUT_COLUMNS,
    read_features,
    score_group,
)

METRIC_NAME = "noise_fraction_classic_mean"
HIGHER_IS_BETTER = False
MIN_PAIRS = 15
EPSILON = 1e-12
CLASSIC_FEATURES = ("log_area", "aspect_ratio", "circularity", "solidity", "shape_index")


def metric_definition() -> dict:
    """Machine-readable definition recovered from the supplied external report and code."""
    return {
        "name": METRIC_NAME,
        "direction": "lower_is_better",
        "range": [0, 2],
        "identity_value": 0,
        "percentage_interpretation": False,
        "variance_ddof": 0,
        "epsilon": EPSILON,
        "min_pairs": MIN_PAIRS,
        "classic_features": list(CLASSIC_FEATURES),
        "classic_aggregation": "unweighted mean of five per-feature NF values",
        "n_aggregation": "mean of the five per-feature matched counts",
        "formula": {
            "delta": "x_i - y_i",
            "scale": "2 * (population_variance(concat(x, y)) + 1e-12)",
            "noise": "mean(delta^2) / scale",
            "systematic": "mean(delta)^2 / scale",
            "random": "population_variance(delta) / scale",
        },
        "required_companion_reports": [
            "matched cell-frame count n",
            "coverage over all TRA markers",
            "median IoU",
            "missing and merged mask rates",
            "border-contact rate",
        ],
        "source": "supplied external segmentation report and unmodified segmentation_noise.py",
    }


def run_noise_fraction(
    input_path: Path,
    output_path: Path,
    min_pairs: int = MIN_PAIRS,
    by_sequence: bool = True,
) -> list[dict]:
    """Run the supplied reference implementation without changing its formula.

    Input rows are identified by (dataset, seq, t, L). Model suffixes are inferred
    from columns such as log_area_A, log_area_B and log_area_GT. Empty/non-finite
    feature values are excluded only from the corresponding feature/pair.
    """
    if min_pairs < 1:
        raise ValueError("min_pairs must be positive")
    if input_path.resolve() == output_path.resolve():
        raise ValueError("Input and output must be different files")
    datasets, models = read_features(input_path)
    results = []
    for dataset, rows in sorted(datasets.items()):
        results.extend(score_group([values for _, values in rows], models, min_pairs, dataset))
        if by_sequence:
            sequences = defaultdict(list)
            for seq, values in rows:
                sequences[seq].append(values)
            for seq, values in sorted(sequences.items()):
                results.extend(score_group(values, models, min_pairs, dataset, seq))
    if not results:
        raise ValueError("No feature pairs meet the minimum matched cell-frame count")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(results)
    return results
