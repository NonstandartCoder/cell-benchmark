"""Compute pairwise segmentation disagreement from a matched cells_features.csv.

Python 3.10+, standard library only. One input row per (dataset, seq, t, L).
The model suffixes are inferred from columns such as log_area_A and log_area_GT.
The expected input is the CSV from section 7 of notebook48a4c8c67a.ipynb.
This script starts after segmentation, matching against TRA, and feature extraction.

Example:
    python3 segmentation_noise.py cells_features.csv noise_fraction.csv --by-sequence

The dataset rows pool both sequences and reproduce the notebook's aggregation.
Optional sequence rows use the same formula on each sequence independently.
An empty or non-finite value excludes that cell-frame from the feature's pair.
The classic_mean row is the unweighted average of the five classic features.
Its n is their mean n; per-feature n is the number of matched cell-frames.
"""

import argparse
import csv
from collections import defaultdict
from itertools import combinations
from math import isfinite
from pathlib import Path
from statistics import fmean, pvariance


KEY_COLUMNS = ("dataset", "seq", "t", "L")
CLASSIC = ("log_area", "aspect_ratio", "circularity", "solidity", "shape_index")
FEATURES = CLASSIC + tuple(f"H{k}" for k in range(2, 11))
SCORES = ("noise", "systematic", "random")
OUTPUT_COLUMNS = ("scope", "dataset", "seq", "pair", "feature", "n", *SCORES)
EPSILON = 1e-12


def noise_components(x, y):
    """Return total, mean-offset, and residual disagreement for paired lists."""
    delta = [a - b for a, b in zip(x, y, strict=True)]
    scale = 2 * (pvariance(x + y) + EPSILON)
    return {
        "noise": fmean(d * d for d in delta) / scale,
        "systematic": fmean(delta) ** 2 / scale,
        "random": pvariance(delta) / scale,
    }


def read_features(path):
    datasets = defaultdict(list)
    seen = set()
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        fields = set(reader.fieldnames or ())
        if missing := set(KEY_COLUMNS) - fields:
            raise ValueError(f"Missing ID columns: {', '.join(sorted(missing))}")
        models = sorted(
            {field.removeprefix("log_area_") for field in fields if field.startswith("log_area_")},
            key=lambda model: (model == "GT", model),
        )
        if len(models) < 2:
            raise ValueError("Expected at least two log_area columns with model suffixes")
        feature_columns = {
            f"{feature}_{model}" for feature in FEATURES for model in models
        } & fields
        for line, source in enumerate(reader, 2):
            key = tuple((source[column] or "").strip() for column in KEY_COLUMNS)
            if not all(key):
                raise ValueError(f"Line {line}: empty cell-frame identifier")
            if key in seen:
                raise ValueError(f"Line {line}: duplicate cell-frame identifier {key}")
            seen.add(key)
            values = {}
            for column in feature_columns:
                raw = (source[column] or "").strip()
                if raw:
                    try:
                        value = float(raw)
                    except ValueError as error:
                        raise ValueError(f"Line {line}, {column}: expected a number") from error
                    if isfinite(value):
                        values[column] = value
            dataset, seq, _, _ = key
            datasets[dataset].append((seq, values))
    return datasets, models


def score_group(rows, models, min_pairs, dataset, seq=""):
    group = {"scope": "sequence" if seq else "dataset", "dataset": dataset, "seq": seq}
    for a, b in combinations(models, 2):
        pair_rows = [
            row for row in rows if f"log_area_{a}" in row and f"log_area_{b}" in row
        ]
        if len(pair_rows) < min_pairs:
            continue
        prefix = {**group, "pair": f"{a} vs {b}"}
        classic_rows = []
        for feature in FEATURES:
            col_a, col_b = f"{feature}_{a}", f"{feature}_{b}"
            pairs = [(row[col_a], row[col_b]) for row in pair_rows if col_a in row and col_b in row]
            if len(pairs) < min_pairs:
                continue
            x, y = map(list, zip(*pairs))
            result = {
                **prefix,
                "feature": feature,
                "n": len(pairs),
                **noise_components(x, y),
            }
            yield result
            if feature in CLASSIC:
                classic_rows.append(result)
        if len(classic_rows) == len(CLASSIC):
            yield {
                **prefix,
                "feature": "classic_mean",
                **{field: fmean(row[field] for row in classic_rows) for field in ("n", *SCORES)},
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("input", type=Path, help="Matched cells_features.csv")
    parser.add_argument("output", type=Path, help="Output CSV")
    parser.add_argument("--min-pairs", type=int, default=15, help="Minimum matched cell-frames (default: 15)")
    parser.add_argument("--by-sequence", action="store_true", help="Include sequence rows alongside pooled dataset rows")
    args = parser.parse_args()
    if args.min_pairs < 1:
        parser.error("--min-pairs must be positive")
    if args.input.resolve() == args.output.resolve():
        parser.error("Input and output must be different files")

    try:
        datasets, models = read_features(args.input)
        results = []
        for dataset, rows in sorted(datasets.items()):
            results.extend(score_group([values for _, values in rows], models, args.min_pairs, dataset))
            if args.by_sequence:
                sequences = defaultdict(list)
                for seq, values in rows:
                    sequences[seq].append(values)
                for seq, values in sorted(sequences.items()):
                    results.extend(score_group(values, models, args.min_pairs, dataset, seq))
        if not results:
            raise ValueError("No feature pairs meet the minimum matched cell-frame count")
        with args.output.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=OUTPUT_COLUMNS)
            writer.writeheader()
            writer.writerows(results)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
