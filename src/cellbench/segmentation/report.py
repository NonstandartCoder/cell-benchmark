from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

PAIR_ORDER = ["A vs B", "A vs C", "B vs C", "A vs GT", "B vs GT", "C vs GT"]
DATASET_ORDER = ["PhC-C2DH-U373", "DIC-C2DH-HeLa"]


def _table(frame: pd.DataFrame) -> str:
    columns = list(frame.columns)
    lines = ["| " + " | ".join(columns) + " |", "|" + "|".join(["---"] * len(columns)) + "|"]
    for row in frame.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(map(str, row)) + " |")
    return "\n".join(lines)


def plot_nf(csv_path: Path, output_path: Path) -> pd.DataFrame:
    data = pd.read_csv(csv_path)
    data = data[data["feature"] == "classic_mean"].copy()
    if "scope" in data:
        data = data[data["scope"] == "dataset"].copy()
    if data.empty:
        raise ValueError("No pooled dataset-level classic_mean rows to report")
    data["pair"] = pd.Categorical(data["pair"], PAIR_ORDER, ordered=True)
    datasets = [name for name in DATASET_ORDER if name in set(data["dataset"])]
    datasets += sorted(set(data["dataset"]) - set(datasets))
    fig, axes = plt.subplots(1, len(datasets), figsize=(8 * len(datasets), 5.8), dpi=150, squeeze=False)
    for ax, dataset in zip(axes[0], datasets):
        subset = data[data["dataset"] == dataset].sort_values("pair")
        x = range(len(subset))
        ax.bar(x, subset["systematic"], color="#D17A22", label="systematic")
        ax.bar(x, subset["random"], bottom=subset["systematic"], color="#236B8E", label="random")
        for index, row in enumerate(subset.itertuples()):
            if dataset == "DIC-C2DH-HeLa" and "C" in row.pair:
                ax.bar(index, row.noise, fill=False, edgecolor="#555555", hatch="//", linewidth=0)
            ax.text(index, row.noise + 0.025, f"{row.noise:.3f}", ha="center", fontsize=10, fontweight="bold")
        ax.set_xticks(list(x))
        ax.set_xticklabels([f"{row.pair}\nn={int(row.n)}" for row in subset.itertuples()], fontsize=9)
        ax.set_title(dataset)
        ax.set_ylabel("Noise Fraction (lower is better)")
        ax.set_ylim(0, max(1.25, float(subset["noise"].max()) + 0.18))
        ax.grid(axis="y", alpha=0.25)
    axes[0][0].legend(loc="upper left")
    fig.suptitle("Noise Fraction: classic_mean NF, systematic + random", fontsize=15)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return data


def generate_nf_report(csv_path: Path, output_dir: Path) -> Path:
    data = plot_nf(csv_path, output_dir / "nf_historical.png")
    display = data[["dataset", "pair", "n", "noise", "systematic", "random"]].copy()
    display["n"] = display["n"].astype(int)
    for column in ["noise", "systematic", "random"]:
        display[column] = display[column].map(lambda value: f"{value:.3f}")
    display.columns = ["Dataset", "Pair", "n", "NF", "Systematic", "Random"]
    text = f"""# Segmentation Noise Fraction

## What is integrated

The supplied external `segmentation_noise.py` is vendored unmodified; its SHA-256 is recorded in `results/nf_provenance.json`. NF is computed over matched cell-frames as `mean((x-y)^2) / (2 * (Var(concat(x,y), ddof=0) + 1e-12))`. `systematic = mean(x-y)^2 / D` and `random = Var(x-y, ddof=0) / D` are reported alongside. For `classic_mean`, five features — log area, aspect ratio, circularity, solidity and shape index — are averaged with equal weights. The minimum for a computation is 15 matches. **Lower NF means closer shapes; 0 means exact agreement; the value is not a percentage of noise.**

![Noise Fraction](nf_historical.png)

## Supplied results

{_table(display)}

These are historical collaborator results on CTC train with series 01 and 02 merged; there was no separate validation or official test run, and the checksums of the original archives were not preserved. The numbers are adopted as a supplied baseline, not presented as results independently reproduced from masks. The script itself is verified by the project tests on analytic examples.

## Models and matching diagnostics

- **A:** Cellpose-SAM, Cellpose 4.
- **B:** Cellpose 3.1.1.3, `cyto3`; diameter 65 pixels for U373 and 117 pixels for HeLa.
- **C:** CellSAM `general` v1.2.

Median IoU from the supplied report:

| Dataset | A-B | A-C | B-C |
|---|---:|---:|---:|
| PhC-C2DH-U373 | 0,94 | 0,86 | 0,87 |
| DIC-C2DH-HeLa | 0,91 | 0,36 | 0,37 |

For Cellpose-SAM on U373 a suitable mask was found for 86.5% of TRA markers. These diagnostics are necessary for interpreting NF, but they do not replace the full coverage/missing/merged/border report for every model and pair.

## MVP decision

On **PhC-C2DH-U373** pairs A-B, A-C and B-C are admissible for the whole-cell track: the models mostly segment the same whole cell. On **DIC-C2DH-HeLa** the MVP pair is A-B; pairs with CellSAM are marked `diagnostic_only_different_object` because CellSAM often selects the nucleus instead of the whole cell. The median CellSAM area on HeLa was 36% of Cellpose-SAM per the collaborator report. Synthetic Fluo-N2DH-SIM+ remains a separate nuclear track. BF-C2DL-MuSC and Fluo-C2DL-MSC remain candidates until the all-model audit, not automatically accepted MVP sets.

## Mandatory limitations

NF is conditional on successful mask matching and does not measure completeness by itself. For every new run it is mandatory to report `n`, coverage over all TRA markers, median IoU, missing/merged and border contact. Do not select a dataset by minimal NF alone: a model with many drops can get a deceptively small disagreement on the remaining cells. Merged cell-frames are not independent biological replicates; confirmatory comparisons need a sequence-level bootstrap and a pre-registered split.
"""
    destination = output_dir / "NF.md"
    destination.write_text(text, encoding="utf-8")
    return destination
