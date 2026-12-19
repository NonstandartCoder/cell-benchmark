from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

COLORS = {
    "DIC-C2DH-HeLa": "#236B8E",
    "Fluo-N2DL-HeLa": "#D17A22",
    "PhC-C2DL-PSC": "#668F4D",
    "Fluo-N2DH-SIM+": "#8B5FA8",
    "PhC-C2DH-U373": "#C44E52",
    "Fluo-C2DL-MSC": "#4C9A9A",
}


def _markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "No data."
    columns = list(frame.columns)
    lines = ["| " + " | ".join(columns) + " |", "|" + "|".join(["---"] * len(columns)) + "|"]
    for row in frame.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(lines)


def _summary_display(summary: pd.DataFrame) -> pd.DataFrame:
    display = summary[["dataset", "model", "auc_error", "long_short_growth", "mean_coverage", "mean_count_mae"]].copy()
    display.columns = ["Dataset", "Model", "Error AUC", "Long/short growth", "Coverage", "Cell-count MAE"]
    for column in ["Error AUC", "Long/short growth", "Coverage", "Cell-count MAE"]:
        display[column] = display[column].map(lambda value: f"{value:.4f}")
    return display


def _plot_clean(by_horizon: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 6.5), dpi=150)
    for (dataset, model), group in by_horizon.groupby(["dataset", "model"]):
        group = group.sort_values("horizon")
        ax.plot(
            group["horizon"], group["rmse_normalized"],
            marker="o", linewidth=2, markersize=4,
            color=COLORS.get(dataset, "#555555"),
            linestyle="-" if model == "persistence" else "--",
            label=f"{dataset} · {model}",
        )
    ax.set_title("Baseline rollout error by horizon")
    ax.set_xlabel("Horizon h, frames")
    ax.set_ylabel("Normalized position RMSE")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _plot_corruption(by_horizon: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17, 5), dpi=150)
    maximum_horizon = by_horizon["horizon"].max()
    for dataset, group in by_horizon[by_horizon["horizon"] == maximum_horizon].groupby("dataset"):
        jitter = group[group["corruption"].str.startswith("jitter")].sort_values("jitter_px")
        drop = group[group["corruption"].str.startswith("drop")].sort_values("drop_fraction")
        color = COLORS.get(dataset, "#555555")
        axes[0].plot(jitter["jitter_px"], jitter["rmse_normalized"], marker="o", color=color, label=dataset)
        axes[1].plot(drop["drop_fraction"], drop["rmse_normalized"], marker="o", color=color, label=dataset)
        axes[2].plot(drop["drop_fraction"], drop["coverage"], marker="o", color=color, label=dataset)
    axes[0].set_title(f"Centroid jitter, h={maximum_horizon}")
    axes[0].set_xlabel("σ jitter, pixels")
    axes[1].set_title(f"Object dropout, h={maximum_horizon}")
    axes[1].set_xlabel("Dropped-object fraction")
    axes[2].set_title(f"Track coverage, h={maximum_horizon}")
    axes[2].set_xlabel("Dropped-object fraction")
    axes[0].set_ylabel("Normalized RMSE")
    axes[1].set_ylabel("Normalized RMSE")
    axes[2].set_ylabel("Fraction of matched starting tracks")
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def generate_report(results_root: Path, destination: Path) -> None:
    by_horizon = pd.read_csv(results_root / "rollout_by_horizon.csv")
    summary = pd.read_csv(results_root / "rollout_summary.csv")
    _plot_clean(by_horizon, results_root / "rollout.png")
    summary_display = _summary_display(summary)

    candidate_section = ""
    candidate_path = results_root / "candidate_rollout_summary.csv"
    if candidate_path.exists():
        candidate = pd.read_csv(candidate_path)
        candidate_section = (
            "## MVP-candidate baseline\n\n"
            "Fluo-C2DL-MSC was checked as a tracking-GT source but remains a candidate "
            "until the all-model whole-cell/coverage/border audit. These values are not part of "
            "the core summary above and do not accept the dataset into the segmentation MVP.\n\n"
            + _markdown_table(_summary_display(candidate))
        )
        candidate_horizons_path = results_root / "candidate_rollout_by_horizon.csv"
        if candidate_horizons_path.exists():
            candidate_horizons = sorted(pd.read_csv(candidate_horizons_path)["horizon"].unique())
            if max(candidate_horizons) < 50:
                horizon_text = ", ".join(str(value) for value in candidate_horizons)
                candidate_section += (
                    f"\n\nCandidate horizons: h = {horizon_text}. Both MSC series contain "
                    "48 frames each, so h = 50 is unavailable; the candidate AUC cannot be "
                    "compared directly with the core AUC on h = 1-50."
                )
        candidate_validation_path = results_root / "candidate_validation.json"
        if candidate_validation_path.exists():
            candidate_validation = json.loads(candidate_validation_path.read_text(encoding="utf-8"))
            candidate_sequences = [sequence for dataset in candidate_validation for sequence in dataset["sequences"]]
            candidate_section += (
                f"\n\nConverted sequences: **{len(candidate_sequences)}**; "
                f"frames: **{sum(row['frames'] for row in candidate_sequences)}**; "
                f"instances: **{sum(row['instances'] for row in candidate_sequences)}**; "
                f"tracks: **{sum(row['tracks'] for row in candidate_sequences)}**; "
                f"division links: **{sum(row['division_links'] for row in candidate_sequences)}**."
            )

    comparisons = []
    for dataset, group in summary.groupby("dataset"):
        indexed = group.set_index("model")
        if {"persistence", "constant_velocity"}.issubset(indexed.index):
            persistence = indexed.loc["persistence", "auc_error"]
            velocity = indexed.loc["constant_velocity", "auc_error"]
            winner = "constant_velocity" if velocity < persistence else "persistence"
            comparisons.append(
                f"- **{dataset}:** lower error AUC for `{winner}` "
                f"({min(persistence, velocity):.4f} vs {max(persistence, velocity):.4f})."
            )

    corruption_section = "Corruption test was not run."
    corruption_path = results_root / "corruption_by_horizon.csv"
    if corruption_path.exists():
        corruption = pd.read_csv(corruption_path)
        _plot_corruption(corruption, results_root / "corruption.png")
        corruption_section = "![Corruption tests](corruption.png)\n\nTests were run in pairs on the same starting windows. Under object dropout RMSE is computed only over surviving matches, so its decrease does not mean the model improved: object loss must be read through coverage and count error. This is a pipeline check, not the Noise Fraction metric."

    nf_section = ""
    nf_path = results_root / "nf_historical.csv"
    if nf_path.exists():
        from ..segmentation.report import generate_nf_report
        generate_nf_report(nf_path, results_root)
        nf_section = (
            "## Segmentation-robustness axis: Noise Fraction\n\n"
            "The original Noise Fraction is integrated without changing the formula. "
            "Below are the pooled results supplied by an external collaborator on CTC train, "
            "not values independently reproduced from the original masks. "
            "Full definition and limitations: [NF.md](NF.md).\n\n"
            "![Noise Fraction](nf_historical.png)\n\n"
            "For the whole-cell MVP on U373 all three model pairs are admissible; "
            "on HeLa the main pair is A-B, and pairs with CellSAM remain diagnostics of a different object."
        )

    validation_path = results_root / "validation.json"
    validation_section = ""
    if validation_path.exists():
        validation = json.loads(validation_path.read_text(encoding="utf-8"))
        rows = []
        for dataset in validation:
            for sequence in dataset["sequences"]:
                rows.append({
                    "Dataset": dataset["dataset"], "Seq": sequence["sequence_id"],
                    "Frames": sequence["frames"], "Instances": sequence["instances"],
                    "Tracks": sequence["tracks"], "Division links": sequence["division_links"],
                })
        table = pd.DataFrame(rows)
        totals = table[["Frames", "Instances", "Tracks", "Division links"]].sum()
        fmt = lambda value: f"{int(value):,}".replace(",", " ")
        validation_section = (
            "## Conversion check\n\n"
            f"Total: **{fmt(totals['Frames'])} frames**, "
            f"**{fmt(totals['Instances'])} instances**, "
            f"**{fmt(totals['Tracks'])} tracks**, "
            f"**{fmt(totals['Division links'])} division links**."
            + "\n\n" + _markdown_table(table)
        )

    text = f"""# First results of cell-dynamics-benchmark v0.3

## What already works

The official CTC training archives were downloaded, tracking GT was converted into a single format, lineage references were validated, and two deterministic baseline rollouts were run. `persistence` keeps the last state, `constant_velocity` extrapolates the last observed displacement. Future ground truth is used for evaluation only. This is an **infrastructure check** and the initial baseline result. Separate `model_proof_*` tables exercise all eight executable methods but are not the final ranking.

![Rollout curves](rollout.png)

## Summary metrics

{_markdown_table(summary_display)}

AUC is the area under the normalized-RMSE curve over the available horizons; lower is better. Long/short growth compares the mean error at h ≥ 20 vs h ≤ 5. Coverage is the fraction of starting tracks with a matched reference track at the horizon; the count error is reported separately so that object disappearance is not hidden inside the RMSE of matched cells.

{chr(10).join(comparisons)}

{candidate_section}

## First corruption tests

{corruption_section}

{nf_section}

{validation_section}

## Scope of the result

The current version evaluates only the positions of annotated CTC tracks and the object counts. Masks and real gold tracking truth are not treated as full morphology, and `unknown_termination` is not turned into cell death. Division links were checked structurally, but event F1 for learned models is not computed yet. The Noise Fraction metric is integrated from the original script; its historical pooled values are kept separate from the new rollout results and require coverage/IoU/n when interpreting. Data usage terms: the official [CTC](https://celltrackingchallenge.net/datasets/) page.
"""
    destination.write_text(text, encoding="utf-8")
