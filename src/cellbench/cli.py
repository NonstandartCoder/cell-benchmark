from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml

from .data.ctc import convert_dataset, safe_extract
from .data.download import download_configured
from .pipeline.rollout import DEFAULT_GRAPH_RADIUS, evaluate_calibration_datasets, evaluate_datasets
from .data.validation import validate_processed_dataset


def _yaml(path: str) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def _selected(config: dict, names: list[str] | None) -> list[str]:
    return names or [name for name, item in config["datasets"].items() if item.get("core")]


def _save_rollout(windows, by_horizon, summary, root: Path, prefix: str) -> None:
    root.mkdir(parents=True, exist_ok=True)
    windows.to_csv(root / f"{prefix}_windows.csv", index=False)
    by_horizon.to_csv(root / f"{prefix}_by_horizon.csv", index=False)
    summary.to_csv(root / f"{prefix}_summary.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(prog="cellbench")
    parser.add_argument("--datasets-config", default="configs/datasets.yaml")
    parser.add_argument("--experiment-config", default="configs/experiment.yaml")
    subparsers = parser.add_subparsers(dest="command", required=True)

    download = subparsers.add_parser("download", help="Download official CTC training archives")
    download.add_argument("--datasets", nargs="*")
    download.add_argument("--workers", type=int, default=16)

    convert = subparsers.add_parser("convert", help="Extract and convert downloaded CTC datasets")
    convert.add_argument("--datasets", nargs="*")
    convert.add_argument("--neighbors", type=int, default=6)
    convert.add_argument("--graph-modes", nargs="+", choices=["knn", "radius"], default=["knn", "radius"],
                         help="Edge families written to edges.csv.gz (default: both)")
    convert.add_argument("--radius", type=float, default=DEFAULT_GRAPH_RADIUS,
                         help="Radius in frame-diagonal units for radius edges (default: 0.05)")

    validate = subparsers.add_parser("validate", help="Validate converted canonical datasets")
    validate.add_argument("--datasets", nargs="*")

    train = subparsers.add_parser("train", help="Fit pooled models on training sequences (default: 01)")
    train.add_argument("--datasets", nargs="*")
    train.add_argument("--models", nargs="+", default=None,
                       help="Models to fit (default: the full registry, all 11 methods)")
    train.add_argument("--model-dir", type=Path, default=Path("models/core"))
    train.add_argument("--train-sequences", nargs="+", default=["01"])
    train.add_argument("--steps", type=int, help="Override fixed optimization steps for all neural models")
    train.add_argument("--graph-mode", choices=["knn", "radius", "knn_or_radius"], default=None,
                       help="Adjacency used by neural models during training and inference")
    train.add_argument("--graph-radius", type=float, default=None,
                       help="Radius graph cutoff in frame-diagonal units")

    evaluate = subparsers.add_parser("evaluate", help="Run clean and corruption autoregressive rollouts")
    evaluate.add_argument("--datasets", nargs="*")
    evaluate.add_argument("--models", nargs="+")
    evaluate.add_argument("--model-dir", type=Path, help="Directory containing fitted model subdirectories")
    evaluate.add_argument("--sequences", nargs="+", help="Explicit evaluation sequences, normally 02")
    evaluate.add_argument("--horizons", nargs="+", type=int, help="Override evaluation horizons (for short series)")
    evaluate.add_argument("--output-prefix", default="rollout")
    evaluate.add_argument("--skip-corruption", action="store_true")

    calibrate = subparsers.add_parser("calibrate", help="Ensemble coverage and CRPS for stochastic models")
    calibrate.add_argument("--datasets", nargs="*")
    calibrate.add_argument("--models", nargs="+")
    calibrate.add_argument("--model-dir", type=Path, help="Directory containing fitted model subdirectories")
    calibrate.add_argument("--sequences", nargs="+", help="Evaluation sequences, normally 02")
    calibrate.add_argument("--horizons", nargs="+", type=int, help="Override calibration horizons")
    calibrate.add_argument("--members", type=int, default=8, help="Ensemble size per window")
    calibrate.add_argument("--max-windows", type=int, default=None, help="Override windows per sequence")
    calibrate.add_argument("--output-prefix", default="calibration")

    events_eval = subparsers.add_parser("events-eval", help="Division/death F1 for a predicted events table")
    events_eval.add_argument("--predicted", type=Path, help="Predicted events CSV; omit for a no-event baseline")
    events_eval.add_argument("--processed-root", type=Path, default=None)
    events_eval.add_argument("--datasets", nargs="*")
    events_eval.add_argument("--sequences", nargs="+", help="Score only these sequences")
    events_eval.add_argument("--division-tolerance", type=int, default=2)
    events_eval.add_argument("--death-tolerance", type=int, default=2)
    events_eval.add_argument("--output", type=Path, default=None, help="Write events_summary.csv here")

    events_baseline = subparsers.add_parser(
        "events-baseline",
        help="Fit a branching-process event baseline and score it by position",
    )
    events_baseline.add_argument("--dataset-root", type=Path, default=Path("data/processed/Synthetic-Lineage"),
                                 help="Dataset directory containing metadata.json and sequences")
    events_baseline.add_argument("--train-sequences", nargs="+", default=["01"])
    events_baseline.add_argument("--eval-sequences", nargs="+", default=["02"])
    events_baseline.add_argument("--seed", type=int, default=2026)
    events_baseline.add_argument("--temporal-tolerance", type=int, default=2)
    events_baseline.add_argument("--distance-tolerance", type=float, default=0.005,
                                 help="Frame-diagonal fraction; see scripts/tune_distance_tolerance.py")
    events_baseline.add_argument("--output", type=Path, default=Path("results/events_baseline_summary.csv"))

    synth = subparsers.add_parser("synth-lineage", help="Generate synthetic lineage scenarios with full event ground truth")
    synth.add_argument("--output-root", type=Path, default=Path("data/processed"))
    synth.add_argument("--dataset", default="Synthetic-Lineage")
    synth.add_argument("--sequences", nargs="+", default=["01", "02"])
    synth.add_argument("--frames", type=int, default=64)
    synth.add_argument("--initial-cells", type=int, default=24)
    synth.add_argument("--seed", type=int, default=7)
    synth.add_argument("--division-probability", type=float, default=0.02)
    synth.add_argument("--death-probability", type=float, default=0.01)
    synth.add_argument("--entry-probability", type=float, default=0.01)
    synth.add_argument("--radius", type=float, default=DEFAULT_GRAPH_RADIUS)

    leaderboard = subparsers.add_parser("leaderboard", help="Generate leaderboard.md/.csv from available run results")
    leaderboard.add_argument("--results-dir", type=Path, default=Path("results"))
    leaderboard.add_argument("--config", type=Path, default=Path("configs/leaderboard.yaml"))
    leaderboard.add_argument("--include-proof", action="store_true",
                             help="Include proof-run rows, explicitly labelled (not a ranking)")

    subparsers.add_parser("model-info", help="List executable models and their capabilities")

    seg_features = subparsers.add_parser(
        "segmentation-features",
        help="Build cells_features.csv from GT and model segmentation masks",
    )
    seg_features.add_argument("--gt-dir", type=Path, required=True, help="Directory of GT mask images")
    seg_features.add_argument("--model-dir", nargs="+", required=True,
                              help="Model mask directories as name=path, e.g. A=runs/segA/masks")
    seg_features.add_argument("--dataset", required=True)
    seg_features.add_argument("--sequence", required=True)
    seg_features.add_argument("--output", type=Path, required=True, help="cells_features.csv path")
    seg_features.add_argument("--companion-output", type=Path, default=None,
                              help="Per-frame companion report (n, coverage, IoU, missing/merged/border)")
    seg_features.add_argument("--provenance-output", type=Path, default=None, help="Provenance JSON path")
    seg_features.add_argument("--iou-threshold", type=float, default=0.5)
    seg_features.add_argument("--shape-index", choices=["none", "isoperimetric"], default="isoperimetric",
                              help="The reference shape_index definition was not supplied; the isoperimetric default is a flagged assumption, 'none' disables classic_mean")

    noise = subparsers.add_parser("segmentation-noise", help="Compute the paired segmentation Noise Fraction from matched features")
    noise.add_argument("input", type=Path, help="cells_features.csv")
    noise.add_argument("output", type=Path, help="Output NF CSV")
    noise.add_argument("--min-pairs", type=int, default=15)
    noise.add_argument("--by-sequence", action=argparse.BooleanOptionalAction, default=True)

    noise_report = subparsers.add_parser("segmentation-report", help="Plot and summarise supplied NF results")
    noise_report.add_argument("input", type=Path, help="NF results CSV")
    noise_report.add_argument("--output-dir", type=Path, default=Path("results"))

    metric_info = subparsers.add_parser("metric-definition", help="Print the Noise Fraction machine-readable definition")

    metrics_info = subparsers.add_parser("metrics-definitions", help="Print the machine-readable metric suite registry")

    rank_corr = subparsers.add_parser(
        "rank-correlation",
        help="Spearman correlation between one-step error and rollout AUC across models",
    )
    rank_corr.add_argument("--summaries", nargs="+", type=Path, required=True,
                           help="<prefix>_summary.csv files from cellbench evaluate runs")
    rank_corr.add_argument("--by-horizon", nargs="+", type=Path, required=True,
                           help="Matching <prefix>_by_horizon.csv files")
    rank_corr.add_argument("--corruption", default="clean", help="Corruption label to analyse (default: clean)")
    rank_corr.add_argument("--min-models", type=int, default=4,
                           help="Skip groups with fewer distinct models (rank correlation needs points)")
    rank_corr.add_argument("--output", type=Path, default=Path("results/rank_disconnect.csv"))

    decomposition = subparsers.add_parser(
        "horizon-decomposition",
        help="Decompose rollout degradation by horizon: position, count, topology, directional",
    )
    decomposition.add_argument("--by-horizon", nargs="+", type=Path, required=True,
                               help="<prefix>_by_horizon.csv files from cellbench evaluate runs")
    decomposition.add_argument("--corruption", default="clean", help="Corruption label to analyse (default: clean)")
    decomposition.add_argument("--output", type=Path, default=Path("results/horizon_decomposition_long.csv"))
    decomposition.add_argument("--output-dominant", type=Path,
                               default=Path("results/horizon_decomposition_dominant.csv"))

    args = parser.parse_args()
    dataset_config = _yaml(args.datasets_config)
    experiment = _yaml(args.experiment_config)
    selected = _selected(dataset_config, getattr(args, "datasets", None))
    raw_root = Path(dataset_config["root"])
    processed_root = Path(dataset_config["processed_root"])
    results_root = Path(dataset_config["results_root"])

    if args.command == "metric-definition":
        from .segmentation.noise_fraction import metric_definition
        print(json.dumps(metric_definition(), ensure_ascii=False, indent=2))
        return

    if args.command == "metrics-definitions":
        from .metrics.suite import metric_suite
        print(json.dumps(metric_suite(), ensure_ascii=False, indent=2))
        return

    if args.command == "model-info":
        from .models import available_models, create_model
        info = []
        for name in available_models():
            model = create_model(name)
            info.append({"model": name, "stochastic": model.stochastic, "capabilities": model.capabilities})
        print(json.dumps(info, ensure_ascii=False, indent=2))
        return

    if args.command == "leaderboard":
        from .reporting.leaderboard import generate_leaderboard
        destination = generate_leaderboard(args.results_dir, args.config, args.include_proof)
        print(f"Leaderboard written to {destination}")
        return

    if args.command == "rank-correlation":
        from .pipeline.analysis import load_run_tables, rank_disconnect
        summary, by_horizon = load_run_tables(args.summaries, args.by_horizon)
        result = rank_disconnect(summary, by_horizon, corruption=args.corruption, min_models=args.min_models)
        if result.empty:
            raise ValueError(f"No group has at least {args.min_models} models — run more methods before this analysis")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(args.output, index=False)
        print(result.to_string(index=False))
        return

    if args.command == "horizon-decomposition":
        from .pipeline.analysis import horizon_decomposition, load_run_tables
        _, by_horizon = load_run_tables([], args.by_horizon)
        long, dominant = horizon_decomposition(by_horizon, corruption=args.corruption)
        for destination in (args.output, args.output_dominant):
            destination.parent.mkdir(parents=True, exist_ok=True)
        long.to_csv(args.output, index=False)
        dominant.to_csv(args.output_dominant, index=False)
        print(dominant.to_string(index=False))
        return

    if args.command == "synth-lineage":
        from .data.synthetic import generate_lineage_dataset
        summary = generate_lineage_dataset(
            args.output_root, args.dataset, tuple(args.sequences), args.frames,
            args.initial_cells, seed=args.seed,
            division_probability=args.division_probability,
            death_probability=args.death_probability,
            entry_probability=args.entry_probability,
            radius=args.radius,
        )
        for sequence in summary["sequences"]:
            print(
                f"{args.dataset}/{sequence['sequence_id']}: {sequence['frame_count']} frames, "
                f"{sequence['track_count']} tracks, {sequence['division_link_count']} divisions, "
                f"{sequence['death_event_count']} deaths, {sequence['entry_event_count']} entries"
            )
        return

    if args.command == "train":
        from .pipeline.training import train_models
        settings = experiment.get("training", {})
        if args.steps is not None:
            settings = {**settings}
            for name in ("gnn", "diffusion", "neural_sde", "gns", "egnn", "foundation_big"):
                settings[name] = {**settings.get(name, {}), "steps": args.steps}
        if args.graph_mode is not None or args.graph_radius is not None:
            settings = {**settings}
            for name in ("gnn", "diffusion", "neural_sde", "gns", "egnn", "foundation_big"):
                entry = {**settings.get(name, {})}
                if args.graph_mode is not None:
                    entry["graph_mode"] = args.graph_mode
                if args.graph_radius is not None:
                    entry["graph_radius"] = args.graph_radius
                settings[name] = entry
        model_names = args.models
        if model_names is None:
            from .models import available_models
            model_names = available_models()
        manifest = train_models(
            processed_root, selected, model_names, args.model_dir,
            tuple(args.train_sequences), settings,
        )
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        return

    if args.command == "events-eval":
        from .metrics.events import EVENT_COLUMNS, evaluate_events
        if args.predicted is not None:
            predicted = pd.read_csv(args.predicted)
            missing = set(EVENT_COLUMNS) - set(predicted.columns)
            if missing:
                raise ValueError(f"Predicted events table is missing columns {sorted(missing)}")
        else:
            predicted = pd.DataFrame(columns=EVENT_COLUMNS)
        root = args.processed_root or processed_root
        sequence_dirs = []
        for name in args.datasets or sorted(
            path.name for path in root.iterdir() if path.is_dir() and (path / "metadata.json").exists()
        ):
            dataset_root = Path(root) / name
            for metadata_path in sorted(dataset_root.glob("*/metadata.json")):
                if args.sequences and metadata_path.parent.name not in args.sequences:
                    continue
                sequence_dirs.append(metadata_path.parent)
        if not sequence_dirs:
            raise ValueError("No sequence directories found; convert data or pass --processed-root")
        rows = evaluate_events(predicted, sequence_dirs, {
            "division": args.division_tolerance,
            "death": args.death_tolerance,
        })
        frame = pd.DataFrame([{key: value for key, value in row.items() if key != "matched"} for row in rows])
        print(frame.to_string(index=False))
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            frame.to_csv(args.output, index=False)
            print(f"Events summary written to {args.output}")
        return

    if args.command == "events-baseline":
        from .pipeline.event_models import run_branching_baseline

        params, rows = run_branching_baseline(
            args.dataset_root, args.train_sequences, args.eval_sequences,
            seed=args.seed, tolerance=args.temporal_tolerance,
            distance_tolerance=args.distance_tolerance,
        )
        print("Fitted branching process: " + ", ".join(f"{k}={v:.5f}" for k, v in params.items()))
        frame = pd.DataFrame(rows)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(args.output, index=False)
        print(frame.to_string(index=False))
        print(f"Summary written to {args.output}")
        return

    if args.command == "segmentation-features":
        from .segmentation.mask_features import run_masks_to_features

        model_dirs = {}
        for item in args.model_dir:
            name, _, path = item.partition("=")
            if not name or not path:
                raise SystemExit("--model-dir expects name=path, e.g. --model-dir A=runs/segA/masks")
            model_dirs[name] = Path(path)
        if len(model_dirs) < 2:
            raise SystemExit("At least two model directories (e.g. A and GT) are required for NF pairs")
        provenance = run_masks_to_features(
            args.gt_dir, model_dirs, args.dataset, args.sequence,
            args.output, args.companion_output, args.provenance_output,
            iou_threshold=args.iou_threshold,
            shape_index=(None if args.shape_index == "none" else args.shape_index),
        )
        print(f"cells_features.csv written to {args.output}")
        print(f"shape_index status: {provenance['shape_index_status']}")
        return

    if args.command == "segmentation-noise":
        from .segmentation.noise_fraction import run_noise_fraction
        rows = run_noise_fraction(args.input, args.output, args.min_pairs, args.by_sequence)
        print(f"Noise Fraction: {len(rows)} rows written to {args.output}")
        return

    if args.command == "segmentation-report":
        from .segmentation.report import generate_nf_report
        destination = generate_nf_report(args.input, args.output_dir)
        print(f"Segmentation report written to {destination}")
        return

    if args.command == "download":
        manifest = download_configured(dataset_config, selected, args.workers)
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        return

    if args.command == "convert":
        summaries = []
        for name in selected:
            archive = raw_root / f"{name}.zip"
            if not archive.exists():
                raise FileNotFoundError(f"Run download first: {archive}")
            extracted = safe_extract(archive, raw_root / "extracted")
            summary = convert_dataset(
                extracted, processed_root / name, args.neighbors,
                radius=args.radius, graph_modes=tuple(args.graph_modes),
            )
            summaries.append(summary)
            print(f"{name}: {len(summary['sequences'])} sequences converted")
        return

    if args.command == "validate":
        reports = [validate_processed_dataset(processed_root / name) for name in selected]
        results_root.mkdir(parents=True, exist_ok=True)
        (results_root / "validation.json").write_text(
            json.dumps(reports, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(json.dumps(reports, ensure_ascii=False, indent=2))
        if not all(report["valid"] for report in reports):
            raise SystemExit(1)
        return

    if args.command == "calibrate":
        available = [name for name in selected if (processed_root / name / "metadata.json").exists()]
        if not available:
            raise ValueError("No converted datasets")
        model_names = args.models or experiment["models"]
        model_dirs = {}
        if args.model_dir:
            model_dirs = {name: args.model_dir / name for name in model_names}
            missing = [name for name in model_names if not (model_dirs[name] / "model.json").exists()]
            if missing:
                raise FileNotFoundError(f"Missing fitted model artifacts for {missing} under {args.model_dir}")
        max_windows = args.max_windows or experiment["max_windows_per_sequence"]
        horizons = args.horizons or experiment["horizons"]
        results = evaluate_calibration_datasets(
            processed_root, available, horizons, model_names,
            max_windows, experiment["window_stride"], experiment["seed"],
            members=args.members, model_dirs=model_dirs,
            sequence_selector=set(args.sequences) if args.sequences else None,
        )
        _save_rollout(*results, results_root, args.output_prefix)
        print(results[2].to_string(index=False))
        return

    if args.command == "evaluate":
        available = [name for name in selected if (processed_root / name / "metadata.json").exists()]
        if not available:
            raise ValueError("No converted datasets")
        model_names = args.models or experiment["models"]
        model_dirs = {}
        if args.model_dir:
            model_dirs = {name: args.model_dir / name for name in model_names}
            missing = [name for name in model_names if not (model_dirs[name] / "model.json").exists()]
            if missing:
                raise FileNotFoundError(f"Missing fitted model artifacts for {missing} under {args.model_dir}")
        horizons = args.horizons or experiment["horizons"]
        graph_radius = experiment.get("graph", {}).get("radius", DEFAULT_GRAPH_RADIUS)
        clean = evaluate_datasets(
            processed_root, available, horizons, model_names,
            experiment["max_windows_per_sequence"], experiment["window_stride"], experiment["seed"],
            model_dirs=model_dirs, sequence_selector=set(args.sequences) if args.sequences else None,
            graph_radius=graph_radius,
        )
        _save_rollout(*clean, results_root, args.output_prefix)
        print(clean[2].to_string(index=False))

        if not args.skip_corruption:
            corruption_config = experiment["corruption"]
            corruption_datasets = [name for name in corruption_config["datasets"] if name in available]
            all_results = []
            for sigma in corruption_config["jitter_px"]:
                corruption = {"jitter_px": sigma, "drop_fraction": 0, "label": f"jitter_{sigma}px"}
                all_results.append(evaluate_datasets(
                    processed_root, corruption_datasets, corruption_config["horizons"], ["persistence"],
                    corruption_config["max_windows_per_sequence"], experiment["window_stride"],
                    experiment["seed"], corruption,
                    graph_radius=graph_radius,
                ))
            for fraction in corruption_config["drop_fraction"]:
                corruption = {"jitter_px": 0, "drop_fraction": fraction, "label": f"drop_{fraction}"}
                all_results.append(evaluate_datasets(
                    processed_root, corruption_datasets, corruption_config["horizons"], ["persistence"],
                    corruption_config["max_windows_per_sequence"], experiment["window_stride"],
                    experiment["seed"], corruption,
                    graph_radius=graph_radius,
                ))
            if all_results:
                combined = tuple(pd.concat([result[index] for result in all_results], ignore_index=True) for index in range(3))
                _save_rollout(*combined, results_root, "corruption")

        if args.output_prefix == "rollout" and args.sequences is None:
            from .reporting.report import generate_report
            generate_report(results_root, results_root / "FIRST_RESULTS.md")


if __name__ == "__main__":
    main()
