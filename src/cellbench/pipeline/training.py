"""Pooled training with explicit sequence-level train/test separation."""
from __future__ import annotations

import json
from pathlib import Path
import time

from ..models import available_models, create_model
from ..models.base import write_json


def training_datasets(processed_root, datasets, train_sequences=("01",)):
    selected = []
    for dataset in datasets:
        root = Path(processed_root) / dataset
        if not root.exists():
            raise FileNotFoundError(root)
        missing = [sequence for sequence in train_sequences if not (root / sequence / "metadata.json").exists()]
        if missing:
            raise ValueError(f"{dataset}: missing training sequences {missing}")
        selected.extend((f"{dataset}/{sequence}", root / sequence) for sequence in train_sequences)
    return selected


def train_models(processed_root, datasets, model_names, output_root, train_sequences=("01",), settings=None):
    settings = settings or {}
    selected = training_datasets(processed_root, datasets, train_sequences)
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "protocol": "pooled_train_01_test_02",
        "train_sequences": list(train_sequences),
        "test_sequences": ["02"],
        "datasets": datasets,
        "models": {},
        "data_leakage_control": "Only listed training sequences are passed to fit; fixed-step training uses no test early stopping.",
    }
    for name in model_names:
        if name not in available_models():
            raise KeyError(name)
        started = time.monotonic()
        model_settings = dict(settings.get(name, {}))
        seed = int(model_settings.pop("seed", settings.get("seed", 42)))
        # graph_mode/graph_radius are constructor options of the neural and
        # per-cell models (local radius in diagonal units), not fit() kwargs;
        # lift them out before the call and record them.
        graph_settings = {
            key: model_settings.pop(key)
            for key in ("graph_mode", "graph_radius")
            if key in model_settings
        }
        # Optional per-model constructor overrides (e.g. pretrained_path).
        constructor_settings = model_settings.pop("constructor", {})
        torch_models = {"gnn", "diffusion", "neural_sde", "mlp_history", "foundation_traj",
                        "gns", "egnn", "foundation_big"}
        model = (create_model(name, seed=seed, **graph_settings, **constructor_settings)
                 if name in torch_models else create_model(name))
        summary = model.fit(selected, seed=seed, **model_settings)
        destination = output_root / name
        model.save(destination)
        write_json(destination / "training_run.json", {
            "model": name, "wall_seconds": time.monotonic() - started,
            "train_sequences": list(train_sequences), "datasets": datasets,
            "settings": {**model_settings, **graph_settings}, "summary": summary,
        })
        manifest["models"][name] = {
            "artifact": str(destination), "capabilities": model.capabilities,
            "stochastic": model.stochastic, "summary": summary,
        }
        write_json(output_root / "manifest.json", manifest)
    return manifest
