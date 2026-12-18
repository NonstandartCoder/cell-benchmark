"""Foundation-tier trajectory transformer with optional pretrained backbone.

The architecture is deliberately the standard foundation-model shape: a plain
transformer encoder over per-cell tokens (position, velocity, local-density
scalars) with a pooled population context. No graph edges are constructed; the
attention itself decides which cells interact. ``pretrained_path`` accepts a
backbone checkpoint produced by ``save`` on any corpus; without it the model
fine-tunes from a seeded random init and the manifest records
``pretrained_backbone: false`` so ranking rows can be labelled honestly.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .base import DynamicsModel, iter_transitions, read_json, write_json
from .tabular import local_features

TOKEN_FEATURES = ["x", "y", "vx", "vy", "nearest_neighbor_distance", "neighbors_within_radius"]


class FoundationTrajectoryModel(DynamicsModel):
    """Transformer-encoder dynamics model; fine-tunes an optional backbone."""

    name = "foundation_traj"
    stochastic = False
    hidden_dim = 48
    layers = 2
    heads = 2

    def __init__(self, hidden_dim=48, layers=2, heads=2, local_radius=0.05, seed=0,
                 training=None, pretrained_path=None, graph_mode="knn", graph_radius=0.05):
        from .neural import _require_torch

        _require_torch()
        import torch
        from torch import nn

        self.hidden_dim = int(hidden_dim)
        self.layers = int(layers)
        self.heads = int(heads)
        self.local_radius = float(graph_radius if graph_radius is not None else local_radius)
        self.seed = int(seed)
        self.training_summary = training or {}
        self.pretrained_path = str(pretrained_path) if pretrained_path else None
        torch.manual_seed(self.seed)
        self.network = nn.ModuleDict({
            "input": nn.Linear(len(TOKEN_FEATURES), self.hidden_dim),
            "encoder": nn.TransformerEncoder(
                nn.TransformerEncoderLayer(
                    d_model=self.hidden_dim, nhead=self.heads,
                    dim_feedforward=2 * self.hidden_dim, batch_first=True, dropout=0.0,
                ),
                num_layers=self.layers,
            ),
            "context": nn.Linear(self.hidden_dim, self.hidden_dim),
            "output": nn.Sequential(nn.SiLU(), nn.Linear(self.hidden_dim, 2)),
        })

    def parameters_dict(self):
        return {
            "hidden_dim": self.hidden_dim, "layers": self.layers, "heads": self.heads,
            "local_radius": self.local_radius, "seed": self.seed,
            "training": self.training_summary, "pretrained_path": self.pretrained_path,
            "graph_mode": "knn", "graph_radius": self.local_radius,
        }

    def _tokens(self, positions: np.ndarray, velocities: np.ndarray) -> np.ndarray:
        density = local_features(positions, velocities, self.local_radius)[:, 3:]
        return np.concatenate([positions, velocities, density], axis=1).astype(np.float32)

    def _forward(self, tokens):
        import torch

        # One population per batch: sequence length must be the cell count so
        # self-attention mixes cells (batch_first=True expects [batch, seq, d]).
        x = self.network["input"](torch.from_numpy(tokens)).unsqueeze(0)
        encoded = self.network["encoder"](x).squeeze(0)
        context = self.network["context"](encoded.mean(dim=0, keepdim=True)).expand_as(encoded)
        return self.network["output"](encoded + context)

    def _load_pretrained_backbone(self, pretrained_path=None) -> bool:
        """Load backbone weights from ``pretrained_path``; keep the output head fresh."""
        import torch

        path = pretrained_path or self.pretrained_path
        if not path:
            return False
        source = Path(path)
        weights = source / "weights.pt" if source.is_dir() else source
        if not weights.exists():
            raise FileNotFoundError(f"Pretrained backbone not found: {weights}")
        state = torch.load(weights, map_location="cpu", weights_only=True)["state_dict"]
        backbone = {key: value for key, value in state.items() if not key.startswith("output.")}
        self.network.load_state_dict(backbone, strict=False)
        return True

    def fit(self, datasets, steps=200, learning_rate=1e-3, batch_size=4,
            max_examples_per_sequence=192, seed=0, pretrained_path=None, **kwargs):
        import torch

        torch.manual_seed(int(seed))
        torch.set_num_threads(max(1, min(2, torch.get_num_threads())))
        examples = []
        for previous, current, target, info in iter_transitions(
            datasets, max_examples_per_sequence, int(seed), min_history=2,
        ):
            examples.append((self._tokens(current, current - previous), target, info))
        if not examples:
            raise ValueError(f"{self.name} requires observed two-history transitions")
        pretrained = self._load_pretrained_backbone(pretrained_path)
        rng = np.random.default_rng(int(seed))
        optimizer = torch.optim.AdamW(self.network.parameters(), lr=learning_rate, weight_decay=1e-5)
        self.network.train()
        losses = []
        for step in range(int(steps)):
            selected = rng.choice(len(examples), size=min(batch_size, len(examples)), replace=False)
            optimizer.zero_grad(set_to_none=True)
            loss = sum(
                torch.nn.functional.mse_loss(
                    self._forward(examples[int(index)][0]),
                    torch.from_numpy(examples[int(index)][1].astype(np.float32)) * 100.0,
                )
                for index in selected
            ) / len(selected)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 5.0)
            optimizer.step()
            losses.append(float(loss.detach()))
            if not np.isfinite(losses[-1]):
                raise FloatingPointError(f"Non-finite {self.name} loss at step {step}")
        self.network.eval()
        self.training_summary = {
            "steps": int(steps), "batch_size": int(batch_size), "learning_rate": float(learning_rate),
            "n_examples": len(examples), "initial_loss": losses[0],
            "final_loss_20_step_mean": float(np.mean(losses[-20:])),
            "seed": int(seed), "device": "cpu", "pretrained_backbone": bool(pretrained),
            "fit_datasets": [name for name, _ in datasets],
        }
        return self.training_summary

    def predict_next(self, positions, velocities, rng):
        import torch

        with torch.no_grad():
            output = self._forward(self._tokens(positions, velocities)).numpy()
        if not np.isfinite(output).all():
            raise FloatingPointError(f"Non-finite {self.name} prediction")
        return output / 100.0

    def save(self, directory):
        import torch

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        artifact = self.artifact_dict()
        artifact["parameters"] = self.parameters_dict()
        artifact["training"] = self.training_summary
        write_json(directory / "model.json", artifact)
        torch.save({"state_dict": self.network.state_dict()}, directory / "weights.pt")

    @classmethod
    def load(cls, directory):
        import torch

        artifact = read_json(Path(directory) / "model.json")
        parameters = {key: value for key, value in artifact["parameters"].items() if key != "training"}
        parameters["pretrained_path"] = None  # checkpoint weights replace the backbone source
        model = cls(**parameters)
        state = torch.load(Path(directory) / "weights.pt", map_location="cpu", weights_only=True)
        model.network.load_state_dict(state["state_dict"])
        model.network.eval()
        model.training_summary = artifact.get("training", {})
        return model

class FoundationBigModel(FoundationTrajectoryModel):
    """Large foundation tier: wide/deep transformer, intended for pooled
    pretraining on all core datasets plus synthetic lineage scenarios.

    Same architecture as ``foundation_traj``; the tier exists so ranking rows
    can label capacity and pretraining origin honestly (the manifest keeps
    ``pretrained_backbone`` true/false).
    """

    name = "foundation_big"
