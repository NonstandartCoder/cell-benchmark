"""E(n)-equivariant GNN dynamics (SOTA tier, Satorras et al. 2021).

Equivariant w.r.t. translations, rotations and reflections of the input
positions: coordinates update only along relative-position directions with
scalar (distance-based) weights, so the model never has to learn symmetries
from scarce data. Trained with the same unrolled, noise-injected recipe as
the GNS tier.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .base import DynamicsModel, read_json, write_json
from .features import knn_graph
from .neural import _require_torch

try:
    import torch
    from torch import nn
except ImportError:  # pragma: no cover
    torch = None
    nn = None

NODE_FEATURES = 3  # vx, vy, speed


class EGCL(nn.Module):
    """One equivariant convolution layer (EGCL, Satorras et al. 2021)."""

    def __init__(self, latent):
        super().__init__()
        self.message_fn = nn.Sequential(
            nn.Linear(2 * latent + 1, latent), nn.SiLU(),
            nn.Linear(latent, latent), nn.SiLU(),
            nn.Linear(latent, latent),
        )
        self.node_fn = nn.Sequential(
            nn.Linear(2 * latent, latent), nn.SiLU(), nn.Linear(latent, latent),
        )
        self.coord_fn = nn.Sequential(nn.Linear(latent, latent), nn.SiLU(), nn.Linear(latent, 1))

    def forward(self, h, x, edge_index):
        src, dst = edge_index[0], edge_index[1]
        rel = x[dst] - x[src]                       # [E, 2]
        dist2 = (rel ** 2).sum(dim=1, keepdim=True)  # [E, 1]
        message = self.message_fn(torch.cat([h[src], h[dst], dist2], dim=1))  # [E, latent]
        aggregated = torch.zeros_like(h)
        aggregated.index_add_(0, dst, message)
        degree = torch.bincount(dst, minlength=len(h)).clamp(min=1).unsqueeze(1).to(h.dtype)
        h_new = h + self.node_fn(torch.cat([h, aggregated / degree], dim=1))
        coord_weight = self.coord_fn(message)        # [E, 1]
        x_new = x.clone()
        x_new.index_add_(0, dst, -rel * coord_weight)  # x_i += sum_j (x_i - x_j) * phi(m_ij)
        return h_new, x_new


class EGNNNetwork(nn.Module):
    def __init__(self, latent=128, layers=4):
        super().__init__()
        self.input = nn.Linear(NODE_FEATURES, latent)
        self.layers = nn.ModuleList([EGCL(latent) for _ in range(layers)])
        # Strictly rotation-equivariant readout: the displacement is a sum of
        # learned radial messages, weight x direction (x_i - x_j)/||x_i - x_j||.
        # Any readout that mixes the rotation-invariant latent h linearly with
        # coordinates breaks equivariance, so direction comes only from edges.
        self.readout_message = nn.Sequential(
            nn.Linear(2 * latent + 1, latent), nn.SiLU(),
            nn.Linear(latent, latent), nn.SiLU(), nn.Linear(latent, latent),
        )
        self.readout_weight = nn.Sequential(nn.Linear(latent, latent), nn.SiLU(), nn.Linear(latent, 1))
        self.latent = latent

    def forward(self, velocities, positions, edge_index):
        speed = velocities.norm(dim=1, keepdim=True)
        h = self.input(torch.cat([velocities, speed], dim=1))
        x = positions
        for layer in self.layers:
            h, x = layer(h, x, edge_index)
        src, dst = edge_index[0], edge_index[1]
        rel = x[dst] - x[src]
        dist = rel.norm(dim=1, keepdim=True)
        message = self.readout_message(torch.cat([h[src], h[dst], dist ** 2], dim=1))
        weight = self.readout_weight(message)
        displacement = torch.zeros_like(x)
        displacement.index_add_(0, dst, rel * weight / (dist + 1e-8))
        return displacement


class EGNNModel(DynamicsModel):
    """E(n)-equivariant GNN with unrolled, noise-injected training."""

    name = "egnn"
    stochastic = False
    target_scale = 100.0
    neighbors = 6
    graph_radius = 0.05

    def __init__(self, latent=128, layers=4, neighbors=6, graph_mode="knn",
                 graph_radius=0.05, seed=0, training=None):
        _require_torch()
        self.latent = int(latent)
        self.layers = int(layers)
        self.neighbors = int(neighbors)
        self.graph_mode = str(graph_mode)
        self.graph_radius = float(graph_radius)
        self.seed = int(seed)
        self.training_summary = training or {}
        torch.manual_seed(self.seed)
        self.network = EGNNNetwork(self.latent, self.layers)

    def forward_batch(self, positions, velocities, edge_index):
        return self.network(velocities, positions, edge_index)

    def parameters_dict(self):
        return {"latent": self.latent, "layers": self.layers, "neighbors": self.neighbors,
                "graph_mode": self.graph_mode, "graph_radius": self.graph_radius,
                "seed": self.seed, "training": self.training_summary}

    def fit(self, datasets, steps=200, batch_size=8, learning_rate=1e-3,
            max_examples_per_sequence=256, seed=0, unroll=2, noise_std=0.003,
            device=None, **kwargs):
        from ..pipeline.batched_training import fit_unrolled
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        return fit_unrolled(self, datasets, steps=steps, batch_size=batch_size,
                            learning_rate=learning_rate, unroll=unroll, noise_std=noise_std,
                            max_examples_per_sequence=max_examples_per_sequence, seed=seed, device=device)

    def _edges(self, positions: np.ndarray):
        if self.graph_mode == "radius":
            from ..metrics.graphs import radius_graph
            graph = radius_graph(positions, np.zeros_like(positions), self.graph_radius)
        else:
            graph = knn_graph(positions, np.zeros_like(positions), self.neighbors)
        return np.asarray(graph.edge_index, dtype=np.int64)

    def predict_next(self, positions, velocities, rng):
        edges = torch.from_numpy(self._edges(np.asarray(positions, dtype=np.float32)))
        with torch.no_grad():
            out = self.network(
                torch.as_tensor(velocities, dtype=torch.float32),
                torch.as_tensor(positions, dtype=torch.float32), edges,
            ).numpy()
        if not np.isfinite(out).all():
            raise FloatingPointError("Non-finite EGNN prediction")
        return out / self.target_scale

    def save(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        artifact = self.artifact_dict()
        artifact["parameters"] = self.parameters_dict()
        artifact["training"] = self.training_summary
        artifact["source"] = {"recipe": "Satorras et al. 2021, arXiv:2102.09844",
                              "training": "unrolled k-step with input noise"}
        write_json(directory / "model.json", artifact)
        torch.save({"state_dict": self.network.state_dict()}, directory / "weights.pt")

    @classmethod
    def load(cls, directory):
        _require_torch()
        artifact = read_json(Path(directory) / "model.json")
        params = {k: v for k, v in artifact["parameters"].items() if k != "training"}
        model = cls(**params)
        state = torch.load(Path(directory) / "weights.pt", map_location="cpu", weights_only=True)
        model.network.load_state_dict(state["state_dict"])
        model.network.eval()
        model.training_summary = artifact.get("training", {})
        return model
