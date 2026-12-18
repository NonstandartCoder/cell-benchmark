"""Encode-Process-Decode Graph Network Simulator (SOTA tier).

Recipe after Sanchez-Gonzalez et al. 2020 (Learning to Simulate Complex
Physics with Graph Networks, Battaglia-style Encode-Process-Decode): node
features are positions and velocities, edge features are relative positions;
the processor runs K shared message-passing blocks; the decoder predicts the
next displacement. Training is *unrolled* over k steps with Gaussian noise on
the input positions -- the recipe that specifically buys autoregressive
rollout stability, which one-step MSE training does not.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .base import DynamicsModel, read_json, write_json
from .features import knn_graph

try:
    import torch
    from torch import nn
except ImportError:  # pragma: no cover
    torch = None
    nn = None

from .neural import _require_torch

NODE_FEATURES = 4   # x, y, vx, vy
EDGE_FEATURES = 2   # relative position


class _MLP(nn.Sequential):
    def __init__(self, *dims):
        layers = []
        for a, b in zip(dims, dims[1:]):
            layers += [nn.Linear(a, b), nn.SiLU()]
        super().__init__(*layers[:-1])


class GNSEncoder(nn.Module):
    def __init__(self, latent):
        super().__init__()
        self.node_fn = _MLP(NODE_FEATURES, latent, latent)
        self.edge_fn = _MLP(EDGE_FEATURES, latent, latent)

    def forward(self, x, edge_attr):
        return self.node_fn(x), self.edge_fn(edge_attr)


class GNSBlock(nn.Module):
    """One processor step: edge update from (sender, receiver, edge), then node update."""

    def __init__(self, latent):
        super().__init__()
        self.edge_fn = _MLP(3 * latent, latent, latent)
        self.node_fn = _MLP(2 * latent, latent, latent)

    def forward(self, x, edge_index, edge_attr):
        src, dst = edge_index[0], edge_index[1]
        messages = self.edge_fn(torch.cat([x[src], x[dst], edge_attr], dim=1))
        aggregated = torch.zeros_like(x)
        aggregated.index_add_(0, dst, messages)
        degree = torch.bincount(dst, minlength=len(x)).clamp(min=1).unsqueeze(1).to(x.dtype)
        return x + self.node_fn(torch.cat([x, aggregated / degree], dim=1)), messages


class GNSNetwork(nn.Module):
    def __init__(self, latent=256, blocks=8):
        super().__init__()
        self.encoder = GNSEncoder(latent)
        self.processor = nn.ModuleList([GNSBlock(latent) for _ in range(blocks)])
        self.decoder = nn.Sequential(nn.SiLU(), nn.Linear(latent, 2))

    def forward(self, positions, velocities, edge_index):
        x = torch.cat([positions, velocities], dim=1)
        src, dst = edge_index[0], edge_index[1]
        edge_attr = positions[src] - positions[dst]
        x, edge_attr = self.encoder(x, edge_attr)
        for block in self.processor:
            x, edge_attr = block(x, edge_index, edge_attr)
        return self.decoder(x)


class GNSModel(DynamicsModel):
    """Graph Network Simulator with unrolled, noise-injected training."""

    name = "gns"
    stochastic = False
    target_scale = 100.0
    neighbors = 6
    graph_radius = 0.05

    def __init__(self, latent=256, blocks=8, neighbors=6, graph_mode="knn",
                 graph_radius=0.05, seed=0, training=None):
        _require_torch()
        self.latent = int(latent)
        self.blocks = int(blocks)
        self.neighbors = int(neighbors)
        self.graph_mode = str(graph_mode)
        self.graph_radius = float(graph_radius)
        self.seed = int(seed)
        self.training_summary = training or {}
        torch.manual_seed(self.seed)
        self.network = GNSNetwork(self.latent, self.blocks)

    # ---- torch-level batch forward used by the batched trainer ----
    def forward_batch(self, positions, velocities, edge_index):
        return self.network(positions, velocities, edge_index)

    def parameters_dict(self):
        return {"latent": self.latent, "blocks": self.blocks, "neighbors": self.neighbors,
                "graph_mode": self.graph_mode, "graph_radius": self.graph_radius,
                "seed": self.seed, "training": self.training_summary}

    def fit(self, datasets, steps=200, batch_size=8, learning_rate=1e-3,
            max_examples_per_sequence=256, seed=0, unroll=2, noise_std=0.003,
            device=None, **kwargs):
        from ..pipeline.batched_training import fit_unrolled
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        summary = fit_unrolled(self, datasets, steps=steps, batch_size=batch_size,
                               learning_rate=learning_rate, unroll=unroll,
                               noise_std=noise_std, max_examples_per_sequence=max_examples_per_sequence,
                               seed=seed, device=device)
        return summary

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
                torch.as_tensor(positions, dtype=torch.float32),
                torch.as_tensor(velocities, dtype=torch.float32), edges,
            ).numpy()
        if not np.isfinite(out).all():
            raise FloatingPointError("Non-finite GNS prediction")
        return out / self.target_scale

    def save(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        artifact = self.artifact_dict()
        artifact["parameters"] = self.parameters_dict()
        artifact["training"] = self.training_summary
        artifact["source"] = {"recipe": "Sanchez-Gonzalez et al. 2020, arXiv:2002.09405",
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
