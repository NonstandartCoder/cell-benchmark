"""Pure-PyTorch graph neural, conditional DDPM and neural-SDE dynamics."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from .base import DynamicsModel, TrainingExample, iter_transitions, read_json, write_json
from .features import FEATURE_DIM, build_graph, training_example

try:
    import torch
    from torch import nn
except ImportError:  # pragma: no cover - exercised only without the optional dependency
    # Stand-in namespace so importing this module (and registering the models)
    # succeeds without torch; instantiating any of these models then raises a
    # clear installation hint instead of crashing at import time.
    import types

    class _MissingTorchModule:
        def __init__(self, *args, **kwargs):
            raise ImportError(
                "GNN, diffusion and neural SDE require the optional 'torch' dependency; "
                "install with: pip install 'cell-dynamics-benchmark[neural]'"
            )

    nn = types.SimpleNamespace(Module=_MissingTorchModule)


def _require_torch():
    if torch is None:
        raise ImportError("GNN, diffusion and neural SDE require the optional 'torch' dependency")


class MessagePassingBlock(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.message = nn.Linear(input_dim, hidden_dim)
        self.update = nn.Sequential(nn.Linear(input_dim + hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim))

    def forward(self, x, edge_index):
        aggregate = torch.zeros((len(x), self.message.out_features), dtype=x.dtype, device=x.device)
        if edge_index.numel():
            source, target = edge_index[0], edge_index[1]
            messages = self.message(x[source])
            aggregate.index_add_(0, target, messages)
            degree = torch.bincount(target, minlength=len(x)).clamp(min=1).to(x.dtype).unsqueeze(1)
            aggregate = aggregate / degree
        return x + self.update(torch.cat([x, aggregate], dim=1))


class GraphDisplacementNetwork(nn.Module):
    def __init__(self, hidden_dim=48, layers=2, time_dim=0, outputs=2, extra_dim=0):
        super().__init__()
        self.extra_dim = int(extra_dim)
        self.input = nn.Linear(FEATURE_DIM + time_dim + self.extra_dim, hidden_dim)
        self.blocks = nn.ModuleList([MessagePassingBlock(hidden_dim, hidden_dim) for _ in range(layers)])
        self.output = nn.Sequential(nn.SiLU(), nn.Linear(hidden_dim, outputs))

    def forward(self, features, edge_index, time_embedding=None, extra=None):
        if time_embedding is not None:
            features = torch.cat([features, time_embedding], dim=1)
        if self.extra_dim:
            if extra is None or extra.shape != (len(features), self.extra_dim):
                raise ValueError("Network requires its noisy displacement input")
            features = torch.cat([features, extra], dim=1)
        x = self.input(features)
        for block in self.blocks:
            x = block(x, edge_index)
        return self.output(x)


def sinusoidal_embedding(t, dimension):
    half = dimension // 2
    frequency = torch.exp(torch.arange(half, device=t.device, dtype=torch.float32) * (-math.log(10000.0) / max(1, half - 1)))
    angles = t.float()[:, None] * frequency[None, :]
    return torch.cat([torch.sin(angles), torch.cos(angles)], dim=1)


def _collect_examples(datasets, max_examples_per_sequence, seed, neighbors, graph_mode, graph_radius):
    examples = []
    for previous, current, target, info in iter_transitions(datasets, max_examples_per_sequence, seed, min_history=2):
        examples.append(training_example(previous, current, target, info, neighbors, graph_mode, graph_radius))
    if not examples:
        raise ValueError("Neural model requires observed two-history transitions")
    return examples


def _tensors(example: TrainingExample, scale: float):
    return (
        torch.from_numpy(example.features), torch.from_numpy(example.edge_index),
        torch.from_numpy(example.target * scale),
    )


def _save_torch_checkpoint(model: "TorchDynamicsModel", directory: Path, summary):
    directory.mkdir(parents=True, exist_ok=True)
    artifact = model.artifact_dict()
    artifact["parameters"] = model.parameters_dict()
    artifact["training"] = summary
    write_json(directory / "model.json", artifact)
    torch.save({"state_dict": model.network.state_dict()}, directory / "weights.pt")


def _load_torch_checkpoint(model: "TorchDynamicsModel", directory: Path):
    artifact = read_json(directory / "model.json")
    state = torch.load(directory / "weights.pt", map_location="cpu", weights_only=True)
    model.network.load_state_dict(state["state_dict"])
    model.network.eval()
    model.training_summary = artifact.get("training", {})
    return model


class TorchDynamicsModel(DynamicsModel):
    hidden_dim = 48
    layers = 2
    neighbors = 6
    target_scale = 100.0
    graph_mode = "knn"
    graph_radius = 0.05

    def __init__(self, hidden_dim=48, layers=2, neighbors=6, seed=0, training=None,
                 graph_mode="knn", graph_radius=0.05):
        _require_torch()
        self.hidden_dim = int(hidden_dim)
        self.layers = int(layers)
        self.neighbors = int(neighbors)
        self.seed = int(seed)
        self.training_summary = training or {}
        self.graph_mode = str(graph_mode)
        self.graph_radius = float(graph_radius)
        self.network = self._build_network()

    def _build_network(self):
        return GraphDisplacementNetwork(self.hidden_dim, self.layers)

    def parameters_dict(self):
        return {
            "hidden_dim": self.hidden_dim, "layers": self.layers, "neighbors": self.neighbors,
            "seed": self.seed, "training": self.training_summary,
            "graph_mode": self.graph_mode, "graph_radius": self.graph_radius,
        }

    def fit(self, datasets, steps=200, learning_rate=2e-3, batch_size=4,
            max_examples_per_sequence=192, seed=0, **kwargs):
        torch.manual_seed(seed)
        torch.set_num_threads(max(1, min(2, torch.get_num_threads())))
        examples = _collect_examples(
            datasets, max_examples_per_sequence, seed, self.neighbors,
            self.graph_mode, self.graph_radius,
        )
        rng = np.random.default_rng(seed)
        optimizer = torch.optim.AdamW(self.network.parameters(), lr=learning_rate, weight_decay=1e-5)
        self.network.train()
        losses = []
        for step in range(int(steps)):
            selected = rng.choice(len(examples), size=min(batch_size, len(examples)), replace=False)
            optimizer.zero_grad(set_to_none=True)
            loss = sum(self.loss(examples[int(index)]) for index in selected) / len(selected)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 5.0)
            optimizer.step()
            losses.append(float(loss.detach()))
            if not np.isfinite(losses[-1]):
                raise FloatingPointError(f"Non-finite {self.name} loss at step {step}")
        self.network.eval()
        self.training_summary = {
            "steps": int(steps), "batch_size": int(batch_size), "learning_rate": float(learning_rate),
            "n_examples": len(examples), "n_transitions_by_sequence": self._counts(examples),
            "initial_loss": losses[0], "final_loss_20_step_mean": float(np.mean(losses[-20:])),
            "seed": int(seed), "device": "cpu", "early_stopping": False,
            "target_scale": self.target_scale, "fit_datasets": [name for name, _ in datasets],
            "graph_mode": self.graph_mode, "graph_radius": self.graph_radius,
        }
        return self.training_summary

    @staticmethod
    def _counts(examples):
        counts = {}
        for example in examples:
            key = f"{example.dataset}/{example.sequence}"
            counts[key] = counts.get(key, 0) + 1
        return counts

    def loss(self, example):
        features, edges, target = _tensors(example, self.target_scale)
        prediction = self.network(features, edges)
        return torch.nn.functional.mse_loss(prediction, target)

    def predict_scaled(self, positions, velocities, rng):
        graph = build_graph(positions, velocities, self.graph_mode, self.neighbors, self.graph_radius)
        features = torch.from_numpy(graph.features)
        edges = torch.from_numpy(graph.edge_index)
        with torch.no_grad():
            output = self.network(features, edges).numpy()
        if not np.isfinite(output).all():
            raise FloatingPointError(f"Non-finite {self.name} prediction")
        return output

    def predict_next(self, positions, velocities, rng):
        return self.predict_scaled(positions, velocities, rng) / self.target_scale

    def save(self, directory):
        _save_torch_checkpoint(self, Path(directory), self.training_summary)

    @classmethod
    def load(cls, directory):
        artifact = read_json(Path(directory) / "model.json")
        model = cls(**artifact["parameters"])
        return _load_torch_checkpoint(model, Path(directory))


class GNNModel(TorchDynamicsModel):
    name = "gnn"
    stochastic = False


class NeuralSDEModel(TorchDynamicsModel):
    """Diagonal neural SDE trained by Gaussian transition NLL.

    One benchmark frame is one Euler-Maruyama unit interval. The graph network
    predicts both drift and heteroscedastic diffusion; rollout samples fresh
    Brownian increments rather than teacher-forcing observed displacements.
    """

    name = "neural_sde"
    stochastic = True

    def _build_network(self):
        return GraphDisplacementNetwork(self.hidden_dim, self.layers, outputs=4)

    def loss(self, example):
        features, edges, target = _tensors(example, self.target_scale)
        output = self.network(features, edges)
        drift, log_std = output[:, :2], output[:, 2:].clamp(-5.0, 3.0)
        variance = torch.exp(2 * log_std)
        return (0.5 * ((target - drift) ** 2 / variance + 2 * log_std)).mean()

    def predict_scaled(self, positions, velocities, rng):
        graph = build_graph(positions, velocities, self.graph_mode, self.neighbors, self.graph_radius)
        with torch.no_grad():
            output = self.network(torch.from_numpy(graph.features), torch.from_numpy(graph.edge_index)).numpy()
        drift = output[:, :2]
        std = np.exp(np.clip(output[:, 2:], -5.0, 3.0))
        noise = rng.standard_normal(drift.shape) * std
        result = drift + noise
        if not np.isfinite(result).all():
            raise FloatingPointError("Non-finite neural SDE prediction")
        return result


class ConditionalDiffusionModel(TorchDynamicsModel):
    """Conditional epsilon-prediction DDPM over all cells' next displacement."""

    name = "diffusion"
    stochastic = True

    def __init__(self, hidden_dim=48, layers=2, neighbors=6, seed=0, training=None,
                 diffusion_steps=20, time_dim=16, beta_start=1e-4, beta_end=0.02,
                 graph_mode="knn", graph_radius=0.05):
        self.diffusion_steps = int(diffusion_steps)
        self.time_dim = int(time_dim)
        self.beta_start = float(beta_start)
        self.beta_end = float(beta_end)
        super().__init__(hidden_dim, layers, neighbors, seed, training, graph_mode, graph_radius)
        betas = torch.linspace(self.beta_start, self.beta_end, self.diffusion_steps, dtype=torch.float64)
        alphas = 1.0 - betas
        self.alpha_bars = torch.cumprod(alphas, dim=0).numpy()

    def _build_network(self):
        return GraphDisplacementNetwork(self.hidden_dim, self.layers, time_dim=self.time_dim, extra_dim=2)

    def parameters_dict(self):
        return {
            **super().parameters_dict(), "diffusion_steps": self.diffusion_steps,
            "time_dim": self.time_dim, "beta_start": self.beta_start, "beta_end": self.beta_end,
        }

    def loss(self, example):
        features, edges, target = _tensors(example, self.target_scale)
        t = int(torch.randint(0, self.diffusion_steps, (1,)).item())
        noise = torch.randn(target.shape)
        alpha_bar = float(self.alpha_bars[t])
        noised = math.sqrt(alpha_bar) * target + math.sqrt(1 - alpha_bar) * noise
        embedding = sinusoidal_embedding(torch.tensor([t]), self.time_dim).expand(len(features), -1)
        prediction = self.network(features, edges, embedding, extra=noised)
        return torch.nn.functional.mse_loss(prediction, noise)

    def predict_scaled(self, positions, velocities, rng):
        graph = build_graph(positions, velocities, self.graph_mode, self.neighbors, self.graph_radius)
        features = torch.from_numpy(graph.features)
        edges = torch.from_numpy(graph.edge_index)
        sample = torch.from_numpy(rng.standard_normal((len(positions), 2)).astype(np.float32))
        with torch.no_grad():
            for t in range(self.diffusion_steps - 1, -1, -1):
                embedding = sinusoidal_embedding(torch.tensor([t]), self.time_dim).expand(len(features), -1)
                epsilon = self.network(features, edges, embedding, extra=sample)
                # Recover beta_t from alpha_bar ratios, including t=0.
                alpha_bar_t = float(self.alpha_bars[t])
                alpha_bar_previous = 1.0 if t == 0 else float(self.alpha_bars[t - 1])
                alpha_t = alpha_bar_t / alpha_bar_previous
                beta_t = 1.0 - alpha_t
                mean = (sample - (beta_t / math.sqrt(1.0 - alpha_bar_t)) * epsilon) / math.sqrt(alpha_t)
                if t > 0:
                    posterior_variance = beta_t * (1.0 - alpha_bar_previous) / (1.0 - alpha_bar_t)
                    noise = torch.from_numpy(rng.standard_normal(sample.shape).astype(np.float32))
                    sample = mean + math.sqrt(max(posterior_variance, 0.0)) * noise
                else:
                    sample = mean
        result = sample.numpy()
        if not np.isfinite(result).all():
            raise FloatingPointError("Non-finite diffusion prediction")
        return result
