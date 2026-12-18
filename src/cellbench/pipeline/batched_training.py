"""Batched, unrolled training for the SOTA tier (GNS / EGNN).

Two things the one-step per-example trainer cannot do:

1. **Graph batching**: each window becomes one graph; a batch pads nodes to a
   common size, offsets edge indices and carries a node mask, so one forward
   covers the whole minibatch on GPU.
2. **Unrolled loss with input noise** (Sanchez-Gonzalez et al. 2020): the
   network predicts k steps ahead, consuming its own predictions, with
   Gaussian noise on the input positions at every step. This is the training
   signal that buys autoregressive rollout stability.
"""
from __future__ import annotations

import time
from typing import Any, Iterator

import numpy as np

from ..models.base import sequence_arrays
from ..models.features import knn_graph


def iter_unroll_windows(
    datasets: list[tuple[str, "Any"]],
    max_examples_per_sequence: int = 256,
    seed: int = 0,
    unroll: int = 2,
) -> Iterator[tuple[np.ndarray, dict]]:
    """Yield [unroll+2, n, 2] position windows of persistently active tracks.

    Frames f_{t-1} .. f_{t+unroll} share the same active track set, so a
    velocity and k rollout targets are well-defined for every window.
    """
    rng = np.random.default_rng(seed)
    span = unroll + 2
    for dataset, root in datasets:
        sequence_dirs = [root] if (root / "metadata.json").exists() else sorted(
            p for p in root.iterdir() if p.is_dir())
        for sequence_dir in sequence_dirs:
            instances, metadata = sequence_arrays(sequence_dir)
            diagonal = float(metadata.get("frame_diagonal_px", np.hypot(*metadata["image_shape"])))
            if not np.isfinite(diagonal) or diagonal <= 0:
                raise ValueError(f"Invalid frame diagonal in {sequence_dir}")
            pivot = instances.pivot(index="t", columns="track_id",
                                    values=["centroid_x", "centroid_y"]).sort_index()
            frames = pivot.index.to_numpy()
            candidates: list[tuple[int, np.ndarray]] = []
            for index in range(1, len(frames) - unroll):
                window_frames = frames[index - 1: index + unroll + 1]
                if any(window_frames[i + 1] != window_frames[i] + 1 for i in range(len(window_frames) - 1)):
                    continue
                active = None
                for i in range(index - 1, index + unroll + 1):
                    mask = pivot["centroid_x"].iloc[i].notna() & pivot["centroid_y"].iloc[i].notna()
                    active = mask if active is None else (active & mask)
                columns = pivot["centroid_x"].columns[active.to_numpy()]
                if len(columns) == 0:
                    continue
                block = np.stack([
                    np.column_stack([pivot["centroid_x"].loc[t, columns].to_numpy(float),
                                     pivot["centroid_y"].loc[t, columns].to_numpy(float)]) / diagonal
                    for t in window_frames
                ])
                if not np.isfinite(block).all():
                    continue
                candidates.append((index, block.astype(np.float32)))
            if not candidates:
                continue
            if len(candidates) > max_examples_per_sequence:
                chosen = set(rng.choice(len(candidates), max_examples_per_sequence, replace=False).tolist())
                candidates = [item for i, item in enumerate(candidates) if i in chosen]
            for index, block in candidates:
                yield block, {"dataset": dataset, "sequence": sequence_dir.name,
                              "frame": int(frames[index]), "diagonal": diagonal}


def collate_windows(windows: list[np.ndarray], neighbors: int) -> dict:
    """Pad a list of [span, n_i, 2] windows into one batched graph dict."""
    span = windows[0].shape[0]
    max_n = max(w.shape[1] for w in windows)
    count = len(windows)
    positions = np.zeros((count, span, max_n, 2), dtype=np.float32)
    mask = np.zeros((count, max_n), dtype=bool)
    edges = np.zeros((2, 0), dtype=np.int64)
    edge_slices = []
    offset = 0
    for b, w in enumerate(windows):
        n = w.shape[1]
        positions[b, :, :n] = w
        mask[b, :n] = True
        graph = knn_graph(w[1], np.zeros_like(w[1]), neighbors)  # adjacency from the first current frame
        e = np.asarray(graph.edge_index, dtype=np.int64)
        edges = np.concatenate([edges, e + offset], axis=1)
        edge_slices.append((offset, offset + n))
        offset += n
    return {"positions": positions, "mask": mask, "edge_index": edges, "slices": edge_slices}


def fit_unrolled(model, datasets, steps=3000, batch_size=16, learning_rate=1e-3,
                 unroll=2, noise_std=0.003, max_examples_per_sequence=256,
                 seed=0, device="cpu") -> dict[str, Any]:
    """Train `model` (GNSModel/EGNNModel) with the unrolled recipe."""
    import torch

    torch.manual_seed(seed)
    windows = [block for block, _ in iter_unroll_windows(
        datasets, max_examples_per_sequence, seed, unroll)]
    if not windows:
        raise ValueError(f"{model.name} requires consecutive-frame windows")
    rng = np.random.default_rng(seed)
    optimizer = torch.optim.AdamW(model.network.parameters(), lr=learning_rate, weight_decay=1e-5)
    model.network.train()
    model.network.to(device)
    losses: list[float] = []
    scale = model.target_scale
    started = time.monotonic()
    for step in range(int(steps)):
        selected = rng.choice(len(windows), size=min(batch_size, len(windows)), replace=False)
        batch = collate_windows([windows[int(i)] for i in selected], model.neighbors)
        positions = torch.from_numpy(batch["positions"]).to(device)
        mask = torch.from_numpy(batch["mask"]).to(device)
        edge_index = torch.from_numpy(batch["edge_index"]).to(device)

        previous = positions[:, 0]
        current = positions[:, 1]
        loss_total = 0.0
        for u in range(unroll):
            true_next = positions[:, u + 2]
            if noise_std:
                noise = torch.randn_like(current) * float(noise_std)
                current_input = current + noise
            else:
                current_input = current
            velocity = current_input - previous
            displacement = model.forward_batch(
                current_input.reshape(-1, 2), velocity.reshape(-1, 2), edge_index)  # [B*n, 2]
            target = (true_next - current_input).reshape(-1, 2) * scale
            diff = (displacement - target).reshape(positions.shape[0], positions.shape[2], 2)
            valid = mask.unsqueeze(-1).expand_as(diff)
            loss_total = loss_total + ((diff ** 2) * valid).sum() / valid.sum().clamp(min=1)
            previous = current
            current = current_input + displacement.reshape(positions.shape[0], positions.shape[2], 2) / scale
        loss = loss_total / unroll
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.network.parameters(), 5.0)
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
        if not np.isfinite(losses[-1]):
            raise FloatingPointError(f"Non-finite {model.name} loss at step {step}")
    model.network.eval()
    model.network.to("cpu")
    model.training_summary = {
        "steps": int(steps), "batch_size": int(batch_size), "learning_rate": float(learning_rate),
        "unroll": int(unroll), "noise_std": float(noise_std), "n_windows": len(windows),
        "initial_loss": losses[0], "final_loss_50_step_mean": float(np.mean(losses[-50:])),
        "seed": int(seed), "device": device, "wall_seconds": time.monotonic() - started,
        "target_scale": scale, "recipe": "unrolled k-step with input noise",
        "fit_datasets": [name for name, _ in datasets],
    }
    return model.training_summary
