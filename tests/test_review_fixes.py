"""Regression tests for the review fixes (CPM motility axes, foundation attention)."""
from __future__ import annotations

import numpy as np


def test_cpm_motility_pushes_cells_along_velocity_axis():
    """A population with +x velocity must drift along x, not y.

    Regression: the copy target was built with transposed (dx, dy), so the
    motility term pushed cells along the wrong axis.
    """
    from cellbench.models.cpm import LatticeCPM

    rng = np.random.default_rng(7)
    lattice = LatticeCPM(size=48, radius=3, temperature=0.05,
                         lambda_volume=0.5, lambda_surface=0.05,
                         adhesion_medium=0.5, adhesion_cell=0.5, motility=15.0)
    positions = np.array([[0.5, 0.5]])
    velocities = np.array([[1.0, 0.0]])
    initial = lattice.initialize(positions, rng)
    for _ in range(150):
        lattice.step(velocities, rng)
    drift = lattice.centroids(1)[0] - initial[0]
    assert drift[0] > abs(drift[1]), f"expected x-dominated drift, got {drift}"
    assert drift[0] > 0.01, f"expected visible +x drift, got {drift}"


def test_foundation_attention_mixes_cells():
    """
    The transformer encoder must see the whole population as one sequence.

    Regression: tokens were fed as [n_cells, dim], making batch=n_cells and
    seq_len=1, so self-attention was a no-op. The hook asserts the attention
    module receives [1, n_cells, dim].
    """
    from cellbench.models.foundation import FoundationTrajectoryModel

    model = FoundationTrajectoryModel(hidden_dim=16, layers=1, heads=2, seed=0)
    tokens = np.random.default_rng(0).normal(size=(7, 6)).astype(np.float32)

    seen = []
    handle = model.network["encoder"].layers[0].self_attn.register_forward_hook(
        lambda module, args, output: seen.append(tuple(args[0].shape))
    )
    try:
        model._forward(tokens)
    finally:
        handle.remove()

    assert seen, "self-attention was never called"
    batch, seq, _ = seen[0]
    assert batch == 1 and seq == 7, f"attention got shape {seen[0]}, expected (1, 7, dim)"
