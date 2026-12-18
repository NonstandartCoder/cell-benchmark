"""A compact Cellular Potts model with real lattice copy attempts.

This is an independent implementation of the classical Metropolis/Hamiltonian
algorithm, informed by jtextor/cpm (GPL-3.0) but not copied from it. Real CTC
tracking markers do not describe cell morphology, so their initial cells are
explicitly approximated by disks on a normalized lattice.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .base import DynamicsModel, iter_transitions, read_json, write_json

NEIGHBORS = ((-1, 0), (1, 0), (0, -1), (0, 1))


class LatticeCPM:
    def __init__(self, size=128, radius=2, temperature=8.0, lambda_volume=2.0,
                 lambda_surface=0.2, adhesion_medium=4.0, adhesion_cell=6.0,
                 motility=1.0):
        self.size = int(size)
        self.radius = int(radius)
        self.temperature = float(temperature)
        self.lambda_volume = float(lambda_volume)
        self.lambda_surface = float(lambda_surface)
        self.adhesion_medium = float(adhesion_medium)
        self.adhesion_cell = float(adhesion_cell)
        self.motility = float(motility)
        self.field = np.zeros((self.size, self.size), dtype=np.int32)
        self.volumes = np.zeros(1, dtype=np.int64)
        self.perimeters = np.zeros(1, dtype=np.int64)
        self.targets = np.zeros(1, dtype=float)
        self.occupied = np.empty(0, dtype=np.int64)

    def _adhesion(self, a, b):
        if a == b:
            return 0.0
        if a == 0 or b == 0:
            return self.adhesion_medium
        return self.adhesion_cell

    def initialize(self, positions, rng):
        n = len(positions)
        if n == 0:
            raise ValueError("CPM requires at least one cell")
        self.field.fill(0)
        self.volumes = np.zeros(n + 1, dtype=np.int64)
        self.perimeters = np.zeros(n + 1, dtype=np.int64)
        self.targets = np.full(n + 1, np.pi * self.radius ** 2, dtype=float)
        self.targets[0] = 0
        centers = np.clip(np.rint(positions * (self.size - 1)).astype(int), 0, self.size - 1)
        yy, xx = np.mgrid[-self.radius:self.radius + 1, -self.radius:self.radius + 1]
        offsets = np.column_stack([yy.ravel(), xx.ravel()])
        offsets = offsets[(offsets ** 2).sum(axis=1) <= self.radius ** 2]
        for cell, (x, y) in enumerate(centers, start=1):
            coordinates = offsets + np.array([x, y])
            valid = ((coordinates >= 0) & (coordinates < self.size)).all(axis=1)
            coordinates = coordinates[valid]
            coordinates = coordinates[self.field[coordinates[:, 0], coordinates[:, 1]] == 0]
            if len(coordinates) == 0:
                # Dense fields may overlap after discretization. Find the nearest
                # free lattice site rather than deleting a cell identity.
                free = np.argwhere(self.field == 0)
                if len(free) == 0:
                    raise ValueError("CPM lattice has insufficient capacity; increase grid_size")
                nearest = free[np.argmin(((free - np.array([x, y])) ** 2).sum(axis=1))]
                coordinates = nearest[None, :]
            self.field[coordinates[:, 0], coordinates[:, 1]] = cell
        for cell in range(1, n + 1):
            self.volumes[cell] = int(np.sum(self.field == cell))
        self._refresh_occupied()
        self.perimeters = self._all_perimeters()
        return self.centroids(n)

    def _refresh_occupied(self):
        self.occupied = np.flatnonzero(self.field.ravel() > 0)

    def _all_perimeters(self):
        perimeter = np.zeros(len(self.volumes), dtype=np.int64)
        for dy, dx in NEIGHBORS:
            shifted = np.roll(self.field, (dy, dx), axis=(0, 1))
            if dy == -1: shifted[-1, :] = self.field[-1, :]
            if dy == 1: shifted[0, :] = self.field[0, :]
            if dx == -1: shifted[:, -1] = self.field[:, -1]
            if dx == 1: shifted[:, 0] = self.field[:, 0]
            changed = shifted != self.field
            perimeter += np.bincount(self.field.ravel()[changed.ravel()], minlength=len(perimeter))
        return perimeter

    def centroids(self, n):
        flat = self.field.ravel()
        count = np.bincount(flat, minlength=n + 1)
        x = np.bincount(flat, weights=np.tile(np.arange(self.size), self.size), minlength=n + 1)
        y = np.bincount(flat, weights=np.repeat(np.arange(self.size), self.size), minlength=n + 1)
        result = np.zeros((n, 2), dtype=float)
        for cell in range(1, n + 1):
            if count[cell] == 0:
                raise RuntimeError(f"CPM cell {cell} disappeared although copy rejection forbids it")
            result[cell - 1] = [x[cell] / count[cell], y[cell] / count[cell]]
        return result / (self.size - 1)

    def _local_perimeter_delta(self, sx, sy, tx, ty, source, target):
        delta = 0
        for x, y, old, new in ((sx, sy, source, target), (tx, ty, target, source)):
            for dy, dx in NEIGHBORS:
                nx, ny = x + dx, y + dy
                if (nx, ny) in ((sx, sy), (tx, ty)):
                    continue
                neighbor = self.field[nx, ny] if 0 <= nx < self.size and 0 <= ny < self.size else old
                delta += int(new != neighbor) - int(old != neighbor)
        return delta

    def _local_adhesion_delta(self, sx, sy, tx, ty, source, target):
        delta = 0.0
        for x, y, old, new in ((sx, sy, source, target), (tx, ty, target, source)):
            for dy, dx in NEIGHBORS:
                nx, ny = x + dx, y + dy
                if (nx, ny) in ((sx, sy), (tx, ty)):
                    continue
                if not (0 <= nx < self.size and 0 <= ny < self.size):
                    continue
                neighbor = int(self.field[nx, ny])
                delta += self._adhesion(new, neighbor) - self._adhesion(old, neighbor)
        return delta

    def step(self, velocities, rng):
        n = len(velocities)
        if len(self.occupied) == 0:
            return
        speed = np.linalg.norm(velocities, axis=1)
        direction = np.divide(velocities, np.maximum(speed[:, None], 1e-12))
        for _ in range(len(self.occupied)):
            flat_index = int(rng.choice(self.occupied))
            sx, sy = divmod(flat_index, self.size)
            source = int(self.field[sx, sy])
            # NEIGHBORS pairs are (row, col) offsets: dy shifts the row (sx),
            # dx shifts the col (sy). The motility term below assumes this
            # convention, so the copy target must use (dy, dx) respectively.
            dy, dx = NEIGHBORS[int(rng.integers(4))]
            tx, ty = sx + dy, sy + dx
            if not (0 <= tx < self.size and 0 <= ty < self.size):
                continue
            target = int(self.field[tx, ty])
            if source == target or (target > 0 and self.volumes[target] <= 1):
                continue
            delta = self.lambda_volume * (2 * (self.volumes[source] - self.targets[source]) + 1)
            if target > 0:
                delta += self.lambda_volume * (-2 * (self.volumes[target] - self.targets[target]) + 1)
            perimeter_delta = self._local_perimeter_delta(sx, sy, tx, ty, source, target)
            delta += self.lambda_surface * perimeter_delta
            delta += self._local_adhesion_delta(sx, sy, tx, ty, source, target)
            delta -= self.motility * float(direction[source - 1, 0] * dx + direction[source - 1, 1] * dy)
            if delta <= 0 or rng.random() < np.exp(-delta / max(self.temperature, 1e-9)):
                self.field[sx, sy] = target
                self.field[tx, ty] = source
                self.volumes[source] += 1
                if target > 0:
                    self.volumes[target] -= 1
                self.perimeters[source] += perimeter_delta  # diagnostic only; recomputed after each MCS
        self.perimeters = self._all_perimeters()


class CPMModel(DynamicsModel):
    name = "cpm"
    stochastic = True
    capabilities = {**DynamicsModel.capabilities, "internal_lattice": True, "marker_disk_approximation": True}

    def __init__(self, grid_size=128, radius=2, mcs_per_frame=2, temperature=8.0,
                 lambda_volume=2.0, lambda_surface=0.2, adhesion_medium=4.0,
                 adhesion_cell=6.0, motility=1.0, calibration=None):
        self.grid_size = int(grid_size)
        self.radius = int(radius)
        self.mcs_per_frame = int(mcs_per_frame)
        self.temperature = float(temperature)
        self.lambda_volume = float(lambda_volume)
        self.lambda_surface = float(lambda_surface)
        self.adhesion_medium = float(adhesion_medium)
        self.adhesion_cell = float(adhesion_cell)
        self.motility = float(motility)
        self.calibration = calibration or {}
        self._lattice = None
        self._initial_centroids = None
        self._last_positions = None

    def _new_lattice(self):
        return LatticeCPM(self.grid_size, self.radius, self.temperature, self.lambda_volume,
                          self.lambda_surface, self.adhesion_medium, self.adhesion_cell, self.motility)

    def fit(self, datasets, max_examples_per_sequence=32, seed=0, calibration_examples=12, **kwargs):
        transitions = list(iter_transitions(datasets, max_examples_per_sequence, seed, min_history=2))
        if not transitions:
            raise ValueError("CPM calibration requires observed transitions")
        observed = np.concatenate([np.linalg.norm(target, axis=1) for _, _, target, _ in transitions])
        target_rms = float(np.sqrt(np.mean(observed ** 2)))
        # Fit a global integer MCS/frame by forward simulation on a small training
        # subset. No test frames enter this calibration.
        rng = np.random.default_rng(seed)
        selected = np.linspace(0, len(transitions) - 1, min(calibration_examples, len(transitions)), dtype=int)
        scores = {}
        for mcs in (1, 2, 4, 8):
            simulated = []
            for index in selected:
                previous, current, _, _ = transitions[index]
                if len(current) > 80:  # calibration remains lightweight; full rollout is unrestricted
                    continue
                lattice = self._new_lattice()
                initial = lattice.initialize(current, rng)
                for _ in range(mcs):
                    lattice.step(current - previous, rng)
                simulated.extend(np.linalg.norm(lattice.centroids(len(current)) - initial, axis=1))
            simulated_rms = float(np.sqrt(np.mean(np.square(simulated)))) if simulated else 0.0
            scores[str(mcs)] = simulated_rms
        self.mcs_per_frame = min(scores, key=lambda key: abs(np.log((scores[key] + 1e-8) / (target_rms + 1e-8))))
        self.mcs_per_frame = int(self.mcs_per_frame)
        self.calibration = {
            "target_rms_normalized_displacement": target_rms,
            "simulated_rms_by_mcs": scores,
            "calibration_examples": len(selected),
            "fit_data": "training sequences only",
        }
        return {"model": self.name, "mcs_per_frame": self.mcs_per_frame, **self.calibration}

    def predict_next(self, positions, velocities, rng):
        positions = np.asarray(positions, dtype=float)
        if self._lattice is None or self._last_positions is None or self._last_positions.shape != positions.shape or not np.allclose(self._last_positions, positions, atol=1e-10, rtol=0):
            self._lattice = self._new_lattice()
            self._initial_centroids = self._lattice.initialize(positions, rng)
        for _ in range(self.mcs_per_frame):
            self._lattice.step(velocities, rng)
        current_centroids = self._lattice.centroids(len(positions))
        displacement = current_centroids - self._initial_centroids
        self._last_positions = positions + displacement
        return displacement

    def save(self, directory):
        artifact = self.artifact_dict()
        artifact["parameters"] = {
            key: getattr(self, key) for key in (
                "grid_size", "radius", "mcs_per_frame", "temperature", "lambda_volume",
                "lambda_surface", "adhesion_medium", "adhesion_cell", "motility", "calibration"
            )
        }
        artifact["source"] = {
            "algorithm_reference": "https://github.com/jtextor/cpm",
            "reference_commit": "f55e2bdafea9ce44a0a3315a596244c0d3edb2fc",
            "reference_license": "GPL-3.0",
            "implementation": "independent Python implementation; no reference source copied",
        }
        write_json(Path(directory) / "model.json", artifact)

    @classmethod
    def load(cls, directory):
        artifact = read_json(Path(directory) / "model.json")
        return cls(**artifact["parameters"])
