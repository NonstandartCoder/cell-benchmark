from __future__ import annotations

import numpy as np


def gaussian_image_noise(image: np.ndarray, sigma: float, seed: int = 42) -> np.ndarray:
    """Additive Gaussian noise with the original dtype restored."""
    rng = np.random.default_rng(seed)
    noisy = image.astype(np.float64) + rng.normal(0, sigma, image.shape)
    return _restore_dtype(noisy, image.dtype)


def poisson_image_noise(image: np.ndarray, scale: float = 1.0, seed: int = 42) -> np.ndarray:
    """Poisson sampling after non-negative scaling to photon-like counts."""
    if scale <= 0:
        raise ValueError("scale must be positive")
    rng = np.random.default_rng(seed)
    values = np.clip(image.astype(np.float64), 0, None) / scale
    noisy = rng.poisson(values) * scale
    return _restore_dtype(noisy, image.dtype)


def jitter_instances(instances, sigma_px: float, seed: int = 42):
    """Centroid corruption; all other annotations remain unchanged."""
    rng = np.random.default_rng(seed)
    result = instances.copy()
    if sigma_px:
        result[["centroid_y", "centroid_x"]] += rng.normal(
            0, sigma_px, (len(result), 2)
        )
    return result


def drop_instances(instances, fraction: float, seed: int = 42):
    """Delete whole tracked objects for one frame with a fixed random seed."""
    if not 0 <= fraction <= 1:
        raise ValueError("fraction must be between zero and one")
    rng = np.random.default_rng(seed)
    return instances.loc[rng.random(len(instances)) >= fraction].copy()


def apply_corruption(instances, corruption: dict, seed: int = 42):
    """Apply the configured centroid jitter and object drop exactly once."""
    result = jitter_instances(instances, float(corruption.get("jitter_px", 0)), seed)
    return drop_instances(result, float(corruption.get("drop_fraction", 0)), seed + 1)


def _restore_dtype(values: np.ndarray, dtype: np.dtype) -> np.ndarray:
    if np.issubdtype(dtype, np.integer):
        limits = np.iinfo(dtype)
        values = np.clip(np.rint(values), limits.min, limits.max)
    return values.astype(dtype)
