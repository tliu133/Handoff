"""Thresholds from successful runs only (split conformal prediction).

For every calibration episode take the largest score seen during the episode. If a new successful
episode is exchangeable with the calibration ones, its maximum exceeds the
``ceil((n + 1)(1 - alpha)) / n`` empirical quantile with probability at most ``alpha``. So
``alpha`` is the false-alarm rate per episode that the threshold is designed for. The guarantee
says nothing about episodes that differ from the calibration set (new objects, a retrained
policy); measure the false-alarm rate again whenever those change.
"""

from __future__ import annotations

import math

import numpy as np


def conformal_quantile(values: np.ndarray, alpha: float) -> float:
    """Upper conformal quantile. Infinite when there are too few values for the requested level."""
    values = np.sort(np.asarray(values, dtype=np.float64))
    n = len(values)
    if n == 0:
        raise ValueError("need at least one calibration value")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    rank = math.ceil((n + 1) * (1 - alpha))
    if rank > n:
        return math.inf
    return float(values[rank - 1])


def min_calibration_episodes(alpha: float) -> int:
    """Smallest calibration set for which the threshold is finite."""
    return math.ceil(1 / alpha) - 1


def episode_max(series: list[np.ndarray]) -> np.ndarray:
    return np.array([np.max(s) if len(s) else -np.inf for s in series], dtype=np.float64)
