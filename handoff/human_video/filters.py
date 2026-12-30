"""Smoothing and gap handling for tracked trajectories."""

from __future__ import annotations

import math

import numpy as np


class OneEuroFilter:
    """Speed-adaptive low-pass filter (Casiez et al., 2012): steady when still, responsive when moving."""

    def __init__(self, rate_hz: float, min_cutoff: float = 1.5, beta: float = 0.5, d_cutoff: float = 1.0):
        self.rate = rate_hz
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self._x: np.ndarray | None = None
        self._dx: np.ndarray | None = None

    def _alpha(self, cutoff):
        tau = 1.0 / (2 * math.pi * np.asarray(cutoff, dtype=np.float64))
        return 1.0 / (1.0 + tau * self.rate)

    def reset(self) -> None:
        self._x = self._dx = None

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if self._x is None:
            self._x, self._dx = x.copy(), np.zeros_like(x)
            return x.copy()
        dx = (x - self._x) * self.rate
        a_d = self._alpha(self.d_cutoff)
        self._dx = a_d * dx + (1 - a_d) * self._dx
        a = self._alpha(self.min_cutoff + self.beta * np.abs(self._dx))
        self._x = a * x + (1 - a) * self._x
        return self._x.copy()


def fill_gaps(x: np.ndarray, max_gap: int) -> tuple[np.ndarray, np.ndarray]:
    """Linearly interpolate runs of NaN rows up to ``max_gap`` long.

    Returns the filled array and a boolean array marking rows that are valid afterwards. Longer
    gaps and gaps at either end stay invalid.
    """
    x = np.array(x, dtype=np.float64)
    valid = np.isfinite(x).all(axis=1)
    out_valid = valid.copy()
    idx = np.flatnonzero(valid)
    for a, b in zip(idx[:-1], idx[1:], strict=True):
        gap = b - a - 1
        if 0 < gap <= max_gap:
            for k in range(1, gap + 1):
                s = k / (gap + 1)
                x[a + k] = (1 - s) * x[a] + s * x[b]
            out_valid[a + 1 : b] = True
    return x, out_valid


def longest_valid_run(valid: np.ndarray) -> tuple[int, int]:
    """(start, stop) of the longest run of True values."""
    best, start = (0, 0), None
    for i, v in enumerate([*valid, False]):
        if v and start is None:
            start = i
        elif not v and start is not None:
            if i - start > best[1] - best[0]:
                best = (start, i)
            start = None
    return best


def smooth(x: np.ndarray, rate_hz: float, min_cutoff: float = 1.5, beta: float = 0.5) -> np.ndarray:
    """One-euro filter run forwards and backwards (no lag; offline use only)."""
    f = OneEuroFilter(rate_hz, min_cutoff, beta)
    fwd = np.stack([f(v) for v in x])
    f.reset()
    bwd = np.stack([f(v) for v in x[::-1]])[::-1]
    return (fwd + bwd) / 2


def resample(t: np.ndarray, x: np.ndarray, rate_hz: float) -> tuple[np.ndarray, np.ndarray]:
    """Linear resampling of samples at times ``t`` [s] onto a regular grid."""
    t = np.asarray(t, dtype=np.float64)
    grid = np.arange(t[0], t[-1] + 1e-9, 1.0 / rate_hz)
    return grid, np.stack([np.interp(grid, t, x[:, j]) for j in range(x.shape[1])], axis=1)
