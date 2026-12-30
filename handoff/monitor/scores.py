"""Three ways for a diffusion policy to say "I am not sure", computed from one planning step.

``spread``       sample several action chunks for the same observation and measure how far apart
                 they are. A confident policy draws nearly identical chunks.
``embed``        distance of the current observation embedding to its nearest neighbours in the
                 training data. Large when the scene looks unlike anything seen in training.
``consistency``  how much the new plan disagrees with what the previous plan intended for the
                 same time steps (energy distance between the two sets of samples).

None of them needs failure data; thresholds come from successful runs (:mod:`handoff.monitor.conformal`).
"""

from __future__ import annotations

import numpy as np

SCORE_NAMES = ("spread", "embed", "consistency")


def sample_spread(samples: np.ndarray) -> float:
    """Root-mean-square deviation of the sampled chunks (K, H, A) from their mean."""
    if len(samples) < 2:
        return 0.0
    return float(np.sqrt(samples.var(axis=0, ddof=1).mean()))


def _mean_pairwise(a: np.ndarray, b: np.ndarray) -> float:
    d = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1)
    return float(d.mean())


def energy_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Energy distance between two sample sets (rows are samples); zero iff the distributions match."""
    a, b = a.reshape(len(a), -1), b.reshape(len(b), -1)
    value = 2 * _mean_pairwise(a, b) - _mean_pairwise(a, a) - _mean_pairwise(b, b)
    return float(max(value, 0.0)) / np.sqrt(a.shape[1])


def chunk_consistency(previous: np.ndarray, current: np.ndarray, executed: int) -> float:
    """Disagreement between consecutive plans on the steps they both cover.

    ``previous`` and ``current`` are (K, H, A) sample sets; ``executed`` is the number of actions
    run between the two planning steps.
    """
    overlap = previous.shape[1] - executed
    if overlap <= 0:
        return 0.0
    return energy_distance(previous[:, executed:], current[:, :overlap])


class EmbeddingDistance:
    """Mean distance to the k nearest training embeddings, in standardised coordinates."""

    def __init__(self, k: int = 5, max_points: int = 20000, seed: int = 0):
        self.k = k
        self.max_points = max_points
        self.seed = seed
        self._mean: np.ndarray | None = None
        self._std: np.ndarray | None = None
        self._bank: np.ndarray | None = None

    def fit(self, embeddings: np.ndarray) -> EmbeddingDistance:
        x = np.asarray(embeddings, dtype=np.float32)
        if len(x) > self.max_points:
            x = x[np.random.default_rng(self.seed).choice(len(x), self.max_points, replace=False)]
        self._mean = x.mean(0)
        self._std = x.std(0) + 1e-6
        self._bank = (x - self._mean) / self._std
        return self

    def __call__(self, embedding: np.ndarray) -> float:
        if self._bank is None:
            raise RuntimeError("fit() the reference embeddings first")
        z = (np.asarray(embedding, dtype=np.float32) - self._mean) / self._std
        d = np.linalg.norm(self._bank - z[None], axis=1)
        k = min(self.k, len(d))
        return float(np.partition(d, k - 1)[:k].mean() / np.sqrt(len(z)))

    def leave_one_out(self) -> np.ndarray:
        """Distance of every reference point to its neighbours, excluding itself (for sanity checks)."""
        out = np.empty(len(self._bank), dtype=np.float32)
        for i, z in enumerate(self._bank):
            d = np.linalg.norm(self._bank - z[None], axis=1)
            d[i] = np.inf
            k = min(self.k, len(d) - 1)
            out[i] = np.partition(d, k - 1)[:k].mean() / np.sqrt(len(z))
        return out
