"""Runtime monitor: turns policy plans into scores and raises an alarm above a calibrated threshold.

Usage
    monitor = Monitor.for_policy(policy, train_episodes)      # fits the embedding reference
    ... run successful episodes, collecting monitor.update(plan).raw per plan ...
    monitor.calibrate(per_episode_raw_scores, alpha=0.05)
    reading = monitor.update(plan); reading.alarm

Each raw score is standardised with the calibration statistics; ``combined`` is the mean of the
standardised scores. The alarm uses one configurable score (default ``combined``), smoothed with
an exponential moving average over planning steps.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from handoff.data.episode import Episode
from handoff.monitor.conformal import conformal_quantile, episode_max
from handoff.monitor.scores import SCORE_NAMES, EmbeddingDistance, chunk_consistency, sample_spread
from handoff.policy.dataset import WindowDataset
from handoff.policy.policy import DiffusionPolicy, Plan

COMBINED = "combined"


@dataclass
class Reading:
    step: int
    raw: dict[str, float]
    z: dict[str, float] = field(default_factory=dict)
    value: float = 0.0  # smoothed alarm score
    alarm: bool = False


def smooth(values: np.ndarray, beta: float) -> np.ndarray:
    """Exponential moving average started at the first value."""
    out = np.empty(len(values), dtype=np.float64)
    acc = None
    for i, v in enumerate(values):
        acc = v if acc is None else beta * acc + (1 - beta) * v
        out[i] = acc
    return out


def combine(z: dict[str, np.ndarray | float], names: tuple[str, ...]):
    return sum(z[n] for n in names) / len(names)


class Monitor:
    def __init__(
        self,
        embed_distance: EmbeddingDistance | None = None,
        n_action_steps: int = 8,
        score: str = COMBINED,
        smoothing: float = 0.5,
        extra: dict[str, Any] | None = None,
    ):
        self.embed_distance = embed_distance
        self.n_action_steps = n_action_steps
        self.score = score
        self.smoothing = smoothing
        self.extra = extra or {}  # additional scorers: name -> callable(plan, raw) -> float
        self.loc: dict[str, float] = {}
        self.scale: dict[str, float] = {}
        self.threshold = np.inf
        self.alpha: float | None = None
        self.n_calibration = 0
        self.calibration_source = ""
        self._prev: Plan | None = None
        self._value: float | None = None

    @classmethod
    def for_policy(cls, policy: DiffusionPolicy, episodes: list[Episode], **kwargs) -> Monitor:
        """Build a monitor whose embedding reference is the policy's own robot training data."""
        cfg = policy.cfg
        robot = [ep for ep in episodes if ep.embodiment == "robot"]
        data = WindowDataset(robot, cfg.n_obs, cfg.horizon, cfg.use_env, cfg.cameras)
        chunks = []
        for i in range(0, len(data), 512):
            idx = np.arange(i, min(i + 512, len(data)))
            chunks.append(policy.embed(data.low[idx], data.images(idx) if cfg.cameras else None))
        return cls(EmbeddingDistance().fit(np.concatenate(chunks)), n_action_steps=cfg.n_action_steps, **kwargs)

    @property
    def names(self) -> tuple[str, ...]:
        return (*SCORE_NAMES, *self.extra)

    @property
    def calibrated(self) -> bool:
        return bool(self.loc)

    # ------------------------------------------------------------------ runtime
    def reset(self) -> None:
        """Call at the start of an episode and whenever control returns to the policy."""
        self._prev = None
        self._value = None

    def raw_scores(self, plan: Plan) -> dict[str, float]:
        raw = {
            "spread": sample_spread(plan.samples),
            "embed": self.embed_distance(plan.embedding) if self.embed_distance is not None else 0.0,
            "consistency": 0.0,
        }
        if self._prev is not None:
            executed = plan.step - self._prev.step
            raw["consistency"] = chunk_consistency(self._prev.samples, plan.samples, executed)
        for name, fn in self.extra.items():
            raw[name] = float(fn(plan, raw))
        return raw

    def update(self, plan: Plan) -> Reading:
        raw = self.raw_scores(plan)
        self._prev = plan
        reading = Reading(step=plan.step, raw=raw)
        if not self.calibrated:
            return reading
        reading.z = self.standardise(raw)
        value = self.select(reading.z, self.score)
        self._value = value if self._value is None else self.smoothing * self._value + (1 - self.smoothing) * value
        reading.value = float(self._value)
        reading.alarm = bool(reading.value > self.threshold)
        return reading

    # ------------------------------------------------------------------ calibration
    def standardise(self, raw: dict[str, Any]) -> dict[str, Any]:
        return {n: (np.asarray(raw[n], dtype=np.float64) - self.loc[n]) / self.scale[n] for n in self.loc}

    def select(self, z: dict[str, Any], score: str):
        """A single score, ``combined`` (all built-in ones) or a ``+``-joined subset such as ``spread+embed``."""
        if score == COMBINED:
            return combine(z, SCORE_NAMES)
        return combine(z, tuple(score.split("+")))

    def episode_series(self, raw_series: dict[str, np.ndarray], score: str | None = None) -> np.ndarray:
        """Smoothed alarm score over one episode from its raw per-plan scores."""
        z = self.standardise(raw_series)
        return smooth(np.asarray(self.select(z, score or self.score), dtype=np.float64), self.smoothing)

    def calibrate(self, episodes: list[dict[str, np.ndarray]], alpha: float = 0.05) -> float:
        """Fit the standardisation and the alarm threshold on raw scores of successful episodes."""
        if not episodes:
            raise ValueError("calibration needs at least one successful episode")
        names = [n for n in self.names if all(n in ep for ep in episodes)]
        for n in names:
            values = np.concatenate([np.asarray(ep[n], dtype=np.float64) for ep in episodes])
            self.loc[n] = float(np.median(values))
            q1, q3 = np.percentile(values, [25, 75])
            self.scale[n] = float(max((q3 - q1) / 1.349, 1e-6))
        self.alpha = alpha
        self.n_calibration = len(episodes)
        self.threshold = self.threshold_for(episodes, self.score, alpha)
        return self.threshold

    def threshold_for(self, episodes: list[dict[str, np.ndarray]], score: str, alpha: float) -> float:
        return conformal_quantile(episode_max([self.episode_series(ep, score) for ep in episodes]), alpha)

    # ------------------------------------------------------------------ persistence
    def state(self) -> dict[str, Any]:
        return {
            "score": self.score,
            "smoothing": self.smoothing,
            "loc": self.loc,
            "scale": self.scale,
            "threshold": self.threshold,
            "alpha": self.alpha,
            "n_calibration": self.n_calibration,
        }

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.state(), indent=2))

    def load_state(self, path: str | Path) -> Monitor:
        d = json.loads(Path(path).read_text())
        self.score, self.smoothing = d["score"], d["smoothing"]
        self.loc, self.scale = d["loc"], d["scale"]
        self.threshold, self.alpha, self.n_calibration = d["threshold"], d["alpha"], d["n_calibration"]
        return self
