"""Shared plumbing of the simulation experiments: result folders, policies, detector tables."""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from handoff.eval.metrics import DetectionEpisode
from handoff.monitor.monitor import Monitor
from handoff.takeover.session import EpisodeLog

RESULTS = Path("results")


class ResultDir:
    """``results/<name>/`` with a ``summary.json`` that records how the numbers were produced."""

    def __init__(self, name: str, root: Path | str = RESULTS):
        self.path = Path(root) / name
        self.path.mkdir(parents=True, exist_ok=True)
        self.name = name
        self._t0 = time.time()

    def save_logs(self, logs: list[EpisodeLog], group: str) -> None:
        for i, log in enumerate(logs):
            log.save(self.path / "episodes" / group / f"{i:03d}.json")

    def write_summary(self, config: dict[str, Any], results: dict[str, Any]) -> Path:
        out = {
            "experiment": self.name,
            "setting": "simulation (MuJoCo, CPU)",
            "config": config,
            "results": results,
            "runtime_s": round(time.time() - self._t0, 1),
            "versions": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__},
        }
        path = self.path / "summary.json"
        path.write_text(json.dumps(out, indent=2, default=_jsonable))
        return path


def _jsonable(x: Any) -> Any:
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if hasattr(x, "__dataclass_fields__"):
        return {k: getattr(x, k) for k in x.__dataclass_fields__}
    raise TypeError(type(x))


def detection_episodes(logs: list[EpisodeLog], monitor: Monitor, score: str) -> list[DetectionEpisode]:
    """Recompute one alarm score for recorded episodes (the logs keep the raw scores)."""
    out = []
    for log in logs:
        if not log.readings:
            continue
        out.append(
            DetectionEpisode(
                steps=log.plan_steps(),
                values=monitor.episode_series(log.raw_series(), score),
                success=bool(log.success),
                failure_step=None if log.success else log.first_failure_step(),
            )
        )
    return out


def failure_breakdown(logs: list[EpisodeLog]) -> dict[str, int]:
    """Count of failed episodes by the task stage that was not reached."""
    out: dict[str, int] = {}
    for log in logs:
        if not log.success:
            key = log.info.get("failure_step", "unknown") or "unknown"
            out[key] = out.get(key, 0) + 1
    return out


def configure_threads() -> None:
    """Honour HANDOFF_THREADS so that several experiments can share one machine."""
    import os

    n = os.environ.get("HANDOFF_THREADS")
    if n:
        torch.set_num_threads(int(n))


def cached(path: Path, build):
    """Return the pickled object at ``path`` or build and store it. Lets a long run resume after a crash."""
    import pickle

    path = Path(path)
    if path.exists():
        with path.open("rb") as f:
            return pickle.load(f)
    obj = build()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        pickle.dump(obj, f)
    tmp.replace(path)
    return obj
