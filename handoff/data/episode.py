"""Episode container and on-disk format shared by human clips, robot demos and takeovers.

One episode is one ``.npz`` file. All embodiments use the same end-effector state and action
(see :mod:`handoff.sim.kinematics`), which is what makes co-training possible; what differs is
recorded in ``embodiment`` ("human" or "robot") and ``source``.

Arrays (T steps)
    ``ee``      (T, 5) end-effector state
    ``action``  (T, 5) commanded end-effector target
    ``env``     (T, 6) object and goal position, simulation only
    ``joints``  (T, 6) joint readings, robot only
    ``mask``    (T,)   steps that may be used as training targets. Takeover episodes mark only
                       the steps a person controlled; everything else is context.
    ``images/<camera>``  (T, H, W, 3) uint8, optional
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

EMBODIMENTS = ("robot", "human")
SOURCES = ("demo", "takeover", "policy", "hand", "tool")


@dataclass
class Episode:
    ee: np.ndarray
    action: np.ndarray
    embodiment: str = "robot"
    source: str = "demo"
    task: str = "place_in_bowl"
    fps: float = 30.0
    env: np.ndarray | None = None
    joints: np.ndarray | None = None
    mask: np.ndarray | None = None
    images: dict[str, np.ndarray] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.embodiment not in EMBODIMENTS:
            raise ValueError(f"embodiment must be one of {EMBODIMENTS}, got {self.embodiment!r}")
        if self.source not in SOURCES:
            raise ValueError(f"source must be one of {SOURCES}, got {self.source!r}")
        self.ee = np.asarray(self.ee, dtype=np.float32)
        self.action = np.asarray(self.action, dtype=np.float32)
        if self.ee.shape != self.action.shape or self.ee.ndim != 2 or self.ee.shape[1] != 5:
            raise ValueError(f"ee and action must both be (T, 5), got {self.ee.shape} and {self.action.shape}")
        n = len(self.ee)
        self.mask = np.ones(n, dtype=bool) if self.mask is None else np.asarray(self.mask, dtype=bool)
        for name, arr in (("env", self.env), ("joints", self.joints), ("mask", self.mask)):
            if arr is not None and len(arr) != n:
                raise ValueError(f"{name} has {len(arr)} steps, expected {n}")
        if self.env is not None:
            self.env = np.asarray(self.env, dtype=np.float32)
        if self.joints is not None:
            self.joints = np.asarray(self.joints, dtype=np.float32)

    def __len__(self) -> int:
        return len(self.ee)

    @property
    def duration_s(self) -> float:
        return len(self) / self.fps

    @property
    def labelled_s(self) -> float:
        """Seconds of human effort in this episode (the masked steps)."""
        return float(self.mask.sum()) / self.fps

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, np.ndarray] = {"ee": self.ee, "action": self.action, "mask": self.mask}
        if self.env is not None:
            arrays["env"] = self.env
        if self.joints is not None:
            arrays["joints"] = self.joints
        for cam, frames in self.images.items():
            arrays[f"images/{cam}"] = np.asarray(frames, dtype=np.uint8)
        header = {
            "embodiment": self.embodiment,
            "source": self.source,
            "task": self.task,
            "fps": self.fps,
            "meta": self.meta,
        }
        np.savez_compressed(path, header=json.dumps(header), **arrays)
        return path

    @classmethod
    def load(cls, path: str | Path) -> Episode:
        with np.load(path, allow_pickle=False) as z:
            header = json.loads(str(z["header"]))
            images = {k.split("/", 1)[1]: z[k] for k in z.files if k.startswith("images/")}
            return cls(
                ee=z["ee"],
                action=z["action"],
                env=z["env"] if "env" in z.files else None,
                joints=z["joints"] if "joints" in z.files else None,
                mask=z["mask"],
                images=images,
                **header,
            )


def save_episodes(episodes: list[Episode], root: str | Path, prefix: str = "ep") -> list[Path]:
    """Write episodes as ``<root>/<prefix>_00000.npz`` ... continuing after existing files."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    start = len(list(root.glob(f"{prefix}_*.npz")))
    return [ep.save(root / f"{prefix}_{start + i:05d}.npz") for i, ep in enumerate(episodes)]


def load_episodes(root: str | Path, pattern: str = "*.npz") -> list[Episode]:
    return [Episode.load(p) for p in sorted(Path(root).glob(pattern))]


def summarize(episodes: list[Episode]) -> dict[str, Any]:
    """Counts and human time per (embodiment, source); used for the data-collection tables."""
    out: dict[str, Any] = {}
    for ep in episodes:
        key = f"{ep.embodiment}/{ep.source}"
        row = out.setdefault(key, {"episodes": 0, "steps": 0, "labelled_s": 0.0})
        row["episodes"] += 1
        row["steps"] += len(ep)
        row["labelled_s"] += ep.labelled_s
    return out
