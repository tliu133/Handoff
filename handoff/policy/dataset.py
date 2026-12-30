"""Turns episodes into fixed-size training windows.

A window is ``n_obs`` consecutive observations ending at step t and the ``horizon`` actions
starting at t. Windows are only cut at steps whose ``mask`` is set, so a takeover episode
contributes the moments a person was in control and nothing else. Episode ends are padded by
repeating the first observation / last action.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from handoff.data.episode import EMBODIMENTS, Episode

EE_DIM = 5
ENV_DIM = 6


def lowdim_features(ee: np.ndarray, env: np.ndarray | None) -> np.ndarray:
    """Per-step low-dimensional observation.

    With privileged object state (simulation) the vector is ``[ee, object, goal, object - tcp,
    goal - tcp]``; without it (image policies) just ``ee``.
    """
    ee = np.asarray(ee, dtype=np.float32)
    if env is None:
        return ee
    env = np.asarray(env, dtype=np.float32)
    tcp = ee[..., :3]
    return np.concatenate([ee, env, env[..., :3] - tcp, env[..., 3:6] - tcp], axis=-1)


def lowdim_size(use_env: bool) -> int:
    return EE_DIM + (ENV_DIM + 6 if use_env else 0)


@dataclass
class Normalizer:
    """Min-max scaling to [-1, 1] with statistics taken from the training set."""

    lo: np.ndarray
    hi: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray, min_range: float = 1e-3) -> Normalizer:
        x = x.reshape(-1, x.shape[-1])
        lo, hi = x.min(0), x.max(0)
        mid, half = (lo + hi) / 2, np.maximum((hi - lo) / 2, min_range)
        return cls((mid - half).astype(np.float32), (mid + half).astype(np.float32))

    def encode(self, x):
        lo, hi = self._like(x)
        return 2 * (x - lo) / (hi - lo) - 1

    def decode(self, x):
        lo, hi = self._like(x)
        return (x + 1) / 2 * (hi - lo) + lo

    def _like(self, x):
        if isinstance(x, torch.Tensor):
            return torch.as_tensor(self.lo, device=x.device), torch.as_tensor(self.hi, device=x.device)
        return self.lo, self.hi

    def state(self) -> dict[str, list[float]]:
        return {"lo": self.lo.tolist(), "hi": self.hi.tolist()}

    @classmethod
    def from_state(cls, d: dict[str, list[float]]) -> Normalizer:
        return cls(np.array(d["lo"], dtype=np.float32), np.array(d["hi"], dtype=np.float32))


def labelled_windows(mask: np.ndarray, min_labelled: int) -> tuple[np.ndarray, np.ndarray]:
    """Window starts inside the labelled stretches of an episode, and the end of each one's stretch.

    A start is used when at least ``min_labelled`` labelled steps follow it, or when its stretch
    runs to the end of the episode.
    """
    mask = np.asarray(mask, dtype=bool)
    n = len(mask)
    edges = np.flatnonzero(np.diff(np.concatenate([[False], mask, [False]]).astype(np.int8)))
    starts, ends = [], []
    for a, b in zip(edges[::2], edges[1::2], strict=True):
        last = b if b == n else b - min_labelled + 1
        idx = np.arange(a, max(last, a))
        starts.append(idx)
        ends.append(np.full(len(idx), b))
    if not starts:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    return np.concatenate(starts), np.concatenate(ends)


class WindowDataset:
    """All training windows of a list of episodes, held in memory."""

    def __init__(
        self,
        episodes: list[Episode],
        n_obs: int = 2,
        horizon: int = 16,
        use_env: bool = True,
        cameras: tuple[str, ...] = (),
        min_labelled: int = 8,
    ):
        self.n_obs, self.horizon, self.use_env, self.cameras = n_obs, horizon, use_env, tuple(cameras)
        low, act, wgt, emb, ep_idx, frame_idx = [], [], [], [], [], []
        self._images: list[dict[str, np.ndarray]] = []
        for i, ep in enumerate(episodes):
            if use_env and ep.env is None:
                raise ValueError("use_env=True needs episodes with privileged object state")
            for cam in self.cameras:
                if cam not in ep.images:
                    raise ValueError(f"episode {i} has no images for camera {cam!r}")
            feats = lowdim_features(ep.ee, ep.env if use_env else None)
            n = len(ep)
            starts, ends = labelled_windows(ep.mask, min_labelled)
            obs_ids = np.clip(starts[:, None] + np.arange(-n_obs + 1, 1)[None], 0, n - 1)
            act_ids = starts[:, None] + np.arange(horizon)[None]
            # Steps past the end of the episode repeat the last action (the task is over there).
            # Steps past the end of a labelled stretch inside an episode are someone else's
            # actions and get no loss.
            wgt.append(((act_ids < ends[:, None]) | (ends[:, None] == n)).astype(np.float32))
            act_ids = np.clip(act_ids, 0, n - 1)
            low.append(feats[obs_ids])
            act.append(ep.action[act_ids])
            emb.append(np.full(len(starts), EMBODIMENTS.index(ep.embodiment)))
            ep_idx.append(np.full(len(starts), i))
            frame_idx.append(obs_ids)
            self._images.append({cam: ep.images[cam] for cam in self.cameras})
        if not low:
            raise ValueError("no episodes")
        self.low = np.concatenate(low).astype(np.float32)
        self.action = np.concatenate(act).astype(np.float32)
        self.weight = np.concatenate(wgt)
        self.embodiment = np.concatenate(emb).astype(np.int64)
        self._ep_idx = np.concatenate(ep_idx)
        self._frame_idx = np.concatenate(frame_idx)

    def __len__(self) -> int:
        return len(self.low)

    def indices_of(self, embodiment: str) -> np.ndarray:
        return np.flatnonzero(self.embodiment == EMBODIMENTS.index(embodiment))

    def images(self, idx: np.ndarray) -> dict[str, np.ndarray]:
        """uint8 frames (B, n_obs, H, W, 3) per camera for the given windows."""
        out = {}
        for cam in self.cameras:
            out[cam] = np.stack([self._images[self._ep_idx[i]][cam][self._frame_idx[i]] for i in idx])
        return out

    def batch(self, idx: np.ndarray) -> dict[str, torch.Tensor]:
        b = {
            "low": torch.from_numpy(self.low[idx]),
            "action": torch.from_numpy(self.action[idx]),
            "weight": torch.from_numpy(self.weight[idx]),
            "embodiment": torch.from_numpy(self.embodiment[idx]),
        }
        for cam, frames in self.images(idx).items():
            b[f"image.{cam}"] = torch.from_numpy(frames)
        return b


class MixedSampler:
    """Draws batches with a fixed share of human windows, however unbalanced the data is."""

    def __init__(self, dataset: WindowDataset, human_ratio: float | None, rng: np.random.Generator):
        self.rng = rng
        self.robot = dataset.indices_of("robot")
        self.human = dataset.indices_of("human")
        self.all = np.arange(len(dataset))
        if human_ratio is None or len(self.human) == 0 or len(self.robot) == 0:
            self.human_ratio = None
        else:
            self.human_ratio = float(human_ratio)

    def sample(self, batch_size: int) -> np.ndarray:
        if self.human_ratio is None:
            return self.rng.choice(self.all, batch_size)
        n_h = int(round(batch_size * self.human_ratio))
        return np.concatenate([self.rng.choice(self.human, n_h), self.rng.choice(self.robot, batch_size - n_h)])
