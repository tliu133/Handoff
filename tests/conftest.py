import os

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import pytest
import torch

from handoff.data.episode import Episode


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)
    np.random.seed(0)


def make_episode(n=40, embodiment="robot", source="demo", seed=0, env=True, images=()):
    """Smooth synthetic episode: the end effector moves on a line, the action leads by one step."""
    rng = np.random.default_rng(seed)
    start, goal = rng.uniform(-0.1, 0.1, 5), rng.uniform(-0.1, 0.1, 5)
    s = np.linspace(0, 1, n + 1)[:, None]
    path = start + s * (goal - start)
    return Episode(
        ee=path[:-1],
        action=path[1:],
        env=np.tile(np.concatenate([goal[:3], start[:3]]), (n, 1)) if env else None,
        joints=np.zeros((n, 6)) if embodiment == "robot" else None,
        images={cam: rng.integers(0, 255, (n, 32, 32, 3), dtype=np.uint8) for cam in images},
        embodiment=embodiment,
        source=source,
    )


@pytest.fixture
def episode_factory():
    return make_episode
