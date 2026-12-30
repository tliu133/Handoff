"""Record scripted robot demonstrations in simulation (the stand-in for teleoperation).

python -m handoff.sim.demos --n 50 --out data/sim/robot
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from handoff.data.episode import Episode, save_episodes
from handoff.sim.env import ZONES, SO101Env
from handoff.sim.expert import ScriptedExpert, rollout_expert
from handoff.sim.scene import CONTROL_HZ, TASKS


def record_robot_demos(
    n: int,
    task: str = "place_in_bowl",
    seed: int = 0,
    images: bool = False,
    env: SO101Env | None = None,
    keep_failures: bool = False,
    zones: tuple[int, ...] | None = None,
) -> list[Episode]:
    """``n`` successful demonstrations, cycling through the start zones (all four by default)."""
    env = env or SO101Env(task, render_images=images)
    expert = ScriptedExpert(env, np.random.default_rng(seed))
    zones = zones or tuple(range(len(ZONES)))
    episodes: list[Episode] = []
    trial = 0
    while len(episodes) < n:
        zone = zones[trial % len(zones)]
        obs, actions, info = rollout_expert(env, expert, seed=seed * 100_003 + trial, zone=zone)
        trial += 1
        if not info["success"] and not keep_failures:
            continue
        imgs = {}
        if images:
            imgs = {cam: np.stack([o["images"][cam] for o in obs]) for cam in env.cameras}
        episodes.append(
            Episode(
                ee=np.stack([o["ee"] for o in obs]),
                action=np.stack(actions),
                env=np.stack([o["env"] for o in obs]),
                joints=np.stack([o["joints"] for o in obs]),
                images=imgs,
                embodiment="robot",
                source="demo",
                task=task,
                fps=CONTROL_HZ,
                meta={"zone": zone, "object": info["object"], "success": info["success"], "sim": True},
            )
        )
    return episodes


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--task", default="place_in_bowl", choices=TASKS)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--images", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    paths = save_episodes(record_robot_demos(args.n, args.task, args.seed, args.images), args.out)
    print(f"wrote {len(paths)} episodes to {args.out}")


if __name__ == "__main__":
    main()
