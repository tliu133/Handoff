#!/usr/bin/env python
"""Replay the end-effector actions of stored episodes on the simulated arm.

    python scripts/replay_in_sim.py data/human/2027-01-10_bowl_mediapipe

Use it before training on a new batch of human clips: it shows whether the retargeted motion is
something the arm can follow (IK failures, tracking error of the simulated arm, speed).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from handoff.data.episode import Episode, load_episodes
from handoff.sim.env import SO101Env


def replay(env: SO101Env, episode: Episode) -> dict[str, float]:
    env.reset(seed=0)
    start, _ = env.controller.to_joints(episode.ee[0])
    for _ in range(45):  # move to the first pose of the clip
        obs, _ = env.step(start)
    failed, err = 0, []
    for target in episode.action:
        joints, ok = env.controller.to_joints(target)
        failed += not ok
        obs, _ = env.step(joints)
        err.append(np.linalg.norm(obs["ee"][:3] - target[:3]))
    speed = np.linalg.norm(np.diff(episode.action[:, :3], axis=0), axis=1) * episode.fps
    return {
        "steps": len(episode),
        "ik_failures": int(failed),
        "mean_following_error_mm": float(1000 * np.mean(err)),
        "max_following_error_mm": float(1000 * np.max(err)),
        "max_speed_m_s": float(speed.max()) if len(speed) else 0.0,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", type=Path)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    episodes = load_episodes(args.data)[: args.limit]
    if not episodes:
        raise SystemExit(f"no episodes in {args.data}")
    env = SO101Env(episodes[0].task)
    rows = [replay(env, ep) for ep in episodes]
    summary = {
        "episodes": len(rows),
        "with_ik_failures": sum(r["ik_failures"] > 0 for r in rows),
        "mean_following_error_mm": float(np.mean([r["mean_following_error_mm"] for r in rows])),
        "max_speed_m_s": float(np.max([r["max_speed_m_s"] for r in rows])),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
