#!/usr/bin/env python
"""Record teleoperated demonstrations on the real SO-101 (leader arm drives the follower).

    python scripts/record_demos.py --out data/robot/bowl_demos --n 50

Enter starts an episode, Enter ends it as a success, "f" + Enter ends it and throws it away.
Episodes are stored in the same format as the simulated ones, with both camera streams.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from handoff.data.episode import Episode
from handoff.hardware.console import Console
from handoff.hardware.interface import NullIO
from handoff.hardware.so101 import LeaderArmOperator, SO101Robot, load_config
from handoff.sim.kinematics import TASK_PITCH


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--task", default="place_in_bowl", choices=list(TASK_PITCH))
    ap.add_argument("--config", type=Path, default=Path("configs/robot.yaml"))
    ap.add_argument("--max-seconds", type=float, default=40.0)
    args = ap.parse_args()

    cfg = load_config(args.config)
    robot = SO101Robot(cfg, task=args.task)
    robot.connect()
    leader = LeaderArmOperator.from_config(cfg, NullIO(), robot.controller)
    console = Console()
    args.out.mkdir(parents=True, exist_ok=True)
    saved = len(list(args.out.glob("ep_*.npz")))
    try:
        while saved < args.n:
            print(f"[{saved}/{args.n}] reset the scene, then Enter to start")
            while console.poll() is None:
                obs = robot.observe()
                robot.send(leader.command(obs)[0])
            ee, action, joints = [], [], []
            images: dict[str, list[np.ndarray]] = {}
            verdict = None
            for _ in range(int(args.max_seconds * robot.fps)):
                obs = robot.observe()
                target, act = leader.command(obs)
                ee.append(obs["ee"])
                action.append(act)
                joints.append(obs["joints"])
                for cam, frame in obs.get("images", {}).items():
                    images.setdefault(cam, []).append(frame)
                robot.send(target)
                verdict = console.poll()
                if verdict is not None:
                    break
            if verdict != "":
                print("  discarded" if verdict else "  ran out of time, discarded")
                continue
            episode = Episode(
                ee=np.array(ee),
                action=np.array(action),
                joints=np.array(joints),
                images={k: np.array(v) for k, v in images.items()},
                embodiment="robot",
                source="demo",
                task=args.task,
                fps=robot.fps,
            )
            episode.save(args.out / f"ep_{saved:04d}.npz")
            saved += 1
            print(f"  saved, {episode.duration_s:.1f} s")
    finally:
        leader.close()
        robot.disconnect()


if __name__ == "__main__":
    main()
