#!/usr/bin/env python
"""Track recorded clips and turn the usable ones into training episodes.

    python scripts/process_clips.py data/clips/2027-01-10_bowl --tracker mediapipe

Writes ``data/human/<session>_<tracker>/ep_*.npz`` and a ``report.json`` with the per-clip
verdicts and the session totals (usable clips, tracking loss, seconds of human time per usable clip).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from handoff.calib.cameras import load_cameras
from handoff.human_video.clips import Clip, make_tracker, track
from handoff.human_video.to_dataset import ClipReport, ConversionConfig, convert, session_summary
from handoff.sim.kinematics import TASK_PITCH, EEController
from handoff.sim.scene import SceneParams, build_model


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", type=Path)
    ap.add_argument("--tracker", default="mediapipe", choices=["mediapipe", "hamer", "tool"])
    ap.add_argument("--cameras", type=Path, default=Path("configs/cameras.yaml"))
    ap.add_argument("--task", default="place_in_bowl", choices=list(TASK_PITCH))
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    out = args.out or Path("data/human") / f"{args.session.name}_{args.tracker}"
    out.mkdir(parents=True, exist_ok=True)
    controller = EEController(build_model(SceneParams(task=args.task)), pitch=TASK_PITCH[args.task])
    cfg = ConversionConfig()
    source = "tool" if args.tracker == "tool" else "hand"

    reports: list[ClipReport] = []
    names, wall, kept = [], [], 0
    for clip_dir in sorted(args.session.glob("clip_*")):
        clip = Clip.open(clip_dir)
        cams = list(load_cameras(args.cameras, clip.cameras).values())
        traj = track(clip, make_tracker(args.tracker, clip, cams), source)
        episode, report = convert(traj, cfg, controller, task=args.task, meta={"clip": clip_dir.name})
        reports.append(report)
        names.append(clip_dir.name)
        if clip.wall_s is not None:
            wall.append(clip.wall_s)
        if episode is not None:
            episode.save(out / f"ep_{kept:04d}.npz")
            kept += 1
        print(f"{clip_dir.name}: {'ok' if report.accepted else '; '.join(report.reasons)}")

    total = session_summary(reports, seconds_per_clip=sum(wall) / len(wall) if wall else None)
    clips = [{"clip": n, **asdict(r)} for n, r in zip(names, reports, strict=True)]
    (out / "report.json").write_text(json.dumps({"tracker": args.tracker, "summary": total, "clips": clips}, indent=2))
    print(json.dumps(total, indent=2))


if __name__ == "__main__":
    main()
