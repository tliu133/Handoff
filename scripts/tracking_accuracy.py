#!/usr/bin/env python
"""Nine-point accuracy test of the hand / tool tracking.

Tape the 3 x 3 grid from configs/tracking_grid.yaml onto the table (positions in the robot base
frame). Hold the pinch (thumb and index tip together) or the closed tool on each point in turn
and press Enter; 30 frames are averaged per point.

    python scripts/tracking_accuracy.py --tracker mediapipe
    python scripts/tracking_accuracy.py --tracker mediapipe --sim     # synthetic check of the script

Writes results/tracking_accuracy_<tracker>.json (or ..._sim.json, which is not a measurement of
the real tracker: the keypoint noise there is an assumption).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

GRID = Path(__file__).resolve().parents[1] / "configs" / "tracking_grid.yaml"


def summarise(points: np.ndarray, measured: np.ndarray) -> dict:
    err = np.linalg.norm(measured - points, axis=1) * 1000
    return {
        "points": len(points),
        "error_mm_per_point": [round(float(e), 2) for e in err],
        "mean_error_mm": float(np.nanmean(err)),
        "max_error_mm": float(np.nanmax(err)),
        "bias_mm": [float(v) for v in np.nanmean(measured - points, axis=0) * 1000],
    }


def measure_sim(points: np.ndarray, tracker: str, seed: int) -> np.ndarray:
    from handoff.human_video.hand_track import StereoHandTracker
    from handoff.sim.human import TRACKERS, hand_keypoints, sim_cameras

    rng = np.random.default_rng(seed)
    cams = sim_cameras()
    noise = TRACKERS[tracker]
    stereo = StereoHandTracker(cams, [None, None])
    out = []
    for p in points:
        samples = []
        for _ in range(30):
            if tracker == "tool":
                samples.append(p + rng.normal(0, noise.position_sigma, 3))
                continue
            kp = hand_keypoints(p, yaw=0.0, aperture=0.0)
            pose = stereo.pose_from_pixels([c.project(kp) + rng.normal(0, noise.pixel_sigma, (21, 2)) for c in cams])
            if pose.valid:
                samples.append(pose.position)
        out.append(np.mean(samples, axis=0) if samples else np.full(3, np.nan))
    return np.array(out)


def measure_real(points: np.ndarray, tracker: str, args) -> np.ndarray:
    from handoff.calib.cameras import load_cameras
    from handoff.hardware.so101 import load_config
    from handoff.human_video.clips import grab_pair, open_cameras
    from handoff.human_video.hand_track import MediaPipeHands, StereoHandTracker
    from handoff.human_video.tool_track import ToolModel, ToolTracker

    cfg = load_config(args.config)["cameras"]
    names = tuple(cfg)
    first = cfg[names[0]]
    caps = open_cameras([cfg[n]["index_or_path"] for n in names], (first["width"], first["height"]), first["fps"])
    cams = list(load_cameras(args.cameras, names).values())
    if tracker == "tool":
        tr = ToolTracker(cams, ToolModel.from_yaml())
    else:
        tr = StereoHandTracker(cams, [MediaPipeHands(fps=first["fps"]) for _ in cams])
    out, frame = [], 0
    try:
        for i, p in enumerate(points):
            input(f"point {i + 1}/{len(points)} at x={p[0]:.3f} y={p[1]:.3f} z={p[2]:.3f}  [Enter]")
            samples = []
            for _ in range(30):
                pair = grab_pair(caps)
                if pair is None:
                    break
                pose = tr.track(pair[0], frame)
                frame += 1
                if pose.valid:
                    samples.append(pose.position)
            print(f"  {len(samples)}/30 frames tracked")
            out.append(np.mean(samples, axis=0) if samples else np.full(3, np.nan))
    finally:
        for cap in caps:
            cap.release()
    return np.array(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tracker", default="mediapipe", choices=["mediapipe", "hamer", "tool"])
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--config", type=Path, default=Path("configs/robot.yaml"))
    ap.add_argument("--cameras", type=Path, default=Path("configs/cameras.yaml"))
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()

    points = np.array(yaml.safe_load(GRID.read_text())["points"], dtype=np.float64)
    if args.sim:
        measured = measure_sim(points, args.tracker, args.seed)
    elif args.tracker == "hamer":
        raise SystemExit("HaMeR runs offline: record the nine points as clips and use process_clips.py --tracker hamer")
    else:
        measured = measure_real(points, args.tracker, args)
    result = {"tracker": args.tracker, "simulated": bool(args.sim), **summarise(points, measured)}
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"tracking_accuracy_{args.tracker}{'_sim' if args.sim else ''}.json"
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
