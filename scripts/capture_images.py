#!/usr/bin/env python
"""Save still images from the cameras for calibration.

    python scripts/capture_images.py --out data/calib/intrinsics_front --camera front
    python scripts/capture_images.py --out data/calib/stereo            # both cameras, paired

Enter takes a picture, "q" + Enter quits. Paired images are named <camera>_<index>.png.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from handoff.hardware.console import Console
from handoff.hardware.so101 import load_config
from handoff.human_video.clips import grab_pair, open_cameras


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--camera", help="only this camera (default: all cameras in the config)")
    ap.add_argument("--config", type=Path, default=Path("configs/robot.yaml"))
    args = ap.parse_args()

    cams = load_config(args.config)["cameras"]
    names = [args.camera] if args.camera else list(cams)
    first = cams[names[0]]
    caps = open_cameras([cams[n]["index_or_path"] for n in names], (first["width"], first["height"]), first["fps"])
    args.out.mkdir(parents=True, exist_ok=True)
    console = Console()
    index = len(list(args.out.glob(f"{names[0]}_*.png")))
    print("Enter = take picture, q = quit")
    try:
        while True:
            pair = grab_pair(caps)
            if pair is None:
                raise RuntimeError("a camera stopped delivering frames")
            line = console.poll()
            if line == "q":
                break
            if line == "":
                for name, img in zip(names, pair[0], strict=True):
                    cv2.imwrite(str(args.out / f"{name}_{index:03d}.png"), img)
                print(f"  saved pair {index}")
                index += 1
    finally:
        for cap in caps:
            cap.release()


if __name__ == "__main__":
    main()
