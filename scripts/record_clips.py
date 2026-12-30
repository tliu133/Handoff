#!/usr/bin/env python
"""Record human clips with the two front cameras.

    python scripts/record_clips.py --session 2027-01-10_bowl --tracker-hint mediapipe

Enter starts a clip, Enter stops it, "x" + Enter deletes the last one, "q" + Enter quits.
The time between two stops is stored as the human time of the clip (recording plus reset).
"""

from __future__ import annotations

import argparse
import shutil
import threading
import time
from pathlib import Path

from handoff.hardware.so101 import load_config
from handoff.human_video.clips import ClipWriter, grab_pair, open_cameras


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", required=True)
    ap.add_argument("--out", type=Path, default=Path("data/clips"))
    ap.add_argument("--config", type=Path, default=Path("configs/robot.yaml"))
    ap.add_argument("--tracker-hint", default="mediapipe", choices=["mediapipe", "hamer", "tool"])
    ap.add_argument("--max-seconds", type=float, default=30.0)
    args = ap.parse_args()

    cams = load_config(args.config)["cameras"]
    names = tuple(cams)
    first = cams[names[0]]
    size, fps = (first["width"], first["height"]), float(first["fps"])
    caps = open_cameras([cams[n]["index_or_path"] for n in names], size, fps)

    lines: list[str] = []
    threading.Thread(target=lambda: [lines.append(input()) for _ in iter(int, 1)], daemon=True).start()

    root = args.out / args.session
    index = len(list(root.glob("clip_*")))
    last_stop = time.monotonic()
    last_dir: Path | None = None
    writer: ClipWriter | None = None
    started = 0.0
    print("Enter = start/stop, x = delete last clip, q = quit")
    try:
        while True:
            pair = grab_pair(caps)
            if pair is None:
                raise RuntimeError("a camera stopped delivering frames")
            frames, t = pair
            if writer is not None:
                writer.add(frames, t)
            cmd = lines.pop(0).strip().lower() if lines else None
            too_long = writer is not None and t - started > args.max_seconds
            if cmd == "q":
                break
            if cmd == "x" and writer is None and last_dir is not None:
                shutil.rmtree(last_dir)
                print(f"deleted {last_dir.name}")
                last_dir = None
            elif cmd == "" or too_long:
                if writer is None:
                    last_dir = root / f"clip_{index:04d}"
                    writer = ClipWriter(last_dir, names, fps, size)
                    started = t
                    print(f"recording {last_dir.name} ...")
                else:
                    now = time.monotonic()
                    clip = writer.close(wall_s=now - last_stop, tracker_hint=args.tracker_hint)
                    print(f"  saved {len(clip.t)} frames, {clip.t[-1]:.1f} s")
                    writer, last_stop, index = None, now, index + 1
    finally:
        if writer is not None:
            writer.close(tracker_hint=args.tracker_hint)
        for cap in caps:
            cap.release()


if __name__ == "__main__":
    main()
