#!/usr/bin/env python
"""Hand keypoints with HaMeR for recorded clips (offline, needs a GPU).

    HAMER_ROOT=~/code/hamer python scripts/run_hamer.py data/clips/2027-01-10_bowl

For every clip and camera this writes ``keypoints_<camera>.npz`` (``keypoints`` T x 21 x 2 in
pixels, ``valid`` T) next to the videos, which is what ``process_clips.py --tracker hamer`` reads.
The hand box comes from MediaPipe, so no body detector is needed; frames where MediaPipe finds
no hand are marked invalid.

HaMeR is not a dependency of this package. Install it from https://github.com/geopavlakos/hamer
in its own environment and point HAMER_ROOT at the checkout. This script has not been run in CI
(no GPU, no weights); see HW_TODO.md.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

from handoff.human_video.clips import Clip
from handoff.human_video.hand_track import MediaPipeHands


def hand_box(keypoints: np.ndarray, pad: float = 0.35) -> np.ndarray:
    lo, hi = keypoints.min(axis=0), keypoints.max(axis=0)
    margin = pad * (hi - lo).max()
    return np.array([lo[0] - margin, lo[1] - margin, hi[0] + margin, hi[1] + margin], dtype=np.float32)


def crop_to_pixels(keypoints_crop: np.ndarray, center: np.ndarray, size: float, right: bool) -> np.ndarray:
    """HaMeR predicts keypoints in the crop, in [-0.5, 0.5], mirrored for left hands."""
    kp = np.array(keypoints_crop, dtype=np.float64)
    if not right:
        kp[:, 0] *= -1
    return center[None] + kp * size


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", type=Path)
    ap.add_argument("--left-hand", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    root = os.environ.get("HAMER_ROOT")
    if not root:
        raise SystemExit("set HAMER_ROOT to a checkout of https://github.com/geopavlakos/hamer")
    sys.path.insert(0, root)
    os.chdir(root)  # HaMeR resolves its data folder relative to the checkout
    import torch
    from hamer.datasets.vitdet_dataset import ViTDetDataset
    from hamer.models import DEFAULT_CHECKPOINT, load_hamer
    from hamer.utils import recursive_to

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, model_cfg = load_hamer(DEFAULT_CHECKPOINT)
    model = model.to(device).eval()
    right = np.array([0.0 if args.left_hand else 1.0], dtype=np.float32)

    session = args.session.resolve()
    for clip_dir in sorted(session.glob("clip_*")):
        clip = Clip.open(clip_dir)
        outputs = [clip_dir / f"keypoints_{cam}.npz" for cam in clip.cameras]
        if all(p.exists() for p in outputs) and not args.overwrite:
            continue
        detectors = [MediaPipeHands(fps=clip.fps) for _ in clip.cameras]
        tracks: list[list[np.ndarray]] = [[] for _ in clip.cameras]
        t0 = time.perf_counter()
        for i, frames in enumerate(clip.frames()):
            for c, (det, img) in enumerate(zip(detectors, frames, strict=True)):
                coarse = det.detect(img, i)
                if coarse is None:
                    tracks[c].append(np.full((21, 2), np.nan))
                    continue
                data = ViTDetDataset(model_cfg, img, hand_box(coarse)[None], right, rescale_factor=1.0)
                batch = recursive_to(torch.utils.data.default_collate([data[0]]), device)
                with torch.no_grad():
                    out = model(batch)
                tracks[c].append(
                    crop_to_pixels(
                        out["pred_keypoints_2d"][0].cpu().numpy(),
                        batch["box_center"][0].cpu().numpy(),
                        float(batch["box_size"][0]),
                        not args.left_hand,
                    )
                )
        for path, track in zip(outputs, tracks, strict=True):
            kp = np.array(track)
            np.savez_compressed(path, keypoints=kp, valid=np.isfinite(kp).all(axis=(1, 2)))
        print(f"{clip_dir.name}: {len(tracks[0])} frames in {time.perf_counter() - t0:.1f} s")


if __name__ == "__main__":
    main()
