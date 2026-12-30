"""Clips on disk: one folder per clip with one video per camera and the frame timestamps.

    clips/<session>/clip_0007/
        front.mp4  front2.mp4
        meta.json          {"fps", "cameras", "t": [...], "tracker_hint", "wall_s"}
        keypoints_front.npz ...   (optional, written by scripts/run_hamer.py)

``wall_s`` is the wall-clock time the person spent on the clip including the reset before it;
the data-collection table (seconds per usable clip) is computed from it.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from handoff.calib.cameras import CameraModel
from handoff.human_video.hand_track import GripperPose, KeypointFile, MediaPipeHands, StereoHandTracker
from handoff.human_video.to_dataset import Trajectory
from handoff.human_video.tool_track import ToolModel, ToolTracker


@dataclass
class Clip:
    path: Path
    fps: float
    cameras: tuple[str, ...]
    t: np.ndarray
    wall_s: float | None = None

    @classmethod
    def open(cls, path: Path | str) -> Clip:
        path = Path(path)
        meta = json.loads((path / "meta.json").read_text())
        return cls(path, float(meta["fps"]), tuple(meta["cameras"]), np.asarray(meta["t"]), meta.get("wall_s"))

    def frames(self) -> Iterator[list[np.ndarray]]:
        """Synchronised frames, one BGR image per camera."""
        caps = [cv2.VideoCapture(str(self.path / f"{cam}.mp4")) for cam in self.cameras]
        try:
            while True:
                out = [cap.read() for cap in caps]
                if not all(ok for ok, _ in out):
                    return
                yield [img for _, img in out]
        finally:
            for cap in caps:
                cap.release()


class ClipWriter:
    def __init__(self, path: Path | str, cameras: tuple[str, ...], fps: float, size: tuple[int, int]):
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self.cameras, self.fps = tuple(cameras), float(fps)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self._writers = [cv2.VideoWriter(str(self.path / f"{cam}.mp4"), fourcc, fps, size) for cam in cameras]
        self._t: list[float] = []

    def add(self, frames: list[np.ndarray], t: float) -> None:
        for writer, frame in zip(self._writers, frames, strict=True):
            writer.write(frame)
        self._t.append(float(t))

    def close(self, wall_s: float | None = None, **extra) -> Clip:
        for writer in self._writers:
            writer.release()
        t = np.asarray(self._t) - (self._t[0] if self._t else 0.0)
        meta = {"fps": self.fps, "cameras": list(self.cameras), "t": t.tolist(), "wall_s": wall_s, **extra}
        (self.path / "meta.json").write_text(json.dumps(meta))
        return Clip(self.path, self.fps, self.cameras, t, wall_s)


def open_cameras(indices: list[int | str], size: tuple[int, int], fps: float) -> list[cv2.VideoCapture]:
    caps = []
    for index in indices:
        cap = cv2.VideoCapture(index)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
        cap.set(cv2.CAP_PROP_FPS, fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not cap.isOpened():
            raise RuntimeError(f"cannot open camera {index!r}")
        caps.append(cap)
    return caps


def grab_pair(caps: list[cv2.VideoCapture]) -> tuple[list[np.ndarray], float] | None:
    """Grab on all cameras first and decode afterwards, so the exposures are as close as USB allows."""
    for cap in caps:
        if not cap.grab():
            return None
    t = time.monotonic()
    frames = []
    for cap in caps:
        ok, img = cap.retrieve()
        if not ok:
            return None
        frames.append(img)
    return frames, t


def make_tracker(kind: str, clip: Clip, cams: list[CameraModel], tool_layout: Path | str | None = None):
    """``mediapipe``, ``hamer`` (keypoint files next to the videos) or ``tool`` (ArUco gripper)."""
    if kind == "mediapipe":
        return StereoHandTracker(cams, [MediaPipeHands(fps=clip.fps) for _ in cams])
    if kind == "hamer":
        files = [clip.path / f"keypoints_{cam}.npz" for cam in clip.cameras]
        missing = [f.name for f in files if not f.exists()]
        if missing:
            raise FileNotFoundError(f"{clip.path}: {missing} not found, run scripts/run_hamer.py first")
        return StereoHandTracker(cams, [KeypointFile(f) for f in files])
    if kind == "tool":
        return ToolTracker(cams, ToolModel.from_yaml(tool_layout) if tool_layout else ToolModel.from_yaml())
    raise ValueError(f"unknown tracker {kind!r}")


def track(clip: Clip, tracker, source: str) -> Trajectory:
    poses: list[GripperPose] = [tracker.track(frames, i) for i, frames in enumerate(clip.frames())]
    if not poses:
        raise ValueError(f"{clip.path} has no frames")
    return Trajectory.from_poses(clip.t[: len(poses)], poses, source)
