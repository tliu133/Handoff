"""Bare-hand tracking: 21 hand keypoints per camera, triangulated to a gripper pose.

The hand is reduced to what a parallel gripper can copy: the point midway between thumb tip and
index tip (the "TCP"), the direction of the line between them projected on the table (yaw), and
their distance (opening). Keypoint detectors are pluggable:

``MediaPipeHands``     runs on CPU; needs ``pip install mediapipe`` and the ``hand_landmarker.task``
                       model file (path in ``HANDOFF_HAND_MODEL``)
``KeypointFile``       replays 2D keypoints computed elsewhere, e.g. by HaMeR on a GPU machine
                       (``scripts/run_hamer.py`` writes the expected ``.npz``)
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from handoff.calib.cameras import CameraModel
from handoff.human_video.triangulate import triangulate

N_KEYPOINTS = 21
WRIST, THUMB_TIP, INDEX_MCP, INDEX_TIP, MIDDLE_MCP = 0, 4, 5, 8, 9
# Hand opening that maps to a fully open / closed gripper [m]. Measure your own pinch range with
# human_video/accuracy.py and put it in configs/tracking.yaml.
APERTURE_OPEN, APERTURE_CLOSED = 0.09, 0.02


class HandDetector(Protocol):
    def detect(self, image_bgr: np.ndarray, frame_index: int = 0) -> np.ndarray | None:
        """21 x 2 pixel coordinates of one hand, or None when no hand is found."""


class MediaPipeHands:
    """MediaPipe Hand Landmarker in video mode (one instance per camera stream)."""

    def __init__(self, model_path: str | Path | None = None, min_confidence: float = 0.5, fps: float = 30.0):
        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError("install the 'hands' extra: pip install mediapipe") from exc
        model_path = model_path or os.environ.get("HANDOFF_HAND_MODEL")
        if not model_path or not Path(model_path).exists():
            raise FileNotFoundError(
                "hand_landmarker.task not found. Download it from the MediaPipe Hand Landmarker page "
                "and set HANDOFF_HAND_MODEL to its path."
            )
        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=min_confidence,
            min_tracking_confidence=min_confidence,
        )
        self._mp = mp
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._dt_ms = 1000.0 / fps

    def detect(self, image_bgr: np.ndarray, frame_index: int = 0) -> np.ndarray | None:
        rgb = np.ascontiguousarray(image_bgr[:, :, ::-1])
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(image, int(frame_index * self._dt_ms))
        if not result.hand_landmarks:
            return None
        h, w = image_bgr.shape[:2]
        return np.array([[lm.x * w, lm.y * h] for lm in result.hand_landmarks[0]], dtype=np.float64)

    def close(self) -> None:
        self._landmarker.close()


class KeypointFile:
    """Keypoints from an ``.npz`` with ``keypoints`` (T, 21, 2) and optional ``valid`` (T,)."""

    def __init__(self, path: str | Path):
        with np.load(path) as z:
            self.keypoints = z["keypoints"].astype(np.float64)
            self.valid = z["valid"].astype(bool) if "valid" in z.files else np.isfinite(self.keypoints).all(axis=(1, 2))

    def detect(self, image_bgr: np.ndarray | None = None, frame_index: int = 0) -> np.ndarray | None:
        if frame_index >= len(self.keypoints) or not self.valid[frame_index]:
            return None
        return self.keypoints[frame_index]


@dataclass
class GripperPose:
    """What the tracker extracts per frame, in the robot base frame."""

    position: np.ndarray  # (3,) point between the fingertips / jaws [m]
    yaw: float  # direction of the opening axis on the table plane [rad], in (-pi/2, pi/2]
    aperture: float  # fingertip / jaw distance [m]
    error_px: float = 0.0  # reprojection error of the underlying measurement

    @classmethod
    def invalid(cls) -> GripperPose:
        return cls(np.full(3, np.nan), np.nan, np.nan, np.nan)

    @property
    def valid(self) -> bool:
        return bool(np.isfinite(self.position).all() and np.isfinite(self.aperture))


def wrap_half_turn(angle: float) -> float:
    """Wrap to (-pi/2, pi/2]: a gripper turned by 180 degrees is the same gripper."""
    return float((angle + np.pi / 2) % np.pi - np.pi / 2)


def hand_to_gripper(keypoints: np.ndarray) -> tuple[np.ndarray, float, float]:
    """(position, yaw, aperture) of the pinch formed by thumb tip and index tip from 21 x 3 keypoints."""
    thumb, index = keypoints[THUMB_TIP], keypoints[INDEX_TIP]
    axis = index - thumb
    return (thumb + index) / 2, wrap_half_turn(np.arctan2(axis[1], axis[0])), float(np.linalg.norm(axis))


def aperture_to_grip(aperture, open_m: float = APERTURE_OPEN, closed_m: float = APERTURE_CLOSED):
    """Map a fingertip distance to the gripper command in [0, 1]."""
    return np.clip((np.asarray(aperture, dtype=np.float64) - closed_m) / (open_m - closed_m), 0.0, 1.0)


class StereoHandTracker:
    """Combines one keypoint detector per camera into 3D hand keypoints and a gripper pose."""

    def __init__(self, cams: list[CameraModel], detectors: list[HandDetector], max_error_px: float = 12.0):
        if len(cams) != len(detectors) or len(cams) < 2:
            raise ValueError("need one detector per camera and at least two cameras")
        self.cams, self.detectors = cams, detectors
        self.max_error_px = max_error_px

    def keypoints_3d(self, pixels: list[np.ndarray | None]) -> tuple[np.ndarray, np.ndarray]:
        """Triangulate per-camera keypoints (None = hand not found). Returns (21 x 3, error per keypoint)."""
        filled = [np.full((N_KEYPOINTS, 2), np.nan) if p is None else np.asarray(p, dtype=np.float64) for p in pixels]
        return triangulate(filled, self.cams)

    def pose_from_pixels(self, pixels: list[np.ndarray | None]) -> GripperPose:
        points, err = self.keypoints_3d(pixels)
        tips = [THUMB_TIP, INDEX_TIP]
        if not np.isfinite(points[tips]).all() or np.nanmax(err[tips]) > self.max_error_px:
            return GripperPose.invalid()
        pos, yaw, aperture = hand_to_gripper(points)
        return GripperPose(pos, yaw, aperture, float(np.nanmax(err[tips])))

    def track(self, frames: list[np.ndarray], frame_index: int = 0) -> GripperPose:
        """One synchronised set of frames (one image per camera)."""
        pixels = [det.detect(img, frame_index) for det, img in zip(self.detectors, frames, strict=True)]
        return self.pose_from_pixels(pixels)
