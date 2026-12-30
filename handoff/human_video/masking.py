"""Make human and robot images look alike where they differ most: at the end effector.

A grey disc is painted over the hand in human clips and over the gripper in robot images, both
centred on the pinch point / TCP and with the same metric radius, so the policy cannot tell the
embodiment from the pixels around the end effector and has to use the rest of the scene.
"""

from __future__ import annotations

import cv2
import numpy as np

from handoff.calib.cameras import CameraModel

GREY = (127, 127, 127)


def disc_in_image(cam: CameraModel, position: np.ndarray, radius_m: float) -> tuple[tuple[int, int], int] | None:
    """Pixel centre and radius of a sphere of ``radius_m`` around ``position`` (base frame)."""
    position = np.asarray(position, dtype=np.float64)
    if not np.isfinite(position).all():
        return None
    in_cam = cam.camera_T_base[:3, :3] @ position + cam.camera_T_base[:3, 3]
    if in_cam[2] <= 0.05:
        return None
    centre = cam.project(position[None])[0]
    radius = cam.camera_matrix[0, 0] * radius_m / in_cam[2]
    return (int(round(centre[0])), int(round(centre[1]))), max(int(round(radius)), 1)


def mask_end_effector(image: np.ndarray, cam: CameraModel, position: np.ndarray, radius_m: float = 0.09) -> np.ndarray:
    out = image.copy()
    disc = disc_in_image(cam, position, radius_m)
    if disc is not None:
        cv2.circle(out, disc[0], disc[1], GREY, thickness=-1, lineType=cv2.LINE_AA)
    return out


def policy_image(
    image: np.ndarray,
    size: tuple[int, int],
    cam: CameraModel | None = None,
    position: np.ndarray | None = None,
    radius_m: float = 0.0,
) -> np.ndarray:
    """Mask (if a camera model and radius are given) and shrink a frame to the policy's input size."""
    if cam is not None and position is not None and radius_m > 0:
        image = mask_end_effector(image, cam, position, radius_m)
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)
