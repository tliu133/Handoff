"""Synthetic camera images of planar targets (ChArUco board, ArUco markers).

Used by the tests and by the tracking-accuracy benchmark so that the calibration and tracking
code can be exercised without a camera. A flat textured rectangle is warped into the image with
the homography implied by the camera model; lens distortion is not rendered.
"""

from __future__ import annotations

import cv2
import numpy as np

from handoff.calib.cameras import CameraModel


def render_plane(
    canvas: np.ndarray,
    texture: np.ndarray,
    cam: CameraModel,
    base_T_plane: np.ndarray,
    size_m: tuple[float, float],
) -> np.ndarray:
    """Draw ``texture`` into ``canvas`` as a rectangle of ``size_m`` (x, y extent) at ``base_T_plane``.

    The plane frame has its origin at the texture's top-left corner, x along the texture's width
    and y along its height.
    """
    h, w = texture.shape[:2]
    corners_plane = np.array(
        [[0, 0, 0], [size_m[0], 0, 0], [size_m[0], size_m[1], 0], [0, size_m[1], 0]], dtype=np.float64
    )
    corners_base = corners_plane @ base_T_plane[:3, :3].T + base_T_plane[:3, 3]
    in_cam = corners_base @ cam.camera_T_base[:3, :3].T + cam.camera_T_base[:3, 3]
    if (in_cam[:, 2] <= 0.01).any():
        return canvas
    dst = cam.project(corners_base).astype(np.float32)
    src = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
    hom = cv2.getPerspectiveTransform(src, dst)
    out_size = (canvas.shape[1], canvas.shape[0])
    warped = cv2.warpPerspective(texture, hom, out_size, flags=cv2.INTER_AREA)
    mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), hom, out_size, flags=cv2.INTER_NEAREST)
    canvas = canvas.copy()
    canvas[mask > 0] = warped[mask > 0]
    return canvas


def blank(cam: CameraModel, value: int = 150) -> np.ndarray:
    return np.full((cam.image_size[1], cam.image_size[0]), value, dtype=np.uint8)


def add_noise(image: np.ndarray, rng: np.random.Generator, sigma: float = 2.0, blur: float = 0.8) -> np.ndarray:
    out = cv2.GaussianBlur(image, (0, 0), blur) if blur > 0 else image
    return np.clip(out.astype(np.float32) + rng.normal(0, sigma, out.shape), 0, 255).astype(np.uint8)


def pose(rotvec, translation) -> np.ndarray:
    t = np.eye(4)
    t[:3, :3] = cv2.Rodrigues(np.asarray(rotvec, dtype=np.float64))[0]
    t[:3, 3] = translation
    return t
