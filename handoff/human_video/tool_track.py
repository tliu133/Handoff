"""Tracking of the handheld gripper with ArUco markers.

The handheld gripper is a printed copy of the SO-101 jaws on a handle. Markers on its body give
the pose, one marker on each jaw gives the opening. The marker layout lives in
``configs/handheld_gripper.yaml``; the tool frame has its origin between the jaws (the TCP),
x along the opening direction and z along the fingers.

With two cameras every marker corner seen by both is triangulated and the tool pose is the rigid
transform that best maps the layout onto those points. That is far better conditioned in depth
than a single-camera PnP, which is only used as a fallback when one camera loses the tool.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import yaml

from handoff.calib.cameras import CameraModel
from handoff.human_video.hand_track import GripperPose, wrap_half_turn
from handoff.human_video.triangulate import triangulate

TOOL_DICT = cv2.aruco.DICT_4X4_50
DEFAULT_LAYOUT = Path("configs/handheld_gripper.yaml")


def marker_corners(center, x_axis, y_axis, size: float) -> np.ndarray:
    """Four corners (top-left, top-right, bottom-right, bottom-left as OpenCV orders them) of a square
    marker with the given centre, in-plane axes and edge length."""
    c, x, y = (np.asarray(v, dtype=np.float64) for v in (center, x_axis, y_axis))
    x, y = x / np.linalg.norm(x), y / np.linalg.norm(y)
    h = size / 2
    return np.stack([c - h * x + h * y, c + h * x + h * y, c + h * x - h * y, c - h * x - h * y])


@dataclass
class ToolModel:
    """Marker layout of the handheld gripper in the tool frame."""

    body: dict[int, np.ndarray]  # marker id -> 4 x 3 corner positions
    jaw_ids: tuple[int, int] = (10, 11)
    jaw_marker_size: float = 0.015
    jaw_closed_distance: float = 0.030  # distance between the two jaw-marker centres with the jaws closed [m]
    marker_sizes: dict[int, float] = field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: Path | str = DEFAULT_LAYOUT) -> ToolModel:
        d = yaml.safe_load(Path(path).read_text())
        body, sizes = {}, {}
        for m in d["body_markers"]:
            body[int(m["id"])] = marker_corners(m["center"], m["x_axis"], m["y_axis"], m["size"])
            sizes[int(m["id"])] = float(m["size"])
        jaw = d["jaw_markers"]
        return cls(body, tuple(jaw["ids"]), float(jaw["size"]), float(jaw["closed_distance"]), sizes)


def detect_markers(image: np.ndarray) -> dict[int, np.ndarray]:
    """Marker id -> 4 x 2 corner pixels."""
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(TOOL_DICT), params)
    corners, ids, _ = detector.detectMarkers(gray)
    if ids is None:
        return {}
    return {int(i): c.reshape(4, 2).astype(np.float64) for i, c in zip(ids.ravel(), corners, strict=True)}


def rigid_fit(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, float]:
    """Least-squares rigid transform T with dst ~ T src (Kabsch). Returns (4x4, RMS residual)."""
    cs, cd = src.mean(0), dst.mean(0)
    u, _, vt = np.linalg.svd((src - cs).T @ (dst - cd))
    d = np.sign(np.linalg.det(vt.T @ u.T))
    rot = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    t = np.eye(4)
    t[:3, :3] = rot
    t[:3, 3] = cd - rot @ cs
    res = dst - (src @ rot.T + t[:3, 3])
    return t, float(np.sqrt((res**2).sum(axis=1).mean()))


class ToolTracker:
    def __init__(self, cams: list[CameraModel], model: ToolModel, max_fit_error: float = 0.004):
        self.cams, self.model = cams, model
        self.max_fit_error = max_fit_error

    # ------------------------------------------------------------------ pose
    def _stereo_pose(self, detections: list[dict[int, np.ndarray]]) -> tuple[np.ndarray, float] | None:
        src, pix = [], [[] for _ in self.cams]
        for marker_id, corners in self.model.body.items():
            if sum(marker_id in d for d in detections) < 2:
                continue
            src.append(corners)
            for c, d in enumerate(detections):
                pix[c].append(d.get(marker_id, np.full((4, 2), np.nan)))
        if not src:
            return None
        points, _ = triangulate([np.concatenate(p) for p in pix], self.cams)
        src = np.concatenate(src)
        ok = np.isfinite(points).all(axis=1)
        if ok.sum() < 4:
            return None
        pose, residual = rigid_fit(src[ok], points[ok])
        return (pose, residual) if residual <= self.max_fit_error else None

    def _mono_pose(self, detections: list[dict[int, np.ndarray]]) -> tuple[np.ndarray, float] | None:
        best = None
        for cam, det in zip(self.cams, detections, strict=True):
            ids = [i for i in self.model.body if i in det]
            if not ids:
                continue
            obj = np.concatenate([self.model.body[i] for i in ids])
            img = np.concatenate([det[i] for i in ids])
            flag = cv2.SOLVEPNP_IPPE if len(ids) == 1 else cv2.SOLVEPNP_ITERATIVE
            ok, rvec, tvec = cv2.solvePnP(obj, img, cam.camera_matrix, cam.dist_coeffs, flags=flag)
            if not ok:
                continue
            proj, _ = cv2.projectPoints(obj, rvec, tvec, cam.camera_matrix, cam.dist_coeffs)
            err = float(np.sqrt(((proj.reshape(-1, 2) - img) ** 2).sum(axis=1).mean()))
            cam_T_tool = np.eye(4)
            cam_T_tool[:3, :3] = cv2.Rodrigues(rvec)[0]
            cam_T_tool[:3, 3] = tvec.ravel()
            if best is None or len(ids) > best[2] or (len(ids) == best[2] and err < best[1]):
                best = (cam.base_T_camera @ cam_T_tool, err, len(ids))
        return None if best is None else (best[0], best[1])

    def tool_pose(self, detections: list[dict[int, np.ndarray]]) -> tuple[np.ndarray, str] | None:
        """base_T_tool and how it was obtained ("stereo" or "mono")."""
        stereo = self._stereo_pose(detections)
        if stereo is not None:
            return stereo[0], "stereo"
        mono = self._mono_pose(detections)
        return None if mono is None else (mono[0], "mono")

    # ------------------------------------------------------------------ opening
    def aperture(self, detections: list[dict[int, np.ndarray]]) -> float:
        """Jaw opening from the distance between the two jaw markers (NaN if either is not triangulated)."""
        centers = []
        for marker_id in self.model.jaw_ids:
            pix = [
                d[marker_id].mean(0, keepdims=True) if marker_id in d else np.full((1, 2), np.nan) for d in detections
            ]
            point, _ = triangulate(pix, self.cams)
            centers.append(point[0])
        if not np.isfinite(centers).all():
            return float("nan")
        return float(max(np.linalg.norm(centers[0] - centers[1]) - self.model.jaw_closed_distance, 0.0))

    # ------------------------------------------------------------------ per frame
    def pose_from_detections(self, detections: list[dict[int, np.ndarray]]) -> GripperPose:
        found = self.tool_pose(detections)
        if found is None:
            return GripperPose.invalid()
        pose, _ = found
        x_axis = pose[:3, 0]
        return GripperPose(
            pose[:3, 3].copy(), wrap_half_turn(np.arctan2(x_axis[1], x_axis[0])), self.aperture(detections)
        )

    def track(self, frames: list[np.ndarray], frame_index: int = 0) -> GripperPose:
        return self.pose_from_detections([detect_markers(f) for f in frames])
