"""Triangulation of matched image points from two or more calibrated cameras."""

from __future__ import annotations

import numpy as np

from handoff.calib.cameras import CameraModel


def triangulate(pixels: list[np.ndarray], cams: list[CameraModel]) -> tuple[np.ndarray, np.ndarray]:
    """Linear (DLT) triangulation.

    ``pixels[c]`` is (N, 2) for camera ``c``; rows with NaN are treated as "not seen". Returns the
    points (N, 3) in the base frame and the RMS reprojection error (N,) in pixels. Points seen by
    fewer than two cameras come back as NaN.
    """
    n = len(pixels[0])
    norm = []
    for px, cam in zip(pixels, cams, strict=True):
        px = np.asarray(px, dtype=np.float64)
        out = np.full((n, 2), np.nan)
        seen = np.isfinite(px).all(axis=1)
        if seen.any():
            out[seen] = cam.normalise(px[seen])
        norm.append(out)
    points = np.full((n, 3), np.nan)
    for i in range(n):
        rows = []
        for xy, cam in zip(norm, cams, strict=True):
            if not np.isfinite(xy[i]).all():
                continue
            p = cam.projection_matrix
            rows.append(xy[i, 0] * p[2] - p[0])
            rows.append(xy[i, 1] * p[2] - p[1])
        if len(rows) < 4:
            continue
        _, _, vt = np.linalg.svd(np.stack(rows))
        x = vt[-1]
        if abs(x[3]) > 1e-12:
            points[i] = x[:3] / x[3]
    return points, reprojection_error(points, pixels, cams)


def reprojection_error(points: np.ndarray, pixels: list[np.ndarray], cams: list[CameraModel]) -> np.ndarray:
    """RMS pixel distance between the observations and the reprojected points, per point."""
    n = len(points)
    sq, count = np.zeros(n), np.zeros(n)
    ok = np.isfinite(points).all(axis=1)
    for px, cam in zip(pixels, cams, strict=True):
        px = np.asarray(px, dtype=np.float64)
        seen = ok & np.isfinite(px).all(axis=1)
        if not seen.any():
            continue
        d = cam.project(points[seen]) - px[seen]
        sq[seen] += (d**2).sum(axis=1)
        count[seen] += 1
    err = np.full(n, np.nan)
    valid = count > 0
    err[valid] = np.sqrt(sq[valid] / count[valid])
    return err
