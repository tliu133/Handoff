"""Unit conversion between MuJoCo (radians) and the LeRobot SO-101 convention.

LeRobot's SO-101 follower reports/commands the five arm joints in degrees and the gripper as a
0-100 opening percentage (0 = closed). Datasets recorded in simulation use the same convention so
that a policy trained on real data can be evaluated in simulation and vice versa.
"""

from __future__ import annotations

import numpy as np

GRIPPER_RANGE_RAD = (-0.174533, 1.74533)
MOTOR_NAMES = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
FEATURE_NAMES = tuple(f"{m}.pos" for m in MOTOR_NAMES)


def rad_to_lerobot(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    out = np.degrees(q)
    lo, hi = GRIPPER_RANGE_RAD
    out[..., 5] = (q[..., 5] - lo) / (hi - lo) * 100.0
    return out


def lerobot_to_rad(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    out = np.radians(a)
    lo, hi = GRIPPER_RANGE_RAD
    out[..., 5] = lo + a[..., 5] / 100.0 * (hi - lo)
    return out
