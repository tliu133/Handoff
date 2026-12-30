"""From tracked gripper poses to training episodes in the shared end-effector action space.

A tracked clip is a sequence of :class:`GripperPose` with timestamps. The steps here:

1. bridge short tracking gaps, cut the clip to its longest valid stretch
2. smooth and resample to the control rate
3. convert to ``[x, y, z, yaw, grip]``: yaw relative to the robot's level-jaw direction, opening
   mapped to 0..1
4. actions are the states a short time later (a person has no "commanded" pose)
5. check every frame against the arm's reach and report what fraction would have to be dropped

Clips are rejected when too many frames were lost or too much of the motion is out of reach.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from handoff.data.episode import Episode
from handoff.human_video.filters import fill_gaps, longest_valid_run, resample, smooth
from handoff.human_video.hand_track import GripperPose, aperture_to_grip, wrap_half_turn
from handoff.sim.kinematics import YAW_LIMIT, EEController, level_jaw_yaw


@dataclass
class Trajectory:
    """Tracked gripper poses of one clip."""

    t: np.ndarray  # (T,) seconds
    position: np.ndarray  # (T, 3), NaN where tracking failed
    yaw: np.ndarray  # (T,) world yaw of the opening axis
    aperture: np.ndarray  # (T,) metres
    source: str = "hand"  # "hand" or "tool"

    @classmethod
    def from_poses(cls, t: np.ndarray, poses: list[GripperPose], source: str = "hand") -> Trajectory:
        return cls(
            np.asarray(t, dtype=np.float64),
            np.stack([p.position for p in poses]),
            np.array([p.yaw for p in poses]),
            np.array([p.aperture for p in poses]),
            source,
        )

    @property
    def valid(self) -> np.ndarray:
        return np.isfinite(self.position).all(axis=1) & np.isfinite(self.aperture) & np.isfinite(self.yaw)


@dataclass
class ConversionConfig:
    rate_hz: float = 30.0
    max_gap_s: float = 0.2  # tracking gaps up to this long are interpolated
    max_dropout: float = 0.2  # reject the clip if more of it than this was lost
    max_unreachable: float = 0.1  # reject if more of it than this is outside the arm's reach
    min_duration_s: float = 2.0
    action_shift_s: float = 0.1  # the action at t is the pose at t + shift
    aperture_open: float = 0.09
    aperture_closed: float = 0.02
    smooth_cutoff_hz: float = 2.5


@dataclass
class ClipReport:
    """Why a clip was kept or rejected; summed over a session this is the data-quality table."""

    frames: int = 0
    dropout: float = 0.0  # fraction of frames without a valid pose (before gap filling)
    duration_s: float = 0.0  # length of the stretch that was converted
    unreachable: float = 0.0  # fraction of converted frames the arm cannot reach
    max_ik_error_mm: float = 0.0
    accepted: bool = False
    reasons: list[str] = field(default_factory=list)


def unwrap_half_turn(yaw: np.ndarray) -> np.ndarray:
    """Remove jumps of pi from a yaw sequence (the opening axis has no direction)."""
    return np.unwrap(2 * np.asarray(yaw, dtype=np.float64)) / 2


def to_ee(position: np.ndarray, yaw_world: np.ndarray, aperture: np.ndarray, cfg: ConversionConfig) -> np.ndarray:
    """(T, 5) end-effector states from tracked quantities in the base frame."""
    yaw_rel = np.array([wrap_half_turn(y - level_jaw_yaw(p)) for p, y in zip(position, yaw_world, strict=True)])
    yaw_rel = np.clip(yaw_rel, -YAW_LIMIT, YAW_LIMIT)
    grip = aperture_to_grip(aperture, cfg.aperture_open, cfg.aperture_closed)
    return np.column_stack([position, yaw_rel, grip]).astype(np.float32)


def check_reach(
    ee: np.ndarray, controller: EEController, start_joints_deg: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame reachability and inverse-kinematics error [m] of an end-effector path."""
    controller.reset(start_joints_deg)
    ok, err = np.zeros(len(ee), dtype=bool), np.zeros(len(ee))
    for i, a in enumerate(ee):
        _, ok[i] = controller.to_joints(a)
        err[i] = controller.last_error
    return ok, err


def convert(
    traj: Trajectory,
    cfg: ConversionConfig | None = None,
    controller: EEController | None = None,
    start_joints_deg: np.ndarray | None = None,
    env: np.ndarray | None = None,
    task: str = "place_in_bowl",
    meta: dict | None = None,
) -> tuple[Episode | None, ClipReport]:
    """Turn one tracked clip into a "human" episode, or reject it.

    ``controller`` enables the reach check. ``env`` is an optional (T, 6) object/goal track on the
    clip's original time base (simulation); it is resampled along with the poses.
    """
    cfg = cfg or ConversionConfig()
    report = ClipReport(frames=len(traj.t))
    valid = traj.valid
    report.dropout = float(1.0 - valid.mean()) if len(valid) else 1.0
    if report.dropout > cfg.max_dropout:
        report.reasons.append(f"tracking lost in {100 * report.dropout:.0f}% of the frames")

    rate_in = (len(traj.t) - 1) / max(traj.t[-1] - traj.t[0], 1e-9) if len(traj.t) > 1 else cfg.rate_hz
    stacked = np.column_stack([traj.position, unwrap_half_turn(np.where(valid, traj.yaw, 0.0)), traj.aperture])
    stacked[~valid] = np.nan
    stacked, ok = fill_gaps(stacked, max_gap=int(round(cfg.max_gap_s * rate_in)))
    a, b = longest_valid_run(ok)
    report.duration_s = float(traj.t[b - 1] - traj.t[a]) if b > a else 0.0
    if report.duration_s < cfg.min_duration_s:
        report.reasons.append(f"only {report.duration_s:.1f} s of continuous tracking")
        return None, report

    grid, x = resample(traj.t[a:b], stacked[a:b], cfg.rate_hz)
    x = smooth(x, cfg.rate_hz, min_cutoff=cfg.smooth_cutoff_hz)
    ee = to_ee(x[:, :3], x[:, 3], x[:, 4], cfg)
    shift = max(1, int(round(cfg.action_shift_s * cfg.rate_hz)))
    action = np.concatenate([ee[shift:], np.repeat(ee[-1:], shift, axis=0)])

    if controller is not None:
        start = start_joints_deg if start_joints_deg is not None else np.array([0.0, -60.0, 35.0, 75.0, 95.0, 50.0])
        reachable, err = check_reach(ee, controller, start)
        report.unreachable = float(1.0 - reachable.mean())
        report.max_ik_error_mm = float(1000 * err.max())
        if report.unreachable > cfg.max_unreachable:
            report.reasons.append(f"{100 * report.unreachable:.0f}% of the motion is out of the arm's reach")

    env_out = None
    if env is not None:
        env_out = np.stack([np.interp(grid, traj.t, env[:, j]) for j in range(env.shape[1])], axis=1)
    report.accepted = not report.reasons
    if not report.accepted:
        return None, report
    episode = Episode(
        ee=ee,
        action=action,
        env=env_out,
        embodiment="human",
        source=traj.source,
        task=task,
        fps=cfg.rate_hz,
        meta={**(meta or {}), "dropout": report.dropout, "unreachable": report.unreachable, "t0": float(grid[0])},
    )
    return episode, report


def session_summary(reports: list[ClipReport], seconds_per_clip: float | None = None) -> dict:
    """Numbers for the data-collection table: usable clips, losses, and time per usable clip."""
    kept = [r for r in reports if r.accepted]
    out = {
        "clips": len(reports),
        "usable": len(kept),
        "mean_dropout": float(np.mean([r.dropout for r in reports])) if reports else float("nan"),
        "mean_unreachable": float(np.mean([r.unreachable for r in kept])) if kept else float("nan"),
        "mean_duration_s": float(np.mean([r.duration_s for r in kept])) if kept else float("nan"),
    }
    if seconds_per_clip is not None and kept:
        out["seconds_per_usable_clip"] = seconds_per_clip * len(reports) / len(kept)
    return out
