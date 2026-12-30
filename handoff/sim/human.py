"""Synthetic "hand video" clips for the bowl task (the stand-in for filming a person).

A hand is animated kinematically: reach, pinch the object, carry it over the bowl, let go. Its 21
keypoints are projected into the two simulated front cameras, corrupted with pixel noise and
dropouts, and then pushed through the same triangulation / filtering / conversion code that real
footage goes through. What comes out are "human" episodes with the same action space as the
robot demonstrations but a different way of moving:

* the hand is about twice as fast as the scripted robot and starts from somewhere else
* it pinches the object at its centre, while the robot's TCP sits off-centre next to the fixed jaw
* an open hand and a held object map to other gripper values than the robot's commands

The noise levels per tracker are assumptions until the accuracy test in HW_TODO.md has been run:
they are placeholders for "MediaPipe-like", "HaMeR-like" and "marker-like" tracking quality.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from handoff.calib.cameras import CameraModel
from handoff.data.episode import Episode
from handoff.human_video.hand_track import (
    INDEX_MCP,
    INDEX_TIP,
    MIDDLE_MCP,
    N_KEYPOINTS,
    THUMB_TIP,
    WRIST,
    GripperPose,
    StereoHandTracker,
    hand_to_gripper,
    wrap_half_turn,
)
from handoff.human_video.to_dataset import ClipReport, ConversionConfig, Trajectory, convert
from handoff.sim.env import ZONES
from handoff.sim.expert import min_jerk
from handoff.sim.kinematics import TASK_PITCH, EEController, level_jaw_yaw
from handoff.sim.scene import BOWL_H, OBJECT_BY_NAME, SEEN_OBJECTS, SceneParams, build_model

TRACKING_SIZE = (640, 480)


@dataclass(frozen=True)
class TrackerNoise:
    pixel_sigma: float = 0.0  # keypoint noise per camera [px] (bare hand)
    dropout: float = 0.0  # probability that a camera misses the hand in a frame
    position_sigma: float = 0.0  # pose noise [m] (handheld gripper with markers)
    aperture_sigma: float = 0.0
    yaw_sigma: float = 0.0


TRACKERS = {
    "perfect": TrackerNoise(),
    "mediapipe": TrackerNoise(pixel_sigma=3.0, dropout=0.05),
    "hamer": TrackerNoise(pixel_sigma=1.5, dropout=0.03),
    "tool": TrackerNoise(position_sigma=0.001, aperture_sigma=0.0005, yaw_sigma=0.02, dropout=0.02),
}


def sim_cameras(params: SceneParams | None = None, image_size: tuple[int, int] = TRACKING_SIZE) -> list[CameraModel]:
    """Camera models of the two simulated front cameras."""
    p = params or SceneParams()
    return [
        CameraModel.from_lookat("front", p.front_cam_pos, p.cam_lookat, p.cam_fovy, image_size),
        CameraModel.from_lookat("front2", p.front2_cam_pos, p.cam_lookat, p.cam_fovy, image_size),
    ]


def hand_keypoints(center: np.ndarray, yaw: float, aperture: float, tilt: float = 0.9) -> np.ndarray:
    """A crude 21-point hand whose thumb and index tips pinch around ``center``.

    Only the two fingertips matter for the gripper pose; the other points are placed plausibly
    along the fingers so that the tracker sees a whole hand.
    """
    u = np.array([np.cos(yaw), np.sin(yaw), 0.0])  # thumb -> index
    back = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
    if back[0] < 0:  # the forearm comes from the far side of the table (larger x), away from the robot base
        back = -back
    reach = np.cos(tilt) * back + np.sin(tilt) * np.array([0.0, 0.0, 1.0])  # fingertips -> wrist
    kp = np.zeros((N_KEYPOINTS, 3))
    wrist = center + 0.16 * reach
    kp[WRIST] = wrist
    tips = {
        THUMB_TIP: center - u * aperture / 2,
        INDEX_TIP: center + u * aperture / 2,
        12: center + u * (aperture / 2 + 0.018) + 0.010 * reach,
        16: center + u * (aperture / 2 + 0.034) + 0.022 * reach,
        20: center + u * (aperture / 2 + 0.048) + 0.040 * reach,
    }
    for tip, target in tips.items():
        base = wrist + (target - wrist) * 0.45 + 0.02 * np.array([0.0, 0.0, 1.0])
        for j, s in enumerate((0.0, 0.4, 0.75, 1.0)):
            kp[tip - 3 + j] = base + s * (target - base)
    kp[INDEX_MCP], kp[MIDDLE_MCP] = kp[5], kp[9]
    return kp


@dataclass
class HandClip:
    t: np.ndarray  # (T,)
    keypoints: np.ndarray  # (T, 21, 3) ground truth in the base frame
    env: np.ndarray  # (T, 6) object and goal position
    meta: dict

    @property
    def truth(self) -> list[GripperPose]:
        return [GripperPose(*hand_to_gripper(k)) for k in self.keypoints]


def animate_hand(
    rng: np.random.Generator, zone: int | None = None, obj: str | None = None, rate_hz: float = 30.0
) -> HandClip:
    """One kinematic pick-and-place clip in a freshly sampled scene."""
    zone = int(rng.integers(len(ZONES))) if zone is None else zone
    obj = obj or str(rng.choice(SEEN_OBJECTS))
    spec = OBJECT_BY_NAME[obj]
    x0, x1, y0, y1 = ZONES[zone]
    obj_xy = np.array([rng.uniform(x0, x1), rng.uniform(y0, y1)])
    bowl = np.array(SceneParams().bowl_pos) + rng.uniform(-0.01, 0.01, 2)
    goal = np.array([bowl[0], bowl[1], BOWL_H])
    obj_yaw = rng.uniform(-np.pi, np.pi)

    yaw = level_jaw_yaw(obj_xy) + rng.normal(0, 0.2)
    if spec.geom == "box":  # pinch square to a pair of faces, as the robot does
        yaw = level_jaw_yaw(obj_xy) + (obj_yaw - level_jaw_yaw(obj_xy) + np.pi / 4) % (np.pi / 2) - np.pi / 4
    width = 2 * (spec.half_width if spec.geom != "box" else min(spec.size[0], spec.size[1]))
    open_ap = rng.uniform(0.07, 0.10)
    grasp = np.array([*obj_xy, max(spec.half_height, 0.012)])
    start = np.array([rng.uniform(0.24, 0.34), rng.uniform(-0.10, 0.12), rng.uniform(0.12, 0.20)])
    lift = grasp + [0, 0, rng.uniform(0.06, 0.09)]
    over = np.array(
        [
            bowl[0] + rng.uniform(-0.008, 0.008),
            bowl[1] + rng.uniform(-0.008, 0.008),
            BOWL_H + spec.half_height + rng.uniform(0.02, 0.04),
        ]
    )
    retreat = over + [rng.uniform(0.0, 0.04), rng.uniform(-0.02, 0.02), rng.uniform(0.05, 0.08)]
    speed = rng.uniform(0.85, 1.25)
    # (target position, duration [s], aperture at the end, arc height)
    segments = [
        (grasp + [0, 0, rng.uniform(0.04, 0.06)], 0.7, open_ap, 0.0),
        (grasp, 0.45, open_ap, 0.0),
        (grasp, 0.3, width, 0.0),
        (lift, 0.4, width, 0.0),
        (over, 0.9, width, rng.uniform(0.0, 0.03)),
        (over - [0, 0, 0.015], 0.25, width, 0.0),
        (over - [0, 0, 0.015], 0.3, open_ap, 0.0),
        (retreat, 0.5, open_ap, 0.0),
    ]
    pos, ap = start.copy(), open_ap * rng.uniform(0.6, 1.0)
    centers, apertures, held = [pos.copy()], [ap], [False]
    for i, (target, duration, ap_end, arc) in enumerate(segments):
        n = max(2, int(round(duration * speed * rate_hz)))
        p0, a0 = pos.copy(), ap
        for k in range(1, n + 1):
            s = min_jerk(k / n)
            pos = p0 + s * (target - p0) + np.array([0, 0, arc * np.sin(np.pi * k / n)])
            ap = a0 + (k / n) * (ap_end - a0)
            centers.append(pos.copy())
            apertures.append(ap)
            held.append(2 < i < 6 or (i == 2 and k == n) or (i == 6 and ap < width + 0.01))
        pos = target.copy()
    centers, apertures, held = np.array(centers), np.array(apertures), np.array(held)

    obj_pos = np.tile([*obj_xy, spec.half_height], (len(centers), 1)).astype(np.float64)
    offset = obj_pos[0] - grasp
    obj_pos[held] = centers[held] + offset
    released = np.flatnonzero(held)[-1] + 1
    rest = np.array([over[0], over[1], spec.half_height + 0.003])
    for k in range(released, len(centers)):  # short fall into the bowl
        s = min(1.0, (k - released + 1) / 5)
        obj_pos[k] = (1 - s) * obj_pos[released - 1] + s * rest
    keypoints = np.stack([hand_keypoints(c, yaw, a) for c, a in zip(centers, apertures, strict=True)])
    env = np.column_stack([obj_pos, np.tile(goal, (len(centers), 1))])
    return HandClip(np.arange(len(centers)) / rate_hz, keypoints, env, {"zone": zone, "object": obj, "sim": True})


def track_clip(
    clip: HandClip, cams: list[CameraModel], noise: TrackerNoise, rng: np.random.Generator, source: str
) -> Trajectory:
    """Run the simulated measurement: noisy 2D keypoints -> triangulation, or noisy marker poses."""
    truth = clip.truth
    if noise.position_sigma > 0 or source == "tool":
        poses = []
        for p in truth:
            if rng.random() < noise.dropout:
                poses.append(GripperPose.invalid())
                continue
            poses.append(
                GripperPose(
                    p.position + rng.normal(0, noise.position_sigma, 3),
                    wrap_half_turn(p.yaw + rng.normal(0, noise.yaw_sigma)),
                    max(p.aperture + rng.normal(0, noise.aperture_sigma), 0.0),
                )
            )
        return Trajectory.from_poses(clip.t, poses, "tool")
    tracker = StereoHandTracker(cams, [None, None])
    poses = []
    for kp in clip.keypoints:
        pixels = []
        for cam in cams:
            px = cam.project(kp) + rng.normal(0, noise.pixel_sigma, (N_KEYPOINTS, 2))
            pixels.append(None if rng.random() < noise.dropout or not cam.in_view(px).all() else px)
        poses.append(tracker.pose_from_pixels(pixels))
    return Trajectory.from_poses(clip.t, poses, "hand")


def tracking_error_mm(clip: HandClip, traj: Trajectory) -> dict[str, float]:
    """Raw per-frame error of the tracked pinch point against the animation's ground truth."""
    truth = np.stack([p.position for p in clip.truth])
    ok = traj.valid
    if not ok.any():
        return {"position_rmse_mm": float("nan"), "aperture_rmse_mm": float("nan"), "valid": 0.0}
    err = np.linalg.norm(traj.position[ok] - truth[ok], axis=1)
    ap = traj.aperture[ok] - np.array([p.aperture for p in clip.truth])[ok]
    return {
        "position_rmse_mm": float(1000 * np.sqrt((err**2).mean())),
        "aperture_rmse_mm": float(1000 * np.sqrt((ap**2).mean())),
        "valid": float(ok.mean()),
    }


def record_human_clips(
    n: int, seed: int = 0, tracker: str = "mediapipe", cfg: ConversionConfig | None = None, check_reach: bool = True
) -> tuple[list[Episode], list[ClipReport], list[dict[str, float]]]:
    """``n`` usable synthetic human episodes plus the reports and raw tracking errors of every attempt."""
    if tracker not in TRACKERS:
        raise ValueError(f"tracker must be one of {tuple(TRACKERS)}")
    rng = np.random.default_rng(seed)
    cams = sim_cameras()
    noise = TRACKERS[tracker]
    source = "tool" if tracker == "tool" else "hand"
    controller = EEController(build_model(SceneParams()), pitch=TASK_PITCH["place_in_bowl"]) if check_reach else None
    episodes, reports, errors = [], [], []
    trial = 0
    while len(episodes) < n and trial < 5 * n + 20:
        clip = animate_hand(rng, zone=trial % len(ZONES))
        trial += 1
        traj = track_clip(clip, cams, noise, rng, source)
        errors.append(tracking_error_mm(clip, traj))
        episode, report = convert(traj, cfg, controller, env=clip.env, meta={**clip.meta, "tracker": tracker})
        reports.append(report)
        if episode is not None:
            episodes.append(episode)
    return episodes, reports, errors
