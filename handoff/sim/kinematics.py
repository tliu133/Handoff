"""Kinematics of the SO-101 and the end-effector action space shared by humans and the robot.

The arm has five joints, so a hand pose cannot be copied one to one. Every action in this
repository is the 5-vector

    [x, y, z, yaw, grip]

* ``x, y, z``  position of the point between the two jaws (TCP) in the robot base frame [m]
* ``yaw``      rotation of the jaws about the approach axis, measured from the pose in which the
               jaw-opening axis is horizontal; counter-clockwise seen from above [rad]
* ``grip``     jaw opening, 0 = closed, 1 = fully open

The approach direction is fixed per task to ``pitch`` radians below the horizontal: steep for
picking small objects off the table, a flatter side grasp for the tube.
:class:`EEController` turns such an action into the six joint targets of the follower arm and
back. Joint vectors use the LeRobot convention (degrees, gripper 0-100).
"""

from __future__ import annotations

import mujoco
import numpy as np

from handoff.sim.units import lerobot_to_rad, rad_to_lerobot

N_ARM = 5
ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
DEFAULT_PITCH = 0.8
TASK_PITCH = {"place_in_bowl": 1.2, "tube_in_rack": 0.8}
EE_DIM = 5
EE_NAMES = ("x", "y", "z", "yaw", "grip")
YAW_LIMIT = 1.2


PAN_AXIS_XY = np.array([0.0388353, 0.0])  # shoulder-pan axis in the base frame [m]


def level_jaw_yaw(position: np.ndarray) -> float:
    """World direction of the jaw-opening axis when the jaws are level with the TCP at ``position``.

    The arm reaches every point in a vertical plane through the pan axis; with level jaws the
    opening axis is perpendicular to that plane. End-effector yaw is measured from this direction.
    """
    radial = np.asarray(position, dtype=np.float64)[:2] - PAN_AXIS_XY
    return float(np.arctan2(radial[1], radial[0]) + np.pi / 2)


class Kinematics:
    """Forward and damped-least-squares inverse kinematics on a scratch ``MjData``."""

    def __init__(self, model: mujoco.MjModel, site: str = "tcp"):
        self.model = model
        self.data = mujoco.MjData(model)
        self.site_id = model.site(site).id
        self.qadr = np.array([model.joint(n).qposadr[0] for n in ARM_JOINTS])
        self.dadr = np.array([model.joint(n).dofadr[0] for n in ARM_JOINTS])
        self.lo = np.array([model.joint(n).range[0] for n in ARM_JOINTS])
        self.hi = np.array([model.joint(n).range[1] for n in ARM_JOINTS])
        self._jacp = np.zeros((3, model.nv))
        self._jacr = np.zeros((3, model.nv))
        self._pan_body = model.body("shoulder").id

    def site_pose(self, q_arm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """TCP position and rotation matrix for the five arm joint angles [rad]."""
        self.data.qpos[self.qadr] = q_arm
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)  # needed by mj_jacSite
        return self.data.site_xpos[self.site_id].copy(), self.data.site_xmat[self.site_id].reshape(3, 3).copy()

    def fk(self, q_arm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """TCP position and finger (approach) direction."""
        pos, rot = self.site_pose(q_arm)
        return pos, -rot[:, 2]

    def ik(
        self,
        target_pos: np.ndarray,
        pitch: float,
        q_init: np.ndarray,
        iters: int = 30,
        damping: float = 1e-4,
        rot_weight: float = 0.05,
        tol: float = 1e-4,
    ) -> tuple[np.ndarray, float]:
        """Solve for the TCP position with the fingers ``pitch`` rad below the horizontal and the
        jaw-opening axis level (5 constraints for 5 joints).

        Returns the joint angles and the remaining position error in metres.
        """
        q = np.array(q_init, dtype=np.float64)
        zhat = np.array([0.0, 0.0, 1.0])
        err_p = np.zeros(3)
        for _ in range(iters):
            pos, rot = self.site_pose(q)
            finger, jaw = -rot[:, 2], rot[:, 0]
            err_p = target_pos - pos
            # Pitch is measured in the vertical plane through the pan axis and the TCP, which
            # stays well defined when the fingers point straight down.
            radial = pos - self.data.xpos[self._pan_body]
            radial[2] = 0.0
            radial /= max(np.linalg.norm(radial), 1e-9)
            err_pitch = pitch - np.arctan2(-finger[2], finger @ radial)
            err_roll = -jaw[2]
            if np.linalg.norm(err_p) < tol and abs(err_pitch) < 1e-3 and abs(err_roll) < 1e-3:
                break
            mujoco.mj_jacSite(self.model, self.data, self._jacp, self._jacr, self.site_id)
            jr = self._jacr[:, self.dadr]
            jac = np.vstack(
                [
                    self._jacp[:, self.dadr],
                    rot_weight * np.cross(zhat, radial) @ jr,  # rotation about the plane normal changes the pitch
                    rot_weight * np.cross(jaw, zhat) @ jr,  # d/dt (jaw . z) = w . (jaw x z)
                ]
            )
            err = np.concatenate([err_p, [rot_weight * err_pitch, rot_weight * err_roll]])
            dq = jac.T @ np.linalg.solve(jac @ jac.T + damping * np.eye(5), err)
            q = np.clip(q + np.clip(dq, -0.2, 0.2), self.lo, self.hi)
        return q, float(np.linalg.norm(err_p))


class EEController:
    """Maps end-effector actions to joint targets and joint readings back to end-effector states."""

    def __init__(self, model: mujoco.MjModel, pitch: float = DEFAULT_PITCH, max_error: float = 0.004):
        self.kin = Kinematics(model)
        self.pitch = pitch
        self.max_error = max_error
        self._seed: np.ndarray | None = None
        self.last_error = 0.0

    def reset(self, joints_deg: np.ndarray) -> None:
        """Seed the solver with the current joint reading."""
        self._seed = lerobot_to_rad(np.asarray(joints_deg, dtype=np.float64))[:N_ARM].copy()

    def ee_state(self, joints_deg: np.ndarray) -> np.ndarray:
        """End-effector state ``[x, y, z, yaw, grip]`` of a joint reading."""
        q = lerobot_to_rad(np.asarray(joints_deg, dtype=np.float64))
        pos, rot = self.kin.site_pose(q[:N_ARM])
        finger, jaw = -rot[:, 2], rot[:, 0]
        level = np.cross(finger, [0.0, 0.0, 1.0])
        norm = np.linalg.norm(level)
        if norm < 1e-6:  # fingers vertical: measure the yaw against the world x axis instead
            level, norm = np.array([1.0, 0.0, 0.0]), 1.0
        level /= norm
        up = np.cross(finger, level)
        yaw = -np.arctan2(jaw @ up, jaw @ level)
        yaw = (yaw + np.pi / 2) % np.pi - np.pi / 2  # the two jaws are interchangeable
        return np.array([*pos, yaw, joints_deg[5] / 100.0], dtype=np.float32)

    def to_joints(self, ee: np.ndarray) -> tuple[np.ndarray, bool]:
        """Joint targets for an end-effector action.

        The second value is False when the position is out of reach by more than ``max_error``;
        the returned joints are then the closest pose the solver found.
        """
        if self._seed is None:
            raise RuntimeError("call reset() with the current joint reading first")
        ee = np.asarray(ee, dtype=np.float64)
        yaw = float(np.clip(ee[3], -YAW_LIMIT, YAW_LIMIT))
        target, seed, best = ee[:3].copy(), self._seed, None
        for _ in range(3):
            q, _ = self.kin.ik(target, self.pitch, seed)
            q6 = np.concatenate([q, [0.0]])
            q6[4] = np.clip(q6[4] + yaw, self.kin.lo[4], self.kin.hi[4])
            # the TCP sits slightly off the roll axis, so rolling the wrist moves it: correct for that
            miss = ee[:3] - self.kin.site_pose(q6[:N_ARM])[0]
            err = float(np.linalg.norm(miss))
            if best is None or err < best[0]:
                best = (err, q, q6)
            if err < 2e-4 or err > 0.02:
                break
            target, seed = target + miss, q
        err, q, q6 = best
        self.last_error = err
        if err <= self.max_error:  # an unreachable target must not drag the seed into a bad pose
            self._seed = q
        joints = rad_to_lerobot(q6)
        joints[5] = 100.0 * float(np.clip(ee[4], 0.0, 1.0))
        return joints.astype(np.float32), err <= self.max_error
