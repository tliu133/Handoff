"""Scripted operator that stands in for the human in simulation.

It plays two roles: it "teleoperates" the demonstrations, and it takes over when the robot asks
for help. For the second role the program is planned from whatever state the scene is in when
:meth:`ScriptedExpert.reset` is called: if the object is already in the gripper it only finishes
the transport, otherwise it (re)grasps first. It reads object poses from the simulator the way a
person uses their eyes. Timing and waypoint heights vary per episode.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from handoff.sim.env import SO101Env
from handoff.sim.scene import BOWL_H, OBJECT_BY_NAME

GRIP_CLOSED = 0.0
MAX_GRASP_ATTEMPTS = 3
FIXED_JAW_OFFSET = 0.0095  # distance from the TCP to the gripping face of the fixed jaw [m]


def min_jerk(s: float) -> float:
    s = float(np.clip(s, 0.0, 1.0))
    return 10 * s**3 - 15 * s**4 + 6 * s**5


class ScriptedExpert:
    def __init__(self, env: SO101Env, rng: np.random.Generator | None = None, noise: float = 1.0):
        self.env = env
        self.rng = rng or np.random.default_rng()
        self.noise = noise
        self._gen: Iterator[np.ndarray] | None = None
        self._ee = np.zeros(5)
        self._speed = 1.0
        self._grasp_yaw = 0.0
        self._releasing = False
        self.finished = False

    # ------------------------------------------------------------------ public API
    def reset(self) -> None:
        """Plan from the current state of the scene."""
        self._ee = self.env.controller.ee_state(self.env.joints_deg()).astype(np.float64)
        self._speed = 1.0 + self.noise * self.rng.uniform(-0.15, 0.25)
        self.finished = False
        self._gen = self._program()

    def act(self) -> np.ndarray:
        """Next end-effector action ``[x, y, z, yaw, grip]``."""
        if self._gen is None:
            raise RuntimeError("call reset() first")
        try:
            return next(self._gen).astype(np.float32)
        except StopIteration:
            self.finished = True
            return self._ee.astype(np.float32)

    # ------------------------------------------------------------------ primitives
    def _jit(self, scale: float) -> float:
        return float(self.noise * self.rng.uniform(-scale, scale))

    def _move(self, pos, duration: float, grip: float | None = None, yaw: float | None = None) -> Iterator[np.ndarray]:
        """Minimum-jerk straight line of the TCP; the gripper interpolates linearly."""
        n = max(2, int(round(duration * self._speed / self.env.dt)))
        p0, y0, g0 = self._ee[:3].copy(), self._ee[3], self._ee[4]
        pos = np.asarray(pos, dtype=float)
        for i in range(1, n + 1):
            self._ee[:3] = p0 + min_jerk(i / n) * (pos - p0)
            if grip is not None:
                self._ee[4] = g0 + (i / n) * (grip - g0)
            if yaw is not None:
                self._ee[3] = y0 + min_jerk(i / n) * (yaw - y0)
            yield self._ee.copy()

    def _hold(self, duration: float, grip: float | None = None) -> Iterator[np.ndarray]:
        yield from self._move(self._ee[:3], duration, grip=grip)

    def _jaw_axis(self, pos: np.ndarray) -> np.ndarray:
        """Jaw-opening direction (fixed jaw towards moving jaw) with the TCP at ``pos``."""
        kin = self.env.controller.kin
        q, _ = kin.ik(pos, self.env.controller.pitch, self.env.joint_pos_rad()[:5])
        return kin.site_pose(q)[1][:, 0]

    def _open_width(self) -> float:
        if self.env.task == "tube_in_rack":
            return 0.45
        return float(np.clip(0.30 + 12.0 * OBJECT_BY_NAME[self.env.object].half_width, 0.4, 0.8))

    # ------------------------------------------------------------------ programs
    def _program(self) -> Iterator[np.ndarray]:
        """Grasp (again) whenever the object is not in the gripper, then place it."""
        env = self.env
        for attempt in range(MAX_GRASP_ATTEMPTS):
            if self._done():
                return
            if not (env.held() and env.object_pos()[2] > 0.02):
                yield from self._grasp(retry=attempt > 0)
                if not env.held():
                    continue
            place = self._place_in_bowl() if env.task == "place_in_bowl" else self._place_in_rack()
            for action in place:
                yield action
                if not env.held() and not self._releasing and not self._done():
                    break  # dropped on the way: start over

    def _done(self) -> bool:
        env = self.env
        if env.task == "place_in_bowl":
            return env.in_bowl() and not env.held()
        return bool(env.info(False, False)["stages"]["insert"])

    def _grasp(self, retry: bool) -> Iterator[np.ndarray]:
        env = self.env
        self._releasing = False
        obj = env.object_pos()
        top = env.object_top_z()
        if env.task == "tube_in_rack":
            z = top - 0.022 + self._jit(0.004)
        else:
            z = max(top - 0.012 + self._jit(0.002), 0.016)
        grasp = np.array([obj[0], obj[1], z])
        if env.task == "place_in_bowl":
            # The TCP sits 9.5 mm from the fixed jaw. Shift it so that the fixed jaw clears the
            # object on the way down; the moving jaw then pushes the object against it.
            spec = OBJECT_BY_NAME[env.object]
            jaw = self._jaw_axis(grasp)
            yaw, half_w = 0.0, spec.half_width
            if spec.geom == "box":  # turn the jaws square to the nearest pair of faces
                jaw_yaw = np.arctan2(jaw[1], jaw[0])
                yaw = (env.object_yaw() - jaw_yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4
                faces_x = abs(np.cos(env.object_yaw() - jaw_yaw - yaw)) > 0.7
                half_w = spec.size[0] if faces_x else spec.size[1]
                jaw = np.array([np.cos(jaw_yaw + yaw), np.sin(jaw_yaw + yaw), 0.0])
            self._grasp_yaw = yaw + self._jit(0.05)
            grasp = grasp - jaw * (half_w + 0.004 - FIXED_JAW_OFFSET)
        clear = max(self._ee[2], top + 0.05)
        if retry or np.linalg.norm(self._ee[:2] - obj[:2]) > 0.02:
            yield from self._hold(0.3, grip=self._open_width())
            if self._ee[2] < clear - 0.005:  # back off upwards before moving sideways
                yield from self._move([self._ee[0], self._ee[1], clear], 0.5)
        above = grasp + [0, 0, 0.05 + self._jit(0.01)]
        dist = np.linalg.norm(above - self._ee[:3])
        yield from self._move(
            above, float(np.clip(dist / 0.12, 0.5, 1.4)), grip=self._open_width(), yaw=self._grasp_yaw
        )
        yield from self._move(grasp, 0.9)
        yield from self._hold(0.5, grip=GRIP_CLOSED)
        yield from self._hold(0.2)
        yield from self._move(grasp + [0, 0, 0.06 + self._jit(0.008)], 0.8)

    def _carry_target(self, target_obj: np.ndarray) -> np.ndarray:
        """Commanded TCP that brings the (possibly slipped) object to ``target_obj``."""
        return self._ee[:3] + (target_obj - self.env.object_pos())

    def _place_in_bowl(self) -> Iterator[np.ndarray]:
        env = self.env
        bowl = env.body_pos("bowl")
        half_h = OBJECT_BY_NAME[env.object].half_height
        if self._ee[2] < BOWL_H + 0.05:
            yield from self._move([self._ee[0], self._ee[1], BOWL_H + 0.07], 0.5)
        over = np.array(
            [bowl[0] + self._jit(0.008), bowl[1] + self._jit(0.008), BOWL_H + half_h + 0.03 + self._jit(0.008)]
        )
        dist = np.linalg.norm(over - env.object_pos())
        yield from self._move(self._carry_target(over), float(np.clip(dist / 0.12, 0.6, 1.8)))
        yield from self._move(self._carry_target(over - [0, 0, 0.02]), 0.4)
        self._releasing = True
        yield from self._hold(0.4, grip=self._open_width())
        yield from self._move(self._ee[:3] + [-0.02, 0, 0.05], 0.7)
        yield from self._hold(0.4)

    def _place_in_rack(self) -> Iterator[np.ndarray]:
        env = self.env
        hole = env.site_pos("hole_top")

        def tcp_for_bottom(target_bottom: np.ndarray) -> np.ndarray:
            return self._ee[:3] + (target_bottom - env.site_pos("tube_bottom"))

        above = hole + [self._jit(0.004), self._jit(0.004), 0.03 + self._jit(0.006)]
        yield from self._move(tcp_for_bottom(above), 1.6)
        yield from self._move(tcp_for_bottom(hole + [0, 0, 0.012]), 0.7)
        yield from self._hold(0.15)
        yield from self._move(tcp_for_bottom(hole + [0, 0, -0.012]), 0.5)
        yield from self._move(tcp_for_bottom(np.array([hole[0], hole[1], 0.006])), 0.9)
        self._releasing = True
        yield from self._hold(0.4, grip=0.45)
        yield from self._move(self._ee[:3] + [-0.03, 0, 0.05], 0.8)
        yield from self._hold(0.5)


def rollout_expert(env: SO101Env, expert: ScriptedExpert, **reset_kwargs) -> tuple[list[dict], list[np.ndarray], dict]:
    """Run one scripted episode. Returns (observations, end-effector actions, final info)."""
    obs = env.reset(**reset_kwargs)
    expert.reset()
    observations, actions = [], []
    info = env.info(False, False)
    while not info["done"]:
        action = expert.act()
        observations.append(obs)
        actions.append(action)
        obs, info = env.step_ee(action)
    return observations, actions, info
