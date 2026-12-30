"""Simulated SO-101 workcell.

The environment is commanded with joint targets in the LeRobot convention (degrees, gripper
0-100), exactly like the real follower arm, and :meth:`SO101Env.step_ee` accepts the
end-effector actions that policies and operators produce.

Observations
    ``joints``  6 measured joint positions
    ``ee``      end-effector state ``[x, y, z, yaw, grip]`` computed from the joints
    ``env``     object position (3) and goal position (3); privileged, simulation only
    ``images``  dict of uint8 renders when ``render_images`` is set

Each episode records which task stage was reached and the first sign of a failure (dropped
object, missed grasp, object knocked away), which the failure-detection experiments use as
ground truth.
"""

from __future__ import annotations

from typing import Any

import mujoco
import numpy as np

from handoff.sim.kinematics import TASK_PITCH, EEController
from handoff.sim.scene import (
    BOWL_H,
    BOWL_R,
    CONTROL_HZ,
    JOINT_NAMES,
    N_SUBSTEPS,
    OBJECT_BY_NAME,
    OBJECTS,
    PARK_X,
    SEEN_OBJECTS,
    SceneParams,
    build_model,
)
from handoff.sim.units import lerobot_to_rad, rad_to_lerobot

HOME_QPOS = np.array([-0.041, -1.129, 0.668, 1.26, 1.62, 0.6])  # seed for the home pose
HOME_TCP = np.array([0.20, 0.0, 0.13])  # the episode starts with the TCP here, at the task's approach pitch
ENV_DIM = 6
TASK_STAGES = {
    "place_in_bowl": ("grasp", "transport", "release"),
    "tube_in_rack": ("grasp", "transport", "align", "insert"),
}
# Four start zones (x_min, x_max, y_min, y_max) of the object, as in the evaluation protocol.
ZONES = [
    (0.215, 0.26, -0.165, -0.10),
    (0.26, 0.305, -0.165, -0.10),
    (0.215, 0.26, -0.10, -0.035),
    (0.26, 0.305, -0.10, -0.035),
]
FAILURE_EVENTS = ("missed_grasp", "drop", "knocked", "timeout")


class SO101Env:
    def __init__(
        self,
        task: str = "place_in_bowl",
        params: SceneParams | None = None,
        episode_s: float = 20.0,
        render_images: bool = False,
        cameras: tuple[str, ...] = ("front", "wrist"),
        goal_noise: float = 0.01,
        pitch: float | None = None,
    ):
        self.params = (params or SceneParams()).copy()
        self.params.task = task
        self.task = task
        self.stages = TASK_STAGES[task]
        self.render_images = render_images
        self.cameras = cameras
        self.goal_noise = goal_noise
        self.max_steps = int(round(episode_s * CONTROL_HZ))
        self.dt = 1.0 / CONTROL_HZ

        self.model = build_model(self.params)
        self.data = mujoco.MjData(self.model)
        self.controller = EEController(self.model, pitch=TASK_PITCH[task] if pitch is None else pitch)
        q_home, _ = self.controller.kin.ik(HOME_TCP, self.controller.pitch, HOME_QPOS[:5], iters=200)
        self.home_qpos = np.concatenate([q_home, HOME_QPOS[5:]])
        self._renderer: mujoco.Renderer | None = None
        m = self.model
        self._qadr = np.array([m.joint(n).qposadr[0] for n in JOINT_NAMES])
        self._ctrl_lo, self._ctrl_hi = m.actuator_ctrlrange[:, 0].copy(), m.actuator_ctrlrange[:, 1].copy()
        self._pad_geoms = {m.geom("fixed_jaw_pad").id, m.geom("moving_jaw_pad").id}
        self._nominal_body_pos = m.body_pos.copy()
        self._obj_geoms = {o.name: m.geom(f"obj_{o.name}").id for o in OBJECTS} if task == "place_in_bowl" else {}

        self.rng = np.random.default_rng()
        self.zone = 0
        self.object = SEEN_OBJECTS[0] if task == "place_in_bowl" else "tube"
        self._body = "tube" if task == "tube_in_rack" else f"obj_{self.object}"
        self._t = 0
        self._flags: dict[str, bool] = {}
        self._events: list[tuple[int, str]] = []
        self._success_steps = 0
        self._start_xy = np.zeros(2)
        self._start_z = 0.0
        self._was_near = False

    # ------------------------------------------------------------------ state queries
    def joint_pos_rad(self) -> np.ndarray:
        return self.data.qpos[self._qadr].copy()

    def joints_deg(self) -> np.ndarray:
        return rad_to_lerobot(self.joint_pos_rad()).astype(np.float32)

    def site_pos(self, name: str) -> np.ndarray:
        return self.data.site(name).xpos.copy()

    def body_pos(self, name: str) -> np.ndarray:
        return self.data.body(name).xpos.copy()

    def object_pos(self) -> np.ndarray:
        return self.body_pos(self._body)

    def object_top_z(self) -> float:
        if self.task == "tube_in_rack":
            return float(self.site_pos("tube_top")[2])
        return float(self.object_pos()[2] + OBJECT_BY_NAME[self.object].half_height)

    def object_yaw(self) -> float:
        """Rotation of the object about the vertical axis."""
        rot = self.data.body(self._body).xmat.reshape(3, 3)
        return float(np.arctan2(rot[1, 0], rot[0, 0]))

    def goal_pos(self) -> np.ndarray:
        return self.site_pos("hole_top" if self.task == "tube_in_rack" else "bowl_center")

    def held(self) -> bool:
        """True while both jaw pads touch the object."""
        b = self.model.body(self._body).id
        touching = set()
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            if g1 in self._pad_geoms and self.model.geom_bodyid[g2] == b:
                touching.add(g1)
            elif g2 in self._pad_geoms and self.model.geom_bodyid[g1] == b:
                touching.add(g2)
        return len(touching) == 2

    def in_bowl(self) -> bool:
        p, bowl = self.object_pos(), self.body_pos("bowl")
        return bool(np.linalg.norm(p[:2] - bowl[:2]) < BOWL_R and p[2] < BOWL_H + 0.02)

    # ------------------------------------------------------------------ reset
    def reset(
        self,
        seed: int | None = None,
        zone: int | None = None,
        obj: str | None = None,
        obj_xy: tuple[float, float] | None = None,
    ) -> dict[str, Any]:
        """Start an episode. ``obj`` picks the object of ``place_in_bowl`` (random seen one by default)."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        rng, m, d = self.rng, self.model, self.data
        mujoco.mj_resetData(m, d)
        m.body_pos[:] = self._nominal_body_pos
        self.zone = int(rng.integers(len(ZONES))) if zone is None else int(zone)
        x0, x1, y0, y1 = ZONES[self.zone]
        ox, oy = (rng.uniform(x0, x1), rng.uniform(y0, y1)) if obj_xy is None else obj_xy
        jitter = rng.uniform(-self.goal_noise, self.goal_noise, 2)

        if self.task == "place_in_bowl":
            self.object = obj or str(rng.choice(SEEN_OBJECTS))
            spec = OBJECT_BY_NAME[self.object]
            self._body = f"obj_{self.object}"
            m.body_pos[m.body("bowl").id, :2] = np.array(self.params.bowl_pos) + jitter
            for i, o in enumerate(OBJECTS):
                adr = m.joint(f"obj_{o.name}_free").qposadr[0]
                d.qpos[adr : adr + 3] = (PARK_X, 0.1 * i, o.half_height + 0.001)
                # parked objects float without contacts so that they cost no solver time
                active = o.name == self.object
                g, b = self._obj_geoms[o.name], m.body(f"obj_{o.name}").id
                m.geom_contype[g] = m.geom_conaffinity[g] = int(active)
                m.body_gravcomp[b] = 0.0 if active else 1.0
            adr = m.joint(f"obj_{self.object}_free").qposadr[0]
            yaw = rng.uniform(-np.pi, np.pi)
            d.qpos[adr : adr + 3] = (ox, oy, spec.half_height + 0.001)
            d.qpos[adr + 3 : adr + 7] = (np.cos(yaw / 2), 0, 0, np.sin(yaw / 2))
        else:
            self.object, self._body = "tube", "tube"
            m.body_pos[m.body("holder").id, :2] = (ox, oy)
            m.body_pos[m.body("rack").id, :2] = np.array(self.params.rack_pos) + jitter / 2
            adr = m.joint("tube_free").qposadr[0]
            d.qpos[adr : adr + 2] = (ox, oy)

        home = self.home_qpos + np.concatenate([rng.uniform(-0.03, 0.03, 5), [0.0]])
        d.qpos[self._qadr] = home
        d.ctrl[:] = home
        mujoco.mj_forward(m, d)
        mujoco.mj_step(m, d, N_SUBSTEPS * 6)  # let the objects settle

        self._t = 0
        self._flags = dict.fromkeys(self.stages, False)
        self._events = []
        self._success_steps = 0
        self._start_xy = self.object_pos()[:2].copy()
        self._start_z = float(self.object_pos()[2])
        self._was_near = False
        self.controller.reset(self.joints_deg())
        return self.observe()

    # ------------------------------------------------------------------ step
    def step(self, joints_deg: np.ndarray) -> tuple[dict[str, Any], dict[str, Any]]:
        """Apply joint targets for one control period. Returns (observation, info)."""
        ctrl = np.clip(lerobot_to_rad(np.asarray(joints_deg, dtype=np.float64)), self._ctrl_lo, self._ctrl_hi)
        self.data.ctrl[:] = ctrl
        mujoco.mj_step(self.model, self.data, N_SUBSTEPS)
        self._t += 1
        success = self._update_stages()
        self._success_steps = self._success_steps + 1 if success else 0
        self._update_events()
        done_ok = self._success_steps >= 5  # the final state has to hold for five control steps
        timeout = self._t >= self.max_steps and not done_ok
        if timeout:
            self._add_event("timeout")
        return self.observe(), self.info(done_ok, done_ok or timeout)

    def step_ee(self, ee: np.ndarray) -> tuple[dict[str, Any], dict[str, Any]]:
        joints, _ = self.controller.to_joints(ee)
        return self.step(joints)

    def _update_stages(self) -> bool:
        f = self._flags
        obj, held = self.object_pos(), self.held()
        lifted = obj[2] > self._start_z + 0.015
        if held and lifted:
            f["grasp"] = True
        if self.task == "place_in_bowl":
            bowl = self.body_pos("bowl")
            if f["grasp"] and lifted and np.linalg.norm(obj[:2] - bowl[:2]) < BOWL_R:
                f["transport"] = True
            placed = self.in_bowl() and not held
            if f["transport"] and placed:
                f["release"] = True
            return bool(placed and f["transport"])
        bottom, hole = self.site_pos("tube_bottom"), self.site_pos("hole_top")
        dxy = float(np.linalg.norm(bottom[:2] - hole[:2]))
        if f["grasp"] and lifted and dxy < 0.04:
            f["transport"] = True
        in_hole = dxy < self.params.rack_hole_size / 2 and bottom[2] < hole[2] - 0.004
        if f["transport"] and in_hole:
            f["align"] = True
        upright = self.data.body("tube").xmat.reshape(3, 3)[2, 2] > 0.9
        seated = in_hole and bottom[2] < 0.012 and upright and not held
        if f["align"] and seated:
            f["insert"] = True
        return bool(seated and f["align"])

    def _add_event(self, name: str) -> None:
        if name not in [e for _, e in self._events]:
            self._events.append((self._t, name))

    def _update_events(self) -> None:
        """Privileged failure labels: the first one marks the moment the episode went wrong."""
        f = self._flags
        obj, tcp = self.object_pos(), self.site_pos("tcp")
        held = self.held()
        grip = float(self.joints_deg()[5]) / 100.0
        done = f[self.stages[-1]]
        if not f["grasp"]:
            near = np.linalg.norm(tcp[:2] - obj[:2]) < 0.03 and tcp[2] < self.object_top_z() + 0.02
            self._was_near = self._was_near or bool(near)
            # the jaws closed on nothing and the arm is leaving without the object
            if self._was_near and grip < 0.08 and not held and tcp[2] > self.object_top_z() + 0.04:
                self._add_event("missed_grasp")
            moved = np.linalg.norm(obj[:2] - self._start_xy) > 0.04
            tipped = self.task == "tube_in_rack" and self.data.body("tube").xmat.reshape(3, 3)[2, 2] < 0.7
            if (moved or tipped) and not held:
                self._add_event("knocked")
        elif not done and not held:
            resting = obj[2] < self._start_z + 0.008
            if self.task == "place_in_bowl":
                lost = resting and not self.in_bowl()
            else:
                bottom, hole = self.site_pos("tube_bottom"), self.site_pos("hole_top")
                lost = np.linalg.norm(bottom[:2] - hole[:2]) > self.params.rack_hole_size and obj[2] < 0.04
            if lost:
                self._add_event("drop")

    def failure_step(self) -> str:
        """First stage that was not reached."""
        for s in self.stages:
            if not self._flags[s]:
                return s
        return self.stages[-1]

    def info(self, success: bool, done: bool) -> dict[str, Any]:
        return {
            "success": bool(success),
            "done": bool(done),
            "t": self._t,
            "zone": self.zone,
            "object": self.object,
            "stages": dict(self._flags),
            "failure_step": "" if success else self.failure_step(),
            "events": list(self._events),
            "held": self.held(),
        }

    # ------------------------------------------------------------------ observation
    def env_state(self) -> np.ndarray:
        return np.concatenate([self.object_pos(), self.goal_pos()]).astype(np.float32)

    def observe(self) -> dict[str, Any]:
        joints = self.joints_deg()
        obs: dict[str, Any] = {
            "joints": joints,
            "ee": self.controller.ee_state(joints),
            "env": self.env_state(),
        }
        if self.render_images:
            obs["images"] = {cam: self.render(cam) for cam in self.cameras}
        return obs

    def render(self, camera: str = "front", width: int | None = None, height: int | None = None) -> np.ndarray:
        w, h = width or self.params.image_width, height or self.params.image_height
        if self._renderer is None or (self._renderer.width, self._renderer.height) != (w, h):
            if self._renderer is not None:
                self._renderer.close()
            self._renderer = mujoco.Renderer(self.model, height=h, width=w)
        self._renderer.update_scene(self.data, camera)
        return self._renderer.render().copy()

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
