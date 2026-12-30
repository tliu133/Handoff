"""MuJoCo scenes for the two HandOff tasks.

``place_in_bowl``  pick a small object and drop it into a bowl (task 1). Every object of the
                   catalogue is part of the model; the inactive ones are parked off the table,
                   so switching objects between episodes does not need a recompile.
``tube_in_rack``   insert a test tube into a rack (task 2, tighter tolerances).

The scene is generated from :class:`SceneParams` so that tests and experiments can change
friction, object sizes and camera poses. Lengths are metres, angles radians.
"""

from __future__ import annotations

import argparse
import dataclasses
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

ASSET_DIR = Path(__file__).parent / "assets"
JOINT_NAMES = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
TASKS = ("place_in_bowl", "tube_in_rack")

# Physics at 480 Hz, control at 30 Hz (the rate of the real recording loop).
SIM_TIMESTEP = 1.0 / 480.0
CONTROL_HZ = 30
N_SUBSTEPS = 16

BOWL_R, BOWL_H = 0.045, 0.026
PARK_X = 1.5  # inactive objects wait here, far outside the workspace


@dataclass(frozen=True)
class ObjectSpec:
    """A graspable object. ``size`` follows the MuJoCo convention of its geom type."""

    name: str
    geom: str  # box | cylinder | sphere
    size: tuple[float, ...]
    mass: float = 0.02
    friction: float = 1.0
    rgba: str = "0.8 0.2 0.2 1"
    seen: bool = True  # False: held out, only used to provoke failures

    @property
    def half_height(self) -> float:
        if self.geom == "box":
            return self.size[2]
        if self.geom == "cylinder":
            return self.size[1]
        return self.size[0]

    @property
    def half_width(self) -> float:
        return max(self.size[0], self.size[1]) if self.geom == "box" else self.size[0]


# Five training objects and three held-out ones (bigger, rounder, or taller than anything seen).
OBJECTS: tuple[ObjectSpec, ...] = (
    ObjectSpec("cube", "box", (0.012, 0.012, 0.012), rgba="0.85 0.2 0.2 1"),
    ObjectSpec("block", "box", (0.010, 0.016, 0.011), rgba="0.2 0.45 0.85 1"),
    ObjectSpec("cylinder", "cylinder", (0.012, 0.014), rgba="0.2 0.7 0.3 1"),
    ObjectSpec("cap", "cylinder", (0.015, 0.009), rgba="0.9 0.75 0.15 1"),
    ObjectSpec("post", "box", (0.009, 0.009, 0.018), rgba="0.6 0.3 0.75 1"),
    ObjectSpec("big_cube", "box", (0.019, 0.019, 0.016), mass=0.05, rgba="0.95 0.5 0.1 1", seen=False),
    ObjectSpec("ball", "sphere", (0.015,), mass=0.03, friction=0.5, rgba="0.1 0.8 0.8 1", seen=False),
    ObjectSpec("tall_peg", "cylinder", (0.0075, 0.028), rgba="0.9 0.9 0.9 1", seen=False),
)
OBJECT_BY_NAME = {o.name: o for o in OBJECTS}
SEEN_OBJECTS = tuple(o.name for o in OBJECTS if o.seen)
UNSEEN_OBJECTS = tuple(o.name for o in OBJECTS if not o.seen)


@dataclass
class SceneParams:
    task: str = "place_in_bowl"

    # robot servo model (defaults follow the official SO-101 MJCF)
    joint_damping: float = 0.60
    joint_frictionloss: float = 0.052
    joint_armature: float = 0.028
    kp: float = 998.22
    kv: float = 2.731
    forcerange: float = 3.35

    # place_in_bowl
    bowl_pos: tuple[float, float] = (0.25, 0.10)

    # tube_in_rack
    tube_radius: float = 0.0085
    tube_length: float = 0.100
    tube_mass: float = 0.015
    rack_pos: tuple[float, float] = (0.26, 0.105)
    rack_height: float = 0.045
    rack_n_holes: int = 3
    rack_hole_pitch: float = 0.034
    rack_hole_size: float = 0.021
    rack_target_hole: int = 1
    holder_pos: tuple[float, float] = (0.23, -0.09)
    holder_socket_size: float = 0.0195
    holder_height: float = 0.022

    # contact
    pad_friction: float = 1.5
    object_friction_scale: float = 1.0

    # cameras: two fixed front cameras (the stereo pair used for hand tracking) and a wrist camera
    front_cam_pos: tuple[float, float, float] = (0.66, -0.16, 0.36)
    front2_cam_pos: tuple[float, float, float] = (0.66, 0.20, 0.34)
    cam_lookat: tuple[float, float, float] = (0.25, 0.0, 0.03)
    cam_fovy: float = 50.0
    image_width: int = 96
    image_height: int = 96

    def copy(self) -> SceneParams:
        return dataclasses.replace(self)


def look_at_xyaxes(pos, target) -> str:
    """MuJoCo camera ``xyaxes`` for a camera at ``pos`` looking at ``target`` with world z up."""
    pos, target = np.asarray(pos, float), np.asarray(target, float)
    fwd = target - pos
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    return " ".join(f"{v:.5f}" for v in (*right, *up))


def _ring_xml(name: str, pos, r_in: float, height: float, rgba: str) -> str:
    """Open container with an octagonal wall made of boxes (there is no hollow-cylinder primitive)."""
    wall, n = 0.0015, 8
    seg_half = (r_in + 2 * wall) * np.tan(np.pi / n)
    geoms = [f'<geom class="obj" type="cylinder" pos="0 0 0.0015" size="{r_in + 2 * wall:.5f} 0.0015" rgba="{rgba}"/>']
    for i in range(n):
        a = 2 * np.pi * i / n
        cx, cy = (r_in + wall) * np.cos(a), (r_in + wall) * np.sin(a)
        geoms.append(
            f'<geom class="obj" type="box" pos="{cx:.5f} {cy:.5f} {height / 2:.5f}" euler="0 0 {a:.5f}" '
            f'size="{wall} {seg_half:.5f} {height / 2:.5f}" rgba="{rgba}"/>'
        )
    return f"""
    <body name="{name}" pos="{pos[0]} {pos[1]} 0">
      {" ".join(geoms)}
      <site name="{name}_center" pos="0 0 {height:.5f}" size="0.002"/>
    </body>"""


def _object_xml(o: ObjectSpec, index: int, p: SceneParams) -> str:
    size = " ".join(f"{s:.5f}" for s in o.size)
    fr = o.friction * p.object_friction_scale
    # rolling friction keeps the ball from wandering off while it waits to be picked up
    extra = ' condim="6"' if o.geom == "sphere" else ""
    return f"""
    <body name="obj_{o.name}" pos="{PARK_X} {0.1 * index:.3f} {o.half_height + 0.001:.5f}">
      <freejoint name="obj_{o.name}_free"/>
      <geom name="obj_{o.name}" class="obj" type="{o.geom}" size="{size}" mass="{o.mass}" rgba="{o.rgba}"
            friction="{fr:.3f} 0.01 0.0005"{extra}/>
    </body>"""


def _rack_xml(p: SceneParams) -> str:
    """Rack = bottom plate plus a top plate with a row of square holes, built from bars."""
    n, pitch, s, h = p.rack_n_holes, p.rack_hole_pitch, p.rack_hole_size, p.rack_height
    bar, wall, top_t = (pitch - s) / 2, 0.006, 0.003
    half_len, half_w = n * pitch / 2, s / 2 + 2 * wall
    col = 'rgba="0.15 0.35 0.7 1"'
    geoms = [f'<geom class="obj" type="box" pos="0 0 0.0015" size="{half_len} {half_w} 0.0015" {col}/>']
    for sign in (-1, 1):
        geoms.append(
            f'<geom class="obj" type="box" pos="0 {sign * (s / 2 + wall):.5f} {h - top_t:.5f}" '
            f'size="{half_len} {wall} {top_t}" {col}/>'
        )
    for i in range(n + 1):
        x = -half_len + i * pitch
        inner = 0 < i < n
        hw = bar if inner else bar / 2
        xc = x if inner else x + (bar / 2 if i == 0 else -bar / 2)
        geoms.append(
            f'<geom class="obj" type="box" pos="{xc:.5f} 0 {h - top_t:.5f}" size="{hw:.5f} {s / 2:.5f} {top_t}" {col}/>'
        )
    for sx in (-1, 1):
        geoms.append(
            f'<geom class="obj" type="box" pos="{sx * (half_len - 0.002):.5f} 0 {h / 2:.5f}" '
            f'size="0.002 {half_w} {h / 2:.5f}" {col}/>'
        )
    x0 = (p.rack_target_hole - (n - 1) / 2) * pitch
    return f"""
    <body name="rack" pos="{p.rack_pos[0]} {p.rack_pos[1]} 0">
      {" ".join(geoms)}
      <site name="hole_top" pos="{x0:.5f} 0 {h}" size="0.003" rgba="1 0 0 1"/>
    </body>"""


def _holder_xml(p: SceneParams) -> str:
    s, h, w = p.holder_socket_size, p.holder_height, 0.005
    col = 'rgba="0.5 0.5 0.5 1"'
    geoms = [f'<geom class="obj" type="box" pos="0 0 0.0015" size="0.02 0.02 0.0015" {col}/>']
    for sx, sy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        px, py = sx * (s / 2 + w), sy * (s / 2 + w)
        hx, hy = (w, s / 2 + 2 * w) if sx else (s / 2, w)
        geoms.append(
            f'<geom class="obj" type="box" pos="{px:.5f} {py:.5f} {h / 2:.5f}" '
            f'size="{hx:.5f} {hy:.5f} {h / 2:.5f}" {col}/>'
        )
    return f"""
    <body name="holder" pos="{p.holder_pos[0]} {p.holder_pos[1]} 0">
      {" ".join(geoms)}
    </body>"""


def _tube_xml(p: SceneParams) -> str:
    half = p.tube_length / 2 - p.tube_radius
    z0 = 0.003 + p.tube_length / 2 + 0.001
    return f"""
    <body name="tube" pos="{p.holder_pos[0]} {p.holder_pos[1]} {z0:.5f}">
      <freejoint name="tube_free"/>
      <geom name="tube" class="obj" type="capsule" size="{p.tube_radius} {half:.5f}" mass="{p.tube_mass}"
            rgba="0.9 0.9 0.95 1" friction="{p.object_friction_scale:.3f} 0.01 0.0005"/>
      <site name="tube_bottom" pos="0 0 {-p.tube_length / 2:.5f}" size="0.002"/>
      <site name="tube_top" pos="0 0 {p.tube_length / 2:.5f}" size="0.002"/>
    </body>"""


def _joint_range(robot_xml: str, joint: str) -> str:
    i = robot_xml.index(f'name="{joint}"')
    j = robot_xml.index('range="', i) + len('range="')
    return robot_xml[j : robot_xml.index('"', j)]


def build_scene_xml(p: SceneParams | None = None) -> str:
    p = p or SceneParams()
    if p.task not in TASKS:
        raise ValueError(f"unknown task {p.task!r}; expected one of {TASKS}")
    robot = (ASSET_DIR / "so101_body.xml").read_text()
    actuators = "\n".join(
        f'    <position name="{n}" joint="{n}" kp="{p.kp}" kv="{p.kv}" '
        f'forcerange="-{p.forcerange} {p.forcerange}" ctrlrange="{_joint_range(robot, n)}"/>'
        for n in JOINT_NAMES
    )
    if p.task == "place_in_bowl":
        objects = _ring_xml("bowl", p.bowl_pos, BOWL_R, BOWL_H, "0.85 0.85 0.8 1")
        objects += "".join(_object_xml(o, i, p) for i, o in enumerate(OBJECTS))
    else:
        objects = _rack_xml(p) + _holder_xml(p) + _tube_xml(p)
    cams = "\n".join(
        f'    <camera name="{name}" pos="{pos[0]} {pos[1]} {pos[2]}" '
        f'xyaxes="{look_at_xyaxes(pos, p.cam_lookat)}" fovy="{p.cam_fovy}"/>'
        for name, pos in (("front", p.front_cam_pos), ("front2", p.front2_cam_pos))
    )
    return f"""<mujoco model="so101_{p.task}">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{SIM_TIMESTEP}" integrator="implicitfast" cone="elliptic" impratio="10"/>
  <size memory="20M"/>
  <visual>
    <global offwidth="{max(640, p.image_width)}" offheight="{max(480, p.image_height)}"/>
    <headlight ambient="0.45 0.45 0.45" diffuse="0.5 0.5 0.5" specular="0 0 0"/>
  </visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.82 0.8 0.76" rgb2="0.78 0.76 0.72" width="256" height="256"/>
    <material name="table" texture="grid" texrepeat="6 6" reflectance="0"/>
  </asset>
  <default>
    <default class="so101">
      <joint damping="{p.joint_damping}" frictionloss="{p.joint_frictionloss}" armature="{p.joint_armature}"/>
      <default class="arm_col"><geom contype="2" conaffinity="1" rgba="1 0.82 0.12 1" friction="0.6 0.005 0.0001"/></default>
      <default class="pad"><geom contype="2" conaffinity="1" rgba="0.2 0.2 0.2 1" condim="4"
        friction="{p.pad_friction} 0.02 0.0005" solref="0.004 1" solimp="0.95 0.99 0.001"/></default>
    </default>
    <default class="obj"><geom contype="1" conaffinity="1" friction="1 0.005 0.0001" condim="4"
      solref="0.004 1" solimp="0.95 0.99 0.001"/></default>
  </default>
  <worldbody>
    <light pos="0.2 0 1.2" dir="0 0 -1" diffuse="0.6 0.6 0.6" castshadow="false"/>
    <geom name="table" type="plane" size="3 3 0.05" material="table" contype="1" conaffinity="1" friction="0.8 0.005 0.0001"/>
{cams}
    {robot}
    {objects}
  </worldbody>
  <actuator>
{actuators}
  </actuator>
</mujoco>
"""


def build_model(p: SceneParams | None = None) -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_string(build_scene_xml(p))


def main() -> None:
    ap = argparse.ArgumentParser(description="Write a task scene as MJCF (handy for the MuJoCo viewer).")
    ap.add_argument("--task", default="place_in_bowl", choices=TASKS)
    ap.add_argument("--out", type=Path, default=Path("scene.xml"))
    args = ap.parse_args()
    xml = build_scene_xml(SceneParams(task=args.task))
    mujoco.MjModel.from_xml_string(xml)
    args.out.write_text(xml)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
