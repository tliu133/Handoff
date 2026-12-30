"""The real SO-101 follower and leader arms through LeRobot.

Nothing here is imported by the simulation code. It needs ``pip install -e .[robot]`` and the
arms on the desk; see HW_TODO.md for what has to be checked on the hardware.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from handoff.calib.cameras import CameraModel, load_cameras
from handoff.hardware.interface import SignalIO
from handoff.human_video.masking import policy_image
from handoff.sim.kinematics import TASK_PITCH, EEController
from handoff.sim.scene import SceneParams, build_model
from handoff.sim.units import FEATURE_NAMES

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "robot.yaml"


def load_config(path: Path | str = DEFAULT_CONFIG) -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text())


def image_settings(
    cfg: dict[str, Any], cameras_yaml: Path | str
) -> tuple[tuple[int, int] | None, float, dict[str, CameraModel]]:
    """(size, mask radius, camera models) for policy images; the models are empty without a calibration."""
    spec = cfg.get("policy_image")
    if not spec:
        return None, 0.0, {}
    radius = float(spec.get("mask_radius_m", 0.0))
    models: dict[str, CameraModel] = {}
    if radius > 0:
        if not Path(cameras_yaml).exists():
            raise FileNotFoundError(f"{cameras_yaml} is needed to mask the gripper; calibrate the cameras first")
        models = load_cameras(cameras_yaml, tuple(cfg.get("cameras", {})))
    return (int(spec["width"]), int(spec["height"])), radius, models


def _controller(task: str) -> EEController:
    """The same kinematic model as in simulation; only used for FK / IK, never stepped."""
    return EEController(build_model(SceneParams(task=task)), pitch=TASK_PITCH[task])


class SO101Robot:
    """Follower arm plus cameras behind the :class:`handoff.hardware.interface.Robot` interface."""

    def __init__(
        self,
        config: dict[str, Any] | Path | str = DEFAULT_CONFIG,
        task: str = "place_in_bowl",
        cameras_yaml: Path | str = DEFAULT_CONFIG.parent / "cameras.yaml",
    ):
        self.cfg = config if isinstance(config, dict) else load_config(config)
        self._image_size, self._mask_radius, self._cam_models = image_settings(self.cfg, cameras_yaml)
        self.fps = float(self.cfg["control"]["fps"])
        self.task = task
        self.controller = _controller(task)
        self.max_step_deg = float(self.cfg["control"].get("max_step_deg", 6.0))
        self._robot = None
        self._last_tick = 0.0
        self._obs: dict[str, Any] | None = None
        self.last_info: dict[str, Any] = {}

    def connect(self) -> None:
        from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
        from lerobot.robots.so_follower import SO101FollowerConfig, SOFollower

        cams = {name: OpenCVCameraConfig(**c) for name, c in self.cfg.get("cameras", {}).items()}
        r = self.cfg["follower"]
        self._robot = SOFollower(SO101FollowerConfig(port=r["port"], id=r["id"], cameras=cams))
        self._robot.connect()
        self._obs = self._read()
        self.controller.reset(self._obs["joints"])

    def disconnect(self) -> None:
        if self._robot is not None:
            self._robot.disconnect()
            self._robot = None

    def _read(self) -> dict[str, Any]:
        raw = self._robot.get_observation()
        joints = np.array([raw[k] for k in FEATURE_NAMES], dtype=np.float32)
        obs: dict[str, Any] = {"joints": joints, "ee": self.controller.ee_state(joints).astype(np.float32)}
        images = {
            name: self._prepare(name, np.asarray(raw[name]), obs["ee"][:3])
            for name in self.cfg.get("cameras", {})
            if name in raw
        }
        if images:
            obs["images"] = images
        return obs

    def _prepare(self, name: str, image: np.ndarray, tcp: np.ndarray) -> np.ndarray:
        if self._image_size is None:
            return image
        return policy_image(image, self._image_size, self._cam_models.get(name), tcp, self._mask_radius)

    def observe(self) -> dict[str, Any]:
        if self._obs is None:
            raise RuntimeError("connect() the robot first")
        return self._obs

    def send(self, joints_deg: np.ndarray) -> None:
        target = limit_step(np.asarray(joints_deg, dtype=np.float32), self._obs["joints"], self.max_step_deg)
        self._robot.send_action({k: float(v) for k, v in zip(FEATURE_NAMES, target, strict=True)})
        wait = self._last_tick + 1.0 / self.fps - time.perf_counter()
        if wait > 0:
            time.sleep(wait)
        self._last_tick = time.perf_counter()
        self._obs = self._read()


def limit_step(target: np.ndarray, current: np.ndarray, max_step_deg: float) -> np.ndarray:
    """Clamp how far a single command may move each arm joint. The gripper is left alone."""
    out = np.array(target, dtype=np.float32)
    out[:5] = current[:5] + np.clip(out[:5] - current[:5], -max_step_deg, max_step_deg)
    return out


class LeaderArmOperator:
    """The person holding the leader arm, behind the Operator interface.

    The button on the takeover box both takes and hands back control. While the person is in
    control the follower tracks the leader; the action stored for training is the end-effector
    pose the leader is asking for, which is what the policy has to learn to output.
    """

    def __init__(self, leader, io: SignalIO, controller: EEController):
        self.leader = leader
        self.io = io
        self.controller = controller

    @classmethod
    def from_config(cls, cfg: dict[str, Any], io: SignalIO, controller: EEController) -> LeaderArmOperator:
        from lerobot.teleoperators.so_leader import SO101LeaderConfig, SOLeader

        leader = SOLeader(SO101LeaderConfig(port=cfg["leader"]["port"], id=cfg["leader"]["id"]))
        leader.connect()
        return cls(leader, io, controller)

    def read_leader(self) -> np.ndarray:
        raw = self.leader.get_action()
        return np.array([raw[k] for k in FEATURE_NAMES], dtype=np.float32)

    def button(self, mode: str, obs: dict[str, Any]) -> bool:
        return self.io.button_pressed()

    def begin(self, obs: dict[str, Any]) -> None:
        pass

    def command(self, obs: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        joints = self.read_leader()
        action = self.controller.ee_state(joints).astype(np.float32)
        return joints, action

    def close(self) -> None:
        self.leader.disconnect()
