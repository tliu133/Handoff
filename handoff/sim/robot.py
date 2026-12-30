"""The simulated arm behind the :class:`handoff.hardware.interface.Robot` interface."""

from __future__ import annotations

from typing import Any

import numpy as np

from handoff.sim.env import SO101Env


class SimRobot:
    def __init__(self, env: SO101Env):
        self.env = env
        self.fps = 1.0 / env.dt
        self.controller = env.controller
        self._obs: dict[str, Any] | None = None
        self.last_info: dict[str, Any] = {}

    def reset(self, **kwargs) -> dict[str, Any]:
        self._obs = self.env.reset(**kwargs)
        self.last_info = self.env.info(False, False)
        return self._obs

    def observe(self) -> dict[str, Any]:
        if self._obs is None:
            raise RuntimeError("reset() the robot first")
        return self._obs

    def send(self, joints_deg: np.ndarray) -> None:
        self._obs, self.last_info = self.env.step(joints_deg)
