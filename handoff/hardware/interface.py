"""Interfaces between the control loop and the things it talks to.

The takeover loop only uses these, so the same code runs against MuJoCo, against mocks in the
tests and against the real arm.
"""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np

from handoff.sim.kinematics import EEController


class Robot(Protocol):
    """A follower arm. Joint vectors are six values in the LeRobot convention (deg, gripper 0-100)."""

    fps: float
    controller: EEController

    def observe(self) -> dict[str, Any]:
        """Current observation: ``joints``, ``ee`` and optionally ``env`` / ``images``."""

    def send(self, joints_deg: np.ndarray) -> None:
        """Command joint targets and wait for the next control period."""


class Operator(Protocol):
    """The person (or a scripted stand-in) who can take over.

    An operator may also expose ``abandoned``; when it turns True the episode ends as a failure.
    """

    def button(self, mode: str, obs: dict[str, Any]) -> bool:
        """True on the control step in which the takeover button was pressed."""

    def begin(self, obs: dict[str, Any]) -> None:
        """Called once when control passes to the operator."""

    def command(self, obs: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        """Joint targets and the matching end-effector action while the operator is in control."""


class SignalIO(Protocol):
    """LED and push button next to the robot."""

    def set_led(self, on: bool) -> None: ...

    def button_pressed(self) -> bool:
        """True once per physical press (edge, already debounced)."""

    def close(self) -> None: ...


class NullIO:
    """Remembers the LED state and never reports a press."""

    def __init__(self) -> None:
        self.led = False
        self.led_history: list[bool] = []

    def set_led(self, on: bool) -> None:
        self.led = bool(on)
        self.led_history.append(self.led)

    def button_pressed(self) -> bool:
        return False

    def close(self) -> None:
        pass
