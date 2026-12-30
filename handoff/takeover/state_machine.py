"""Who is driving the arm: the policy, nobody (waiting for help), or the person.

    AUTO ──alarm──▶ REQUEST ──button──▶ HUMAN ──button──▶ RETURN ──blend done──▶ AUTO
      └──────────────button (person steps in unasked)──────▲

* ``AUTO``     the policy acts.
* ``REQUEST``  the monitor raised an alarm: the arm holds its pose and the LED is on.
* ``HUMAN``    the person drives. For the first ``blend_s`` seconds the command is blended from
               the held pose to the person's command so the arm does not jump to wherever the
               leader arm happens to be.
* ``RETURN``   the person pressed the button again: blend from their last command to the
               policy's fresh plan, then continue in ``AUTO``. Alarms are ignored for
               ``cooldown_s`` afterwards because the monitor needs a few plans to settle.

The class only keeps the state and the blend weight; :mod:`handoff.takeover.session` wires it to
a robot, a policy and an operator.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np


class Mode(str, Enum):
    AUTO = "auto"
    REQUEST = "request"
    HUMAN = "human"
    RETURN = "return"


@dataclass
class TakeoverConfig:
    fps: float = 30.0
    blend_s: float = 1.0
    cooldown_s: float = 1.0
    request_timeout_s: float = 30.0  # give up waiting for the person after this long


@dataclass
class Transition:
    step: int
    mode: Mode
    reason: str


class TakeoverStateMachine:
    def __init__(self, cfg: TakeoverConfig | None = None):
        self.cfg = cfg or TakeoverConfig()
        self.reset()

    def reset(self) -> None:
        self.mode = Mode.AUTO
        self.step_count = 0
        self.mode_steps = 0  # steps spent in the current mode
        self.cooldown = 0
        self.timed_out = False
        self.requested_by = ""  # "robot" or "human" for the current / last takeover
        self.transitions: list[Transition] = []

    @property
    def blend_steps(self) -> int:
        return max(1, int(round(self.cfg.blend_s * self.cfg.fps)))

    @property
    def weight(self) -> float:
        """Blend weight of the incoming controller in HUMAN and RETURN (smooth 0 -> 1)."""
        s = float(np.clip((self.mode_steps + 1) / self.blend_steps, 0.0, 1.0))
        return s * s * (3 - 2 * s)

    @property
    def led(self) -> bool:
        return self.mode == Mode.REQUEST

    def _go(self, mode: Mode, reason: str) -> None:
        self.mode = mode
        self.mode_steps = 0
        self.transitions.append(Transition(self.step_count, mode, reason))

    def step(self, alarm: bool = False, button: bool = False) -> Mode:
        """Advance one control period. ``button`` is a press event, not the button level."""
        cfg = self.cfg
        previous = self.mode
        if self.mode == Mode.AUTO:
            self.cooldown = max(0, self.cooldown - 1)
            if button:
                self.requested_by = "human"
                self._go(Mode.HUMAN, "button")
            elif alarm and self.cooldown == 0:
                self.requested_by = "robot"
                self._go(Mode.REQUEST, "alarm")
        elif self.mode == Mode.REQUEST:
            if button:
                self._go(Mode.HUMAN, "button")
            elif self.mode_steps >= cfg.request_timeout_s * cfg.fps:
                self.timed_out = True
        elif self.mode == Mode.HUMAN:
            if button and self.mode_steps >= self.blend_steps:
                self._go(Mode.RETURN, "button")
        elif self.mode == Mode.RETURN:
            if button:  # the person changed their mind
                self._go(Mode.HUMAN, "button")
            elif self.mode_steps >= self.blend_steps:
                self.cooldown = int(round(cfg.cooldown_s * cfg.fps))
                self._go(Mode.AUTO, "blend_done")
        if self.mode == previous:
            self.mode_steps += 1
        self.step_count += 1
        return self.mode

    def mix(self, hold: np.ndarray, policy: np.ndarray | None, human: np.ndarray | None) -> np.ndarray:
        """Joint command for the current mode.

        ``hold``    pose to keep while waiting, and the start of the blend into HUMAN
        ``policy``  the policy's joint target (needed in AUTO and RETURN)
        ``human``   the person's joint target (needed in HUMAN and RETURN)
        """
        if self.mode == Mode.AUTO:
            return np.asarray(policy)
        if self.mode == Mode.REQUEST:
            return np.asarray(hold)
        w = self.weight
        if self.mode == Mode.HUMAN:
            return (1 - w) * np.asarray(hold) + w * np.asarray(human)
        return (1 - w) * np.asarray(human) + w * np.asarray(policy)
