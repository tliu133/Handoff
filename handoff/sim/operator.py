"""Simulated person for the takeover loop, built on the scripted expert.

Behaviour that can be switched on:

``watch``            steps in unasked when something has visibly gone wrong (uses the simulator's
                     failure labels, after a reaction delay), like a supervisor who is paying attention
``dismiss_false_alarms``  when asked for help while nothing is wrong, hands control straight back
``handback``         "recover": give control back once the object is safely in the gripper (or the
                     task is finished); "finish": complete the task before handing back
"""

from __future__ import annotations

from typing import Any

import numpy as np

from handoff.sim.env import SO101Env
from handoff.sim.expert import ScriptedExpert
from handoff.takeover.state_machine import Mode


class ScriptedOperator:
    def __init__(
        self,
        env: SO101Env,
        rng: np.random.Generator | None = None,
        reaction_steps: tuple[int, int] = (8, 20),
        handback: str = "recover",
        watch: bool = False,
        dismiss_false_alarms: bool = False,
        min_steps: int = 20,
        blend_steps: int = 30,
        give_up_steps: int = 15,
    ):
        if handback not in ("recover", "finish"):
            raise ValueError(handback)
        self.env = env
        self.rng = rng or np.random.default_rng()
        self.expert = ScriptedExpert(env, self.rng)
        self.reaction_steps = reaction_steps
        self.handback = handback
        self.watch = watch
        self.dismiss_false_alarms = dismiss_false_alarms
        self.min_steps = min_steps
        self.blend_steps = blend_steps
        self.give_up_steps = give_up_steps
        self.reset()

    def reset(self) -> None:
        """Call at the start of every episode."""
        self._due: int | None = None
        self._steps = 0
        self._started = False
        self._dismiss = False
        self._needed_grasp = False
        self._intervened_for: set[str] = set()
        self._unreachable = 0
        self.abandoned = False  # gave up on the episode (the object ended up where the arm cannot go)

    def _something_wrong(self) -> str | None:
        for _, name in self.env.info(False, False)["events"]:
            if name != "timeout" and name not in self._intervened_for:
                return name
        return None

    def _countdown(self) -> bool:
        if self._due is None:
            self._due = int(self.rng.integers(self.reaction_steps[0], self.reaction_steps[1] + 1))
        self._due -= 1
        if self._due <= 0:
            self._due = None
            return True
        return False

    def button(self, mode: str, obs: dict[str, Any]) -> bool:
        if mode == Mode.AUTO.value:
            if self.watch and self._something_wrong():
                if self._countdown():
                    self._intervened_for.add(self._something_wrong())
                    return True
            return False
        if mode == Mode.REQUEST.value:
            if self._countdown():
                wrong = self._something_wrong()
                self._dismiss = self.dismiss_false_alarms and wrong is None
                if wrong:
                    self._intervened_for.add(wrong)
                return True
            return False
        if mode == Mode.HUMAN.value:
            if self._steps < self.blend_steps:
                return False
            if self._dismiss:
                return True
            if self._steps - self.blend_steps < self.min_steps:
                return False
            if self.expert.finished:
                return True
            secured = self.env.held() and self.env.object_pos()[2] > self.env._start_z + 0.03
            return self.handback == "recover" and self._needed_grasp and secured
        return False

    def _object_in_reach(self) -> bool:
        env = self.env
        if env.held():
            return True
        target = env.object_pos() + np.array([0.0, 0.0, 0.02])
        _, err = env.controller.kin.ik(target, env.controller.pitch, env.joint_pos_rad()[:5])
        return err < 0.01

    def begin(self, obs: dict[str, Any]) -> None:
        self._steps = 0
        self._started = False
        self._needed_grasp = not self.env.held()
        # a person looks first: if the object has left the workspace there is nothing to take over for
        self.abandoned = not self._object_in_reach()

    def command(self, obs: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        self._steps += 1
        if self._steps <= self.blend_steps or self._dismiss:
            # while the command is still being blended in, just hold the current pose
            return np.asarray(obs["joints"], dtype=np.float32), np.asarray(obs["ee"], dtype=np.float32)
        if not self._started:
            self.expert.reset()
            self._started = True
        action = self.expert.act()
        joints, ok = self.env.controller.to_joints(action)
        if ok:
            self._unreachable = 0
            return joints, action
        # A leader arm cannot ask for a pose outside the workspace: what gets recorded is the pose
        # the arm was actually driven towards. A person also stops trying after a moment.
        self._unreachable += 1
        if self._unreachable >= self.give_up_steps:
            self.abandoned = True
        return joints, self.env.controller.ee_state(joints).astype(np.float32)
