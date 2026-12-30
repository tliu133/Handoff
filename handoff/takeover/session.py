"""One episode of shared control: the policy acts, the monitor watches, a person can take over.

The loop only talks to the interfaces in :mod:`handoff.hardware.interface`, so it is the same
code in simulation and on the arm. Everything that happened is returned as an
:class:`EpisodeLog`, from which training data (the takeover segments) and the evaluation tables
are built.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from handoff.data.episode import Episode
from handoff.hardware.interface import NullIO, Operator, Robot, SignalIO
from handoff.monitor.monitor import Monitor, Reading
from handoff.policy.policy import PolicyRunner
from handoff.takeover.state_machine import Mode, TakeoverStateMachine


@dataclass
class EpisodeLog:
    fps: float
    task: str = ""
    modes: list[str] = field(default_factory=list)
    ee: list[np.ndarray] = field(default_factory=list)
    env: list[np.ndarray] = field(default_factory=list)
    joints: list[np.ndarray] = field(default_factory=list)
    action: list[np.ndarray] = field(default_factory=list)  # end-effector action of whoever was in control
    labelled: list[bool] = field(default_factory=list)  # person fully in control (after the blend)
    images: dict[str, list[np.ndarray]] = field(default_factory=dict)
    readings: list[Reading] = field(default_factory=list)
    embeddings: list[np.ndarray] = field(default_factory=list)
    transitions: list[tuple[int, str, str]] = field(default_factory=list)
    success: bool | None = None
    timed_out_waiting: bool = False
    abandoned: bool = False  # the person gave up during a takeover
    info: dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.modes)

    # ------------------------------------------------------------------ derived quantities
    @property
    def takeover_steps(self) -> list[tuple[int, str]]:
        """(step, "robot" | "human") for every time control passed to the person."""
        out, asked = [], False
        for step, mode, _reason in self.transitions:
            if mode == Mode.REQUEST.value:
                asked = True
            elif mode == Mode.HUMAN.value:
                out.append((step, "robot" if asked else "human"))
                asked = False
        return out

    @property
    def request_steps(self) -> list[int]:
        return [s for s, m, _ in self.transitions if m == Mode.REQUEST.value]

    @property
    def n_takeovers(self) -> int:
        return len(self.takeover_steps)

    @property
    def human_steps(self) -> int:
        return sum(m in (Mode.HUMAN.value, Mode.RETURN.value) for m in self.modes)

    @property
    def human_s(self) -> float:
        """Seconds of the person's attention: waiting to be noticed does not count, driving does."""
        return self.human_steps / self.fps

    def raw_series(self) -> dict[str, np.ndarray]:
        """Raw monitor scores per planning step, as arrays keyed by score name."""
        names = self.readings[0].raw.keys() if self.readings else ()
        return {n: np.array([r.raw[n] for r in self.readings], dtype=np.float64) for n in names}

    def plan_steps(self) -> np.ndarray:
        return np.array([r.step for r in self.readings], dtype=np.int64)

    def first_failure_step(self) -> int | None:
        """Control step of the first privileged failure label (simulation), None if there is none."""
        events = self.info.get("events") or []
        return int(events[0][0]) if events else None

    # ------------------------------------------------------------------ conversion
    def to_episode(self, source: str = "takeover") -> Episode:
        """Training episode. ``takeover`` keeps only the person's steps as targets."""
        mask = np.array(self.labelled) if source == "takeover" else np.ones(len(self), dtype=bool)
        return Episode(
            ee=np.stack(self.ee),
            action=np.stack(self.action),
            env=np.stack(self.env) if self.env else None,
            joints=np.stack(self.joints),
            mask=mask,
            images={k: np.stack(v) for k, v in self.images.items()},
            embodiment="robot",
            source=source,
            task=self.task,
            fps=self.fps,
            meta={"success": self.success, **{k: v for k, v in self.info.items() if k in ("object", "zone")}},
        )

    def summary(self) -> dict[str, Any]:
        return {
            "steps": len(self),
            "success": self.success,
            "takeovers": [list(t) for t in self.takeover_steps],
            "requests": self.request_steps,
            "human_s": self.human_s,
            "timed_out_waiting": self.timed_out_waiting,
            "abandoned": self.abandoned,
            "first_failure_step": self.first_failure_step(),
            "info": self.info,
            "plan_steps": self.plan_steps().tolist(),
            "scores": {k: v.tolist() for k, v in self.raw_series().items()},
            "alarm_value": [r.value for r in self.readings],
        }

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.summary(), default=_jsonable))


def _jsonable(x: Any) -> Any:
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    raise TypeError(type(x))


def run_episode(
    robot: Robot,
    runner: PolicyRunner,
    monitor: Monitor | None = None,
    operator: Operator | None = None,
    sm: TakeoverStateMachine | None = None,
    io: SignalIO | None = None,
    max_steps: int = 600,
    shadow: bool = False,
    done_fn: Callable[[Robot], tuple[bool, bool | None]] | None = None,
    task: str = "",
    record_images: bool = False,
    seed: int | None = None,
) -> EpisodeLog:
    """Run until the task ends, the step budget is used up, or nobody answers a request for help.

    ``shadow``   compute and log the monitor readings but never act on an alarm (used to collect
                 calibration runs and to evaluate detectors offline).
    ``done_fn``  returns (done, success) for the robot; defaults to the simulator's own check.
    """
    sm = sm or TakeoverStateMachine()
    io = io or NullIO()
    sm.reset()
    runner.reset(seed=seed)
    if monitor is not None:
        monitor.reset()
    log = EpisodeLog(fps=robot.fps, task=task)
    obs = robot.observe()
    hold = np.asarray(obs["joints"], dtype=np.float32)
    human_joints = hold
    alarm = False
    done_fn = done_fn or _sim_done

    for _ in range(max_steps):
        button = bool(operator.button(sm.mode.value, obs)) if operator is not None else False
        before = sm.mode
        mode = sm.step(alarm=alarm and not shadow, button=button)
        alarm = False
        if mode != before:
            # stop where the arm is now, not where the last (possibly bad) command pointed
            if mode == Mode.REQUEST:
                hold = np.asarray(obs["joints"], dtype=np.float32)
            elif mode == Mode.HUMAN:
                if before == Mode.AUTO:
                    hold = np.asarray(obs["joints"], dtype=np.float32)
                operator.begin(obs)
            elif mode == Mode.RETURN:
                runner.reset()  # the scene changed under the person: plan from scratch
                if monitor is not None:
                    monitor.reset()

        policy_joints = None
        action = np.asarray(obs["ee"], dtype=np.float32)
        labelled = False
        if mode in (Mode.AUTO, Mode.RETURN):
            action_p, plan = runner.act(obs)
            policy_joints, _ = robot.controller.to_joints(action_p)
            if plan is not None and monitor is not None:
                reading = monitor.update(plan)
                log.readings.append(reading)
                log.embeddings.append(plan.embedding)
                alarm = reading.alarm and mode == Mode.AUTO
            if mode == Mode.AUTO:
                action = action_p
        else:
            runner.observe(obs)
        if mode == Mode.HUMAN:
            human_joints, action = operator.command(obs)
            labelled = sm.weight >= 1.0

        joints = sm.mix(hold, policy_joints, human_joints)
        io.set_led(sm.led)

        log.modes.append(mode.value)
        log.ee.append(np.asarray(obs["ee"], dtype=np.float32))
        log.joints.append(np.asarray(obs["joints"], dtype=np.float32))
        if "env" in obs:
            log.env.append(np.asarray(obs["env"], dtype=np.float32))
        if record_images and "images" in obs:
            for cam, frame in obs["images"].items():
                log.images.setdefault(cam, []).append(frame)
        log.action.append(np.asarray(action, dtype=np.float32))
        log.labelled.append(labelled)

        robot.send(joints)
        obs = robot.observe()
        done, success = done_fn(robot)
        if done:
            log.success = success
            break
        if sm.timed_out:
            log.timed_out_waiting = True
            break
        if getattr(operator, "abandoned", False):
            log.abandoned = True
            break
    if log.success is None:
        log.success = False
    io.set_led(False)
    log.transitions = [(t.step, t.mode.value, t.reason) for t in sm.transitions]
    log.info = dict(getattr(robot, "last_info", {}) or {})
    return log


def _sim_done(robot: Robot) -> tuple[bool, bool | None]:
    info = getattr(robot, "last_info", None) or {}
    return bool(info.get("done", False)), bool(info.get("success", False))
