"""Batches of simulated episodes, used by the experiments and the tests."""

from __future__ import annotations

from collections.abc import Sequence

from handoff.monitor.monitor import Monitor
from handoff.policy.policy import DiffusionPolicy, PolicyRunner
from handoff.sim.env import ZONES, SO101Env
from handoff.sim.operator import ScriptedOperator
from handoff.sim.robot import SimRobot
from handoff.takeover.session import EpisodeLog, run_episode
from handoff.takeover.state_machine import TakeoverConfig, TakeoverStateMachine


def run_batch(
    env: SO101Env,
    policy: DiffusionPolicy,
    n: int,
    seed: int,
    monitor: Monitor | None = None,
    operator: ScriptedOperator | None = None,
    shadow: bool = False,
    objects: Sequence[str] | None = None,
    n_samples: int = 8,
    takeover: TakeoverConfig | None = None,
    zones: Sequence[int] | None = None,
) -> list[EpisodeLog]:
    """``n`` episodes cycling through the start zones (all four by default) and through ``objects`` if given.

    Episode i uses seed ``seed + i``, so two batches with the same seed see the same scenes.
    """
    robot = SimRobot(env)
    runner = PolicyRunner(policy, n_samples=n_samples if monitor is not None else 1)
    sm = TakeoverStateMachine(takeover or TakeoverConfig(fps=robot.fps))
    zones = tuple(zones) if zones is not None else tuple(range(len(ZONES)))
    logs = []
    for i in range(n):
        obj = objects[i % len(objects)] if objects else None
        robot.reset(seed=seed + i, zone=zones[i % len(zones)], obj=obj)
        if operator is not None:
            operator.reset()
        log = run_episode(
            robot,
            runner,
            monitor,
            operator,
            sm=sm,
            max_steps=env.max_steps,
            shadow=shadow,
            task=env.task,
            seed=seed + i,
        )
        logs.append(log)
    return logs
