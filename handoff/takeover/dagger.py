"""Learning from takeovers (HG-DAgger style).

After a round of shared-control episodes, the segments in which the person drove are added to
the training set and the policy is trained again. Only those segments are used as targets: the
policy's own actions that led up to the takeover are exactly what should not be imitated.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from handoff.data.episode import Episode
from handoff.monitor.monitor import Monitor
from handoff.policy.policy import DiffusionPolicy
from handoff.policy.train import TrainConfig, train_policy
from handoff.takeover.session import EpisodeLog


def takeover_episodes(logs: list[EpisodeLog], min_steps: int = 5) -> list[Episode]:
    """Training episodes from the logs in which a person was in control for at least ``min_steps``.

    Episodes the person gave up on are left out: what they did before giving up did not work.
    """
    return [log.to_episode("takeover") for log in logs if sum(log.labelled) >= min_steps and not log.abandoned]


@dataclass
class RoundStats:
    episodes: int
    successes: int
    takeovers: int
    robot_requests: int
    human_s: float
    labelled_s: float
    autonomous_successes: int  # succeeded without any takeover

    @property
    def takeovers_per_episode(self) -> float:
        return self.takeovers / max(self.episodes, 1)


def round_stats(logs: list[EpisodeLog]) -> RoundStats:
    return RoundStats(
        episodes=len(logs),
        successes=sum(bool(log.success) for log in logs),
        takeovers=sum(log.n_takeovers for log in logs),
        robot_requests=sum(len(log.request_steps) for log in logs),
        human_s=float(sum(log.human_s for log in logs)),
        labelled_s=float(sum(sum(log.labelled) / log.fps for log in logs)),
        autonomous_successes=sum(bool(log.success) and log.n_takeovers == 0 for log in logs),
    )


@dataclass
class Aggregate:
    """The growing training set: the original demonstrations plus every round of takeovers."""

    base: list[Episode]
    rounds: list[list[Episode]] = field(default_factory=list)

    def add_round(self, logs: list[EpisodeLog]) -> list[Episode]:
        new = takeover_episodes(logs)
        self.rounds.append(new)
        return new

    @property
    def episodes(self) -> list[Episode]:
        return self.base + [ep for r in self.rounds for ep in r]

    @property
    def takeover_s(self) -> float:
        return float(sum(ep.labelled_s for r in self.rounds for ep in r))


def retrain(
    aggregate: Aggregate,
    previous: DiffusionPolicy,
    tc: TrainConfig,
    from_scratch: bool = True,
    log=None,
) -> DiffusionPolicy:
    """Train on the aggregated data, from scratch (default) or continuing from ``previous``."""
    if from_scratch:
        return train_policy(aggregate.episodes, previous.cfg, tc, log=log)
    return train_policy(aggregate.episodes, tc=tc, init=previous, log=log)


def calibrate_monitor(
    policy: DiffusionPolicy,
    train_episodes: list[Episode],
    shadow_logs: list[EpisodeLog],
    alpha: float = 0.05,
    min_successes: int = 3,
    **monitor_kwargs,
) -> Monitor:
    """New monitor for a (re)trained policy, calibrated on its successful shadow runs.

    A policy that almost never succeeds leaves nothing to calibrate on. In that case the first
    two seconds of every run are used instead (before most failures show) and
    ``monitor.calibration_source`` says so; treat the resulting false-alarm rate as unknown.
    """
    monitor = Monitor.for_policy(policy, train_episodes, **monitor_kwargs)
    good = [log.raw_series() for log in shadow_logs if log.success and log.readings]
    monitor.calibration_source = "successful runs"
    if len(good) < min_successes:
        n = max(2, int(2.0 * shadow_logs[0].fps / monitor.n_action_steps))
        good = [{k: v[:n] for k, v in log.raw_series().items()} for log in shadow_logs if log.readings]
        monitor.calibration_source = "first 2 s of all runs (too few successes)"
    if not good:
        raise ValueError("no run to calibrate on")
    monitor.calibrate(good, alpha=alpha)
    return monitor


def equal_time_demos(demos: list[Episode], budget_s: float) -> list[Episode]:
    """As many full demonstrations as fit into ``budget_s`` seconds of human time (the control arm)."""
    out, used = [], 0.0
    for ep in demos:
        if used + ep.duration_s > budget_s:
            break
        out.append(ep)
        used += ep.duration_s
    return out


def takeovers_per_round(stats: list[RoundStats]) -> np.ndarray:
    return np.array([s.takeovers_per_episode for s in stats])
