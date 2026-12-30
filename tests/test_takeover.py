import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from handoff.data.episode import save_episodes
from handoff.hardware.interface import NullIO
from handoff.monitor.monitor import Monitor
from handoff.policy.policy import PolicyConfig, PolicyRunner
from handoff.policy.train import TrainConfig, train_policy
from handoff.sim.demos import record_robot_demos
from handoff.sim.env import SO101Env
from handoff.sim.operator import ScriptedOperator
from handoff.sim.robot import SimRobot
from handoff.sim.runs import run_batch
from handoff.takeover.dagger import Aggregate, calibrate_monitor, equal_time_demos, round_stats
from handoff.takeover.predictor import FailurePredictor, PredictorConfig, plan_examples, real_takeover_steps
from handoff.takeover.session import run_episode
from handoff.takeover.state_machine import Mode, TakeoverConfig, TakeoverStateMachine

ROOT = Path(__file__).resolve().parents[1]


def test_robot_asks_person_takes_over_and_returns():
    sm = TakeoverStateMachine(TakeoverConfig(fps=10, blend_s=0.5, cooldown_s=0.3))
    assert sm.step() == Mode.AUTO and not sm.led
    assert sm.step(alarm=True) == Mode.REQUEST and sm.led
    assert sm.step(alarm=True) == Mode.REQUEST  # waits as long as nobody answers
    assert sm.step(button=True) == Mode.HUMAN and not sm.led
    assert sm.requested_by == "robot"
    # the button is ignored until the blend into human control is complete
    assert sm.step(button=True) == Mode.HUMAN
    for _ in range(5):
        sm.step()
    assert sm.step(button=True) == Mode.RETURN
    modes = [sm.step(alarm=True) for _ in range(6)]
    assert modes[-1] == Mode.AUTO and Mode.REQUEST not in modes
    # alarms are ignored during the cool-down, then honoured again
    seen = [sm.step(alarm=True) for _ in range(4)]
    assert seen[0] == Mode.AUTO and seen[-1] == Mode.REQUEST
    assert [t.mode for t in sm.transitions] == [Mode.REQUEST, Mode.HUMAN, Mode.RETURN, Mode.AUTO, Mode.REQUEST]


def test_person_can_step_in_unasked_and_cancel_the_return():
    sm = TakeoverStateMachine(TakeoverConfig(fps=10, blend_s=0.2))
    assert sm.step(button=True) == Mode.HUMAN and sm.requested_by == "human"
    sm.step()
    sm.step()
    assert sm.step(button=True) == Mode.RETURN
    assert sm.step(button=True) == Mode.HUMAN


def test_request_times_out():
    sm = TakeoverStateMachine(TakeoverConfig(fps=10, request_timeout_s=0.5))
    sm.step(alarm=True)
    for _ in range(10):
        sm.step()
    assert sm.mode == Mode.REQUEST and sm.timed_out


def test_blend_is_continuous():
    """The joint command never jumps by more than a fraction of the gap between the two controllers."""
    sm = TakeoverStateMachine(TakeoverConfig(fps=30, blend_s=1.0))
    hold, policy, human = np.zeros(6), np.full(6, 10.0), np.full(6, 40.0)
    sm.step(alarm=True)
    commands = [sm.mix(hold, policy, human)]
    sm.step(button=True)
    for _ in range(45):
        commands.append(sm.mix(hold, policy, human))
        sm.step()
    assert np.allclose(commands[-1], human)
    sm.step(button=True)
    while sm.mode == Mode.RETURN:
        commands.append(sm.mix(hold, policy, human))
        sm.step()
    commands.append(sm.mix(hold, policy, human))
    assert np.allclose(commands[-1], policy)
    jumps = np.abs(np.diff(np.stack(commands), axis=0)).max(axis=1)
    assert jumps.max() < 0.06 * 40.0


@pytest.fixture(scope="module")
def trained():
    """A deliberately weak policy (few demos, few steps) so that it needs help."""
    episodes = record_robot_demos(12, seed=0)
    cfg = PolicyConfig(cond_dim=64, unet_dims=(32, 64))
    policy = train_policy(episodes, cfg, TrainConfig(steps=400, batch_size=64), log=None)
    return policy, episodes


@pytest.mark.slow
def test_shadow_run_logs_scores_without_acting(trained):
    policy, episodes = trained
    env = SO101Env()
    robot = SimRobot(env)
    monitor = Monitor.for_policy(policy, episodes)
    monitor.loc = dict.fromkeys(("spread", "embed", "consistency"), 0.0)
    monitor.scale = dict.fromkeys(("spread", "embed", "consistency"), 1e-3)
    monitor.threshold = -1.0  # everything is an alarm
    robot.reset(seed=1, zone=0)
    log = run_episode(robot, PolicyRunner(policy, n_samples=4), monitor, shadow=True, max_steps=80, seed=0)
    assert len(log) == 80 and set(log.modes) == {"auto"}
    assert len(log.readings) == 10 and all(r.alarm for r in log.readings)
    assert log.n_takeovers == 0 and log.human_s == 0.0
    series = log.raw_series()
    assert set(series) == {"spread", "embed", "consistency"} and len(series["spread"]) == 10
    assert log.plan_steps().tolist() == list(range(0, 80, 8))


@pytest.mark.slow
def test_takeover_loop_in_simulation(trained):
    """Alarm on the first plan: the robot must stop, light the LED, hand over, and get the task done."""
    policy, episodes = trained
    env = SO101Env()
    robot = SimRobot(env)
    monitor = Monitor.for_policy(policy, episodes)
    monitor.loc = dict.fromkeys(("spread", "embed", "consistency"), 0.0)
    monitor.scale = dict.fromkeys(("spread", "embed", "consistency"), 1e-3)
    monitor.threshold = -1.0
    operator = ScriptedOperator(env, np.random.default_rng(0), handback="finish")
    io = NullIO()
    robot.reset(seed=3, zone=2, obj="cube")
    operator.reset()
    log = run_episode(robot, PolicyRunner(policy, n_samples=4), monitor, operator, io=io, seed=0)

    assert log.success
    assert log.takeover_steps[0][1] == "robot" and log.request_steps[0] == 1
    first_human = log.modes.index("human")
    assert set(log.modes[1:first_human]) == {"request"}
    assert io.led_history[1] and not io.led_history[first_human] and not io.led
    # while waiting, the arm holds still
    waiting = np.stack(log.joints[2:first_human])
    assert np.abs(waiting[4:] - waiting[-1]).max() < 2.0
    # no jump when the person takes over
    joints = np.stack(log.joints)
    assert np.abs(np.diff(joints[first_human - 1 : first_human + 40, :5], axis=0)).max() < 6.0
    # only steps with the person fully in control become training targets
    episode = log.to_episode("takeover")
    assert episode.mask.sum() == sum(log.labelled) > 30
    assert not episode.mask[: first_human + 25].any()
    assert log.human_s > 2.0
    assert log.to_episode("policy").mask.all()


@pytest.mark.slow
def test_watching_operator_steps_in_after_a_failure(trained):
    policy, episodes = trained
    env = SO101Env()
    robot = SimRobot(env)
    operator = ScriptedOperator(env, np.random.default_rng(0), watch=True, handback="finish")
    outcomes = []
    for i in range(6):
        robot.reset(seed=50 + i, zone=i % 4, obj="cube")
        operator.reset()
        log = run_episode(robot, PolicyRunner(policy, n_samples=2), None, operator, seed=i)
        outcomes.append(log)
    stepped_in = [log for log in outcomes if log.n_takeovers]
    assert stepped_in, "the weak policy should fail at least once"
    for log in stepped_in:
        step, who = log.takeover_steps[0]
        assert who == "human" and step > log.first_failure_step()
    assert np.mean([log.success for log in stepped_in]) >= 0.5


@pytest.mark.slow
def test_takeover_data_round_and_failure_predictor(trained):
    policy, episodes = trained
    env = SO101Env()
    operator = ScriptedOperator(env, np.random.default_rng(1), watch=True)
    shadow = run_batch(env, policy, 6, seed=200, monitor=Monitor.for_policy(policy, episodes), shadow=True)
    monitor = calibrate_monitor(policy, episodes, shadow, alpha=0.2)
    assert monitor.calibrated and np.isfinite(monitor.threshold) and monitor.calibration_source

    logs = run_batch(env, policy, 8, seed=300, monitor=monitor, operator=operator)
    stats = round_stats(logs)
    assert stats.episodes == 8 and stats.takeovers >= 1
    assert stats.labelled_s <= stats.human_s + 1e-6

    aggregate = Aggregate(base=episodes)
    new = aggregate.add_round(logs)
    assert new and all(ep.source == "takeover" and 0 < ep.mask.sum() < len(ep) for ep in new)
    # takeovers the operator gave up on are not training data
    kept_s = sum(sum(log.labelled) / log.fps for log in logs if not log.abandoned)
    assert aggregate.takeover_s == pytest.approx(kept_s, abs=1e-3) and kept_s <= stats.labelled_s
    assert len(aggregate.episodes) == len(episodes) + len(new)

    control = equal_time_demos(episodes, aggregate.takeover_s)
    assert sum(ep.duration_s for ep in control) <= aggregate.takeover_s

    predictor = FailurePredictor(PredictorConfig(epochs=100)).fit(logs)
    assert predictor.stats["positives"] > 0
    with_takeover = next(log for log in logs if real_takeover_steps(log))
    x, y = plan_examples(with_takeover)
    assert y.sum() >= 1 and len(predictor.series(with_takeover)) == len(x)
    # the trained predictor is usable as one more score of the monitor
    learned = Monitor.for_policy(policy, episodes, extra={"learned": predictor}, score="learned")
    assert "learned" in learned.names
    learned.calibrate(
        [log.raw_series() for log in run_batch(env, policy, 3, seed=400, monitor=learned, shadow=True)], alpha=0.5
    )
    assert np.isfinite(learned.threshold)


@pytest.mark.slow
def test_run_takeover_script_in_simulation(trained, tmp_path):
    policy, episodes = trained
    policy.save(tmp_path / "policy.pt")
    save_episodes(episodes, tmp_path / "demos")
    base = [sys.executable, "scripts/run_takeover.py", "--sim", "--policy", str(tmp_path / "policy.pt")]
    base += ["--demos", str(tmp_path / "demos")]
    out = subprocess.run(
        [*base, "--out", str(tmp_path / "shadow"), "--episodes", "4", "--shadow", "--calibrate", "--alpha", "0.3"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert out.returncode == 0, out.stderr
    summary = json.loads((tmp_path / "shadow" / "summary.json").read_text())
    assert summary["shadow"] and summary["simulated"] and summary["takeovers"] == 0 and "threshold" in summary

    out = subprocess.run(
        [
            *base,
            "--out",
            str(tmp_path / "round1"),
            "--episodes",
            "3",
            "--monitor",
            str(tmp_path / "shadow/monitor.json"),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert out.returncode == 0, out.stderr
    summary = json.loads((tmp_path / "round1" / "summary.json").read_text())
    assert summary["episodes"] == 3 and len(list((tmp_path / "round1").glob("log_*.json"))) == 3
