#!/usr/bin/env python
"""Run the policy with the uncertainty monitor and human takeover.

    # collect runs without interrupting the robot, then set the alarm threshold from the successes
    python scripts/run_takeover.py --policy runs/bowl/policy.pt --demos data/robot/bowl_demos \\
        --out runs/bowl/shadow --episodes 20 --shadow --calibrate

    # a round with takeovers; the takeover segments in --out are the new training data
    python scripts/run_takeover.py --policy runs/bowl/policy.pt --demos data/robot/bowl_demos \\
        --monitor runs/bowl/shadow/monitor.json --out runs/bowl/round1 --episodes 20

On the real robot type "s" / "f" + Enter to end an episode as success / failure. The button on
the takeover box takes and hands back control ("b" + Enter without the box). ``--sim`` runs the
same loop against MuJoCo with a scripted operator.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from handoff.data.episode import load_episodes
from handoff.monitor.monitor import Monitor
from handoff.policy.policy import DiffusionPolicy, PolicyRunner
from handoff.sim.kinematics import TASK_PITCH
from handoff.takeover.dagger import calibrate_monitor, round_stats, takeover_episodes
from handoff.takeover.session import EpisodeLog, run_episode
from handoff.takeover.state_machine import TakeoverConfig, TakeoverStateMachine


def sim_setup(args):
    from handoff.hardware.interface import NullIO
    from handoff.sim.env import SO101Env
    from handoff.sim.operator import ScriptedOperator
    from handoff.sim.robot import SimRobot

    env = SO101Env(args.task)
    robot = SimRobot(env)
    operator = ScriptedOperator(env, np.random.default_rng(args.seed), watch=not args.shadow)

    def reset(i: int) -> None:
        robot.reset(seed=args.seed + i, zone=i % 4)
        operator.reset()

    return robot, operator, NullIO(), reset, None, env.max_steps, lambda: None


def real_setup(args):
    from handoff.hardware.console import Console
    from handoff.hardware.signal_io import KeyboardIO, SerialIO
    from handoff.hardware.so101 import LeaderArmOperator, SO101Robot, load_config

    cfg = load_config(args.config)
    robot = SO101Robot(cfg, task=args.task)
    robot.connect()
    console = Console()
    port = (cfg.get("signal_io") or {}).get("port")
    io = SerialIO(port) if port else KeyboardIO(console)
    operator = LeaderArmOperator.from_config(cfg, io, robot.controller)

    def reset(i: int) -> None:
        print(f"episode {i}: reset the scene, then Enter")
        while console.poll() is None:
            robot.send(robot.observe()["joints"])
        console.clear()

    def done(_robot) -> tuple[bool, bool | None]:
        line = io.other_line() if isinstance(io, KeyboardIO) else console.poll()
        if line in ("s", "f"):
            return True, line == "s"
        return False, None

    def close() -> None:
        operator.close()
        io.close()
        robot.disconnect()

    return robot, operator, io, reset, done, int(args.max_seconds * robot.fps), close


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", type=Path, required=True)
    ap.add_argument("--demos", type=Path, nargs="+", required=True, help="robot data the policy was trained on")
    ap.add_argument("--monitor", type=Path, help="monitor.json from a calibration run")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--task", default="place_in_bowl", choices=list(TASK_PITCH))
    ap.add_argument("--shadow", action="store_true", help="log the scores but never stop the robot")
    ap.add_argument("--calibrate", action="store_true", help="write monitor.json from this batch's successes")
    ap.add_argument("--alpha", type=float, default=0.05, help="tolerated false-alarm rate")
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--config", type=Path, default=Path("configs/robot.yaml"))
    ap.add_argument("--max-seconds", type=float, default=40.0)
    ap.add_argument("--n-samples", type=int, default=8, help="action samples per plan used for the spread score")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if not args.shadow and args.monitor is None:
        ap.error("--monitor is required unless --shadow is given")

    policy = DiffusionPolicy.load(args.policy)
    train = [ep for d in args.demos for ep in load_episodes(d)]
    monitor = Monitor.for_policy(policy, train)
    if args.monitor is not None:
        monitor.load_state(args.monitor)

    robot, operator, io, reset, done_fn, max_steps, close = (sim_setup if args.sim else real_setup)(args)
    runner = PolicyRunner(policy, n_samples=args.n_samples, seed=args.seed)
    sm = TakeoverStateMachine(TakeoverConfig(fps=robot.fps))
    args.out.mkdir(parents=True, exist_ok=True)
    logs: list[EpisodeLog] = []
    try:
        for i in range(args.episodes):
            reset(i)
            log = run_episode(
                robot,
                runner,
                monitor,
                operator,
                sm=sm,
                io=io,
                max_steps=max_steps,
                shadow=args.shadow,
                done_fn=done_fn,
                task=args.task,
                record_images=bool(policy.cfg.cameras),
                seed=args.seed + i,
            )
            log.save(args.out / f"log_{i:04d}.json")
            logs.append(log)
            print(f"episode {i}: {'success' if log.success else 'failure'}, {log.n_takeovers} takeover(s)")
    finally:
        close()

    for j, ep in enumerate(takeover_episodes(logs)):
        ep.save(args.out / "takeovers" / f"ep_{j:04d}.npz")
    summary = {"episodes": len(logs), "shadow": args.shadow, "simulated": args.sim, **vars(round_stats(logs))}
    if args.calibrate:
        calibrated = calibrate_monitor(policy, train, logs, alpha=args.alpha)
        calibrated.save(args.out / "monitor.json")
        summary["threshold"] = calibrated.threshold
        summary["calibrated_on"] = calibrated.calibration_source
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
