"""Does learning from takeovers work, and is it worth more than plain demonstrations? (simulation)

    python -m handoff.experiments.takeover_loop            # reference run
    python -m handoff.experiments.takeover_loop --smoke    # tiny settings, a few minutes

Procedure
    1. Train a policy on a few scripted robot demonstrations.
    2. Repeat for ``rounds`` rounds:
         a. run the policy alone on a fixed set of evaluation scenes (also the monitor's calibration set);
         b. run ``episodes_per_round`` shared-control episodes: when the monitor's score passes the
            threshold the arm stops and the scripted operator takes over;
         c. add the operator's segments to the data and train again.
    3. Control arm: instead of takeovers, add full demonstrations that cost the same operator time.

The operator is a script and the policy sees object positions, not images, so this checks the
pipeline and the bookkeeping. It says nothing yet about a real arm or a real person.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from handoff.eval.metrics import success_summary
from handoff.experiments.common import ResultDir, cached, configure_threads, failure_breakdown
from handoff.policy.policy import PolicyConfig
from handoff.policy.train import TrainConfig, train_policy
from handoff.sim.demos import record_robot_demos
from handoff.sim.env import SO101Env
from handoff.sim.operator import ScriptedOperator
from handoff.sim.runs import run_batch
from handoff.takeover.dagger import Aggregate, calibrate_monitor, equal_time_demos, round_stats


@dataclass
class Config:
    task: str = "place_in_bowl"
    n_demos: int = 10
    train_steps: int = 3000
    rounds: int = 3
    episodes_per_round: int = 20
    eval_episodes: int = 40
    alpha: float = 0.1
    score: str = "combined"
    handback: str = "recover"
    control_arm: bool = True
    seed: int = 0

    @classmethod
    def smoke(cls) -> Config:
        return cls(n_demos=8, train_steps=300, rounds=1, episodes_per_round=4, eval_episodes=8, alpha=0.3)


def run(cfg: Config, out: ResultDir, cache: Path) -> dict:
    env = SO101Env(cfg.task)
    pcfg = PolicyConfig()
    tc = TrainConfig(steps=cfg.train_steps, seed=cfg.seed, log_every=1000)
    base = cached(cache / "demos.pkl", lambda: record_robot_demos(cfg.n_demos, cfg.task, seed=cfg.seed, env=env))
    spare = cached(
        cache / "spare_demos.pkl", lambda: record_robot_demos(60, cfg.task, seed=cfg.seed + 1, env=env)
    )  # pool for the control arm

    def evaluate(policy, episodes, tag):
        """Autonomous success on the fixed evaluation scenes, plus a monitor calibrated on those runs."""

        def build():
            probe = calibrate_probe(policy, episodes)
            logs = run_batch(env, policy, cfg.eval_episodes, 10_000, probe, shadow=True)
            return logs

        logs = cached(cache / f"eval_{tag}.pkl", build)
        out.save_logs(logs, f"eval_{tag}")
        return logs

    def calibrate_probe(policy, episodes):
        from handoff.monitor.monitor import Monitor

        return Monitor.for_policy(policy, episodes, score=cfg.score)

    # ---------------------------------------------------------------- takeover arm
    aggregate = Aggregate(base=list(base))
    policy = cached(cache / "policy_r0.pkl", lambda: train_policy(aggregate.episodes, pcfg, tc))
    rounds = []
    budgets = []
    for r in range(cfg.rounds + 1):
        eval_logs = evaluate(policy, aggregate.episodes, f"takeover_r{r}")
        row = {
            "round": r,
            "train_episodes": len(aggregate.episodes),
            "takeover_data_s": aggregate.takeover_s,
            "autonomous": success_summary([bool(log.success) for log in eval_logs]),
            "failures_by_stage": failure_breakdown(eval_logs),
        }
        if r == cfg.rounds:
            rounds.append(row)
            break
        monitor = calibrate_monitor(policy, aggregate.episodes, eval_logs, alpha=cfg.alpha, score=cfg.score)

        def shared(policy=policy, monitor=monitor, r=r):
            operator = ScriptedOperator(env, np.random.default_rng(cfg.seed + r), handback=cfg.handback)
            return run_batch(env, policy, cfg.episodes_per_round, 20_000 + 1000 * r, monitor, operator)

        logs = cached(cache / f"shared_r{r}.pkl", shared)
        out.save_logs(logs, f"shared_r{r}")
        stats = round_stats(logs)
        row.update(
            {
                "threshold": monitor.threshold,
                "calibration_runs": monitor.n_calibration,
                "calibration_source": monitor.calibration_source,
                "shared_control": {
                    **asdict(stats),
                    "takeovers_per_episode": stats.takeovers_per_episode,
                    "success": success_summary([bool(log.success) for log in logs]),
                },
            }
        )
        rounds.append(row)
        budgets.append(stats.human_s)
        aggregate.add_round(logs)
        policy = cached(
            cache / f"policy_r{r + 1}.pkl",
            lambda aggregate=aggregate, r=r: train_policy(aggregate.episodes, pcfg, tc),
        )

    # ---------------------------------------------------------------- control arm: equal-time demos
    control = []
    if cfg.control_arm:
        used, data = 0, list(base)
        for r in range(1, cfg.rounds + 1):
            extra = equal_time_demos(spare[used:], budgets[r - 1])
            used += len(extra)
            data = data + extra
            pol = cached(cache / f"control_r{r}.pkl", lambda data=data: train_policy(data, pcfg, tc))
            logs = evaluate(pol, data, f"control_r{r}")
            control.append(
                {
                    "round": r,
                    "train_episodes": len(data),
                    "added_demos": len(extra),
                    "added_demo_s": float(sum(ep.duration_s for ep in extra)),
                    "budget_s": budgets[r - 1],
                    "autonomous": success_summary([bool(log.success) for log in logs]),
                }
            )
    return {"rounds": rounds, "control": control}


def plot(results: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rounds = results["rounds"]
    x = [r["round"] for r in rounds]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.4))
    shared = [r for r in rounds if "shared_control" in r]
    ax1.bar(
        [r["round"] + 1 for r in shared],
        [r["shared_control"]["takeovers_per_episode"] for r in shared],
        color="#4477aa",
    )
    ax1.set_xlabel("shared-control round")
    ax1.set_ylabel("takeovers per episode")
    ax1.set_xticks([r["round"] + 1 for r in shared])

    def series(rows, label, color):
        rate = np.array([r["autonomous"]["rate"] for r in rows])
        lo = np.array([r["autonomous"]["ci_low"] for r in rows])
        hi = np.array([r["autonomous"]["ci_high"] for r in rows])
        xs = [r["round"] for r in rows]
        ax2.errorbar(
            xs, 100 * rate, yerr=[100 * (rate - lo), 100 * (hi - rate)], marker="o", capsize=3, label=label, color=color
        )

    series(rounds, "takeover segments added", "#4477aa")
    if results["control"]:
        series([rounds[0], *results["control"]], "equal-time full demos added", "#ee6677")
    ax2.set_xlabel("rounds of extra data")
    ax2.set_ylabel("success without help [%]")
    ax2.set_xticks(x)
    ax2.set_ylim(0, 100)
    ax2.legend(frameon=False, fontsize=8)
    fig.suptitle("Simulation (MuJoCo, scripted operator, state-based policy)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--name", default="sim_takeover_loop")
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--cache", type=Path, default=Path("outputs"))
    ap.add_argument("--task", default="place_in_bowl")
    ap.add_argument("--n-demos", type=int)
    args = ap.parse_args()
    configure_threads()
    cfg = Config.smoke() if args.smoke else Config()
    cfg.task = args.task
    if args.n_demos:
        cfg.n_demos = args.n_demos
    out = ResultDir(args.name, args.results)
    results = run(cfg, out, args.cache / args.name)
    out.write_summary(asdict(cfg), results)
    plot(results, out.path / "takeover_loop.png")
    for row in results["rounds"]:
        a = row["autonomous"]
        extra = ""
        if "shared_control" in row:
            extra = f"  takeovers/episode {row['shared_control']['takeovers_per_episode']:.2f}"
        print(f"round {row['round']}: autonomous {a['successes']}/{a['n']}{extra}")


if __name__ == "__main__":
    main()
