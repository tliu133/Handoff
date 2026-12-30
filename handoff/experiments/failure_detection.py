"""Can the uncertainty scores flag failures without ever seeing one? (simulation)

    python -m handoff.experiments.failure_detection

A policy is trained on scripted demonstrations. Thresholds are set on its successful runs with
training objects only (conformal, target false-alarm rate ``alpha``). The detectors are then
judged on fresh runs: 40 with training objects and 20 with held-out objects, none of which the
detector or the policy has seen. Failure onsets come from the simulator (missed grasp, drop,
object knocked away, timeout).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path

from handoff.eval.metrics import auroc, detection_metrics, success_summary
from handoff.experiments.common import (
    ResultDir,
    cached,
    configure_threads,
    detection_episodes,
    failure_breakdown,
)
from handoff.monitor.monitor import Monitor
from handoff.policy.policy import PolicyConfig
from handoff.policy.train import TrainConfig, train_policy
from handoff.sim.demos import record_robot_demos
from handoff.sim.env import SO101Env
from handoff.sim.runs import run_batch
from handoff.sim.scene import SEEN_OBJECTS, UNSEEN_OBJECTS

SCORES = ("spread", "embed", "consistency", "spread+embed", "spread+consistency", "embed+consistency", "combined")


@dataclass
class Config:
    task: str = "place_in_bowl"
    n_demos: int = 25
    train_steps: int = 3000
    calibration_runs: int = 60
    seen_runs: int = 40
    unseen_runs: int = 20
    alpha: float = 0.05
    seed: int = 0

    @classmethod
    def smoke(cls) -> Config:
        return cls(n_demos=20, train_steps=1500, calibration_runs=10, seen_runs=4, unseen_runs=4, alpha=0.3)


def run(cfg: Config, out: ResultDir, cache: Path) -> dict:
    env = SO101Env(cfg.task)
    demos = cached(cache / "demos.pkl", lambda: record_robot_demos(cfg.n_demos, cfg.task, seed=cfg.seed, env=env))
    tc = TrainConfig(steps=cfg.train_steps, seed=cfg.seed, log_every=1000)
    policy = cached(cache / "policy.pkl", lambda: train_policy(demos, PolicyConfig(), tc))
    monitor = Monitor.for_policy(policy, demos)

    def batch(name, n, seed, objects):
        logs = cached(
            cache / f"{name}.pkl", lambda: run_batch(env, policy, n, seed, monitor, shadow=True, objects=objects)
        )
        out.save_logs(logs, name)
        return logs

    calibration = batch("calibration", cfg.calibration_runs, 30_000, SEEN_OBJECTS)
    seen = batch("test_seen", cfg.seen_runs, 40_000, SEEN_OBJECTS)
    unseen = batch("test_unseen", cfg.unseen_runs, 50_000, UNSEEN_OBJECTS) if cfg.task == "place_in_bowl" else []
    good = [log.raw_series() for log in calibration if log.success]
    if len(good) < 3:
        raise RuntimeError(f"only {len(good)} successful calibration runs; train a better policy first")
    monitor.calibrate(good, alpha=cfg.alpha)

    test = seen + unseen
    rows = []
    for score in SCORES:
        threshold = monitor.threshold_for(good, score, cfg.alpha)
        episodes = detection_episodes(test, monitor, score)
        row = {"score": score, "threshold": threshold, "auroc": auroc(episodes)}
        row.update(detection_metrics(episodes, threshold, fps=1.0 / env.dt))
        row["fpr_seen_only"] = detection_metrics(detection_episodes(seen, monitor, score), threshold)["fpr"]
        rows.append(row)
    return {
        "calibration": {"runs": len(calibration), "successful": len(good), "alpha": cfg.alpha},
        "policy_success": {
            "calibration": success_summary([bool(x.success) for x in calibration]),
            "test_seen": success_summary([bool(x.success) for x in seen]),
            "test_unseen": success_summary([bool(x.success) for x in unseen]),
        },
        "failures_by_stage": failure_breakdown(test),
        "detectors": rows,
    }


def plot(logs_dir: Path, results: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = results["detectors"]
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    names = [r["score"] for r in rows]
    x = range(len(rows))
    ax.bar([i - 0.2 for i in x], [100 * r["tpr"] for r in rows], 0.4, label="failures flagged", color="#4477aa")
    ax.bar([i + 0.2 for i in x], [100 * r["fpr"] for r in rows], 0.4, label="false alarms", color="#ee6677")
    ax.axhline(100 * results["calibration"]["alpha"], color="gray", lw=0.8, ls="--")
    ax.set_xticks(list(x), names, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("% of episodes")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("Simulation: failure detection on held-out runs", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--name", default="sim_failure_detection")
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--cache", type=Path, default=Path("outputs"))
    ap.add_argument("--task", default="place_in_bowl")
    args = ap.parse_args()
    configure_threads()
    cfg = Config.smoke() if args.smoke else Config()
    cfg.task = args.task
    out = ResultDir(args.name, args.results)
    results = run(cfg, out, args.cache / args.name)
    out.write_summary(asdict(cfg), results)
    plot(out.path, results, out.path / "detection.png")
    for r in results["detectors"]:
        print(
            f"{r['score']:<20} flagged {r['detected']}/{r['n_failed']}  early {r['detected_early']}/{r['n_failed']}  "
            f"false alarms {r['false_alarm']}/{r['n_success']}  lead {r['lead_s']:+.1f}s  AUROC {r['auroc']:.2f}"
        )


if __name__ == "__main__":
    main()
