"""Do a person's takeover moments teach a better failure predictor? (simulation)

    python -m handoff.experiments.failure_predictor

Two rounds of shared-control episodes are run with a simulated supervisor who (a) takes over when
asked, unless nothing is wrong, in which case control goes straight back, and (b) steps in
unasked shortly after something visibly goes wrong. The start of every real takeover is a label.
A small classifier on the policy's embedding and the three scores is trained on rounds 1-2 and
compared with the hand-made scores on a third set of runs in which nobody intervenes, at the
same false-alarm rate.

The policy is kept fixed across the rounds so that the embeddings stay comparable.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from handoff.eval.metrics import DetectionEpisode, auroc, detection_metrics, success_summary, threshold_at_fpr
from handoff.experiments.common import ResultDir, cached, configure_threads, detection_episodes
from handoff.policy.policy import PolicyConfig
from handoff.policy.train import TrainConfig, train_policy
from handoff.sim.demos import record_robot_demos
from handoff.sim.env import SO101Env
from handoff.sim.operator import ScriptedOperator
from handoff.sim.runs import run_batch
from handoff.sim.scene import SEEN_OBJECTS, UNSEEN_OBJECTS
from handoff.takeover.dagger import calibrate_monitor
from handoff.takeover.predictor import FailurePredictor, PredictorConfig, real_takeover_steps

MIXED = (*SEEN_OBJECTS, *UNSEEN_OBJECTS[:2], *SEEN_OBJECTS[:2], UNSEEN_OBJECTS[2])  # 2/3 seen, 1/3 held out


@dataclass
class Config:
    n_demos: int = 25
    train_steps: int = 3000
    calibration_runs: int = 40
    episodes_per_round: int = 40
    test_runs: int = 60
    alpha: float = 0.1
    target_fpr: float = 0.1
    lead_s: float = 2.0
    seed: int = 0

    @classmethod
    def smoke(cls) -> Config:
        return cls(n_demos=8, train_steps=300, calibration_runs=8, episodes_per_round=6, test_runs=8, alpha=0.3)


def run(cfg: Config, out: ResultDir, cache: Path) -> dict:
    env = SO101Env()
    demos = cached(cache / "demos.pkl", lambda: record_robot_demos(cfg.n_demos, seed=cfg.seed, env=env))
    tc = TrainConfig(steps=cfg.train_steps, seed=cfg.seed, log_every=1000)
    policy = cached(cache / "policy.pkl", lambda: train_policy(demos, PolicyConfig(), tc))
    from handoff.monitor.monitor import Monitor

    probe = Monitor.for_policy(policy, demos)
    calibration = cached(
        cache / "calibration.pkl",
        lambda: run_batch(env, policy, cfg.calibration_runs, 60_000, probe, shadow=True, objects=SEEN_OBJECTS),
    )
    monitor = calibrate_monitor(policy, demos, calibration, alpha=cfg.alpha)

    rounds = []
    for r in range(2):

        def shared(r=r):
            operator = ScriptedOperator(
                env, np.random.default_rng(cfg.seed + r), watch=True, dismiss_false_alarms=True, handback="finish"
            )
            return run_batch(env, policy, cfg.episodes_per_round, 70_000 + 1000 * r, monitor, operator, objects=MIXED)

        logs = cached(cache / f"shared_r{r}.pkl", shared)
        out.save_logs(logs, f"shared_r{r}")
        rounds.append(logs)
    train_logs = rounds[0] + rounds[1]
    test = cached(
        cache / "test.pkl",
        lambda: run_batch(env, policy, cfg.test_runs, 80_000, monitor, shadow=True, objects=MIXED),
    )
    out.save_logs(test, "test")

    predictor = FailurePredictor(PredictorConfig(lead_s=cfg.lead_s, seed=cfg.seed)).fit(train_logs)
    fps = 1.0 / env.dt

    def judge(name: str, episodes: list[DetectionEpisode]) -> dict:
        threshold = threshold_at_fpr(episodes, cfg.target_fpr)
        row = {"score": name, "threshold": threshold, "auroc": auroc(episodes)}
        row.update(detection_metrics(episodes, threshold, fps=fps))
        return row

    rows = [judge(s, detection_episodes(test, monitor, s)) for s in ("spread", "embed", "consistency", "combined")]
    learned = [
        DetectionEpisode(
            steps=log.plan_steps(),
            values=predictor.series(log),
            success=bool(log.success),
            failure_step=None if log.success else log.first_failure_step(),
        )
        for log in test
        if log.readings
    ]
    rows.append(judge("learned from takeovers", learned))

    requests = sum(len(log.request_steps) for log in train_logs)
    real = sum(len(real_takeover_steps(log)) for log in train_logs)
    unasked = sum(who == "human" for log in train_logs for _, who in log.takeover_steps)
    return {
        "training_rounds": {
            "episodes": len(train_logs),
            "robot_requests": requests,
            "unasked_takeovers": unasked,
            "takeovers_with_driving": real,
            "success_with_help": success_summary([bool(log.success) for log in train_logs]),
            "predictor": predictor.stats,
        },
        "test": {
            "policy_success": success_summary([bool(log.success) for log in test]),
            "target_fpr": cfg.target_fpr,
            "note": "thresholds are set on the test runs' own successes so that all detectors share one false-alarm rate",
        },
        "detectors": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--name", default="sim_failure_predictor")
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--cache", type=Path, default=Path("outputs"))
    args = ap.parse_args()
    configure_threads()
    cfg = Config.smoke() if args.smoke else Config()
    out = ResultDir(args.name, args.results)
    results = run(cfg, out, args.cache / args.name)
    out.write_summary(asdict(cfg), results)
    for r in results["detectors"]:
        print(
            f"{r['score']:<24} flagged {r['detected']}/{r['n_failed']}  early {r['detected_early']}/{r['n_failed']}  "
            f"false alarms {r['false_alarm']}/{r['n_success']}  lead {r['lead_s']:+.1f}s  AUROC {r['auroc']:.2f}"
        )


if __name__ == "__main__":
    main()
