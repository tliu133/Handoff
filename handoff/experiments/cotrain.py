"""How much are hand videos worth, and how should they be tracked? (simulation)

    python -m handoff.experiments.cotrain --study amount     # experiment 1
    python -m handoff.experiments.cotrain --study tracking   # experiment 2

``amount``    robot demonstrations: 10 / 25 / 50, each with and without 200 synthetic hand clips,
              plus the 10-demo co-trained policy without embodiment-specific layers.
              The robot demonstrations only cover two of the four start zones; the hand clips
              cover all four. Success is reported separately for the zones the robot data covers
              and the ones it does not.
``tracking``  10 robot demonstrations plus 100 clips tracked with MediaPipe-like noise, HaMeR-like
              noise, or marker-like noise (handheld gripper), and with perfect tracking.

The hand clips are animated, not filmed (see handoff/sim/human.py), and the tracker noise levels
are assumptions. The real experiments replace both; this run checks that co-training is wired up
correctly and gives a first idea of the trends.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from handoff.eval.metrics import success_summary
from handoff.experiments.common import ResultDir, cached, configure_threads, failure_breakdown
from handoff.human_video.to_dataset import session_summary
from handoff.policy.policy import PolicyConfig
from handoff.policy.train import TrainConfig, train_policy
from handoff.sim.demos import record_robot_demos
from handoff.sim.env import SO101Env
from handoff.sim.human import TRACKERS, record_human_clips
from handoff.sim.runs import run_batch

ROBOT_ZONES = (0, 3)
NEW_ZONES = (1, 2)


@dataclass
class Config:
    study: str = "amount"
    robot_demos: tuple[int, ...] = (10, 25, 50)
    human_clips: int = 200
    tracking_clips: int = 100
    train_steps: int = 4000
    human_ratio: float = 0.5
    eval_per_group: int = 20
    seeds: tuple[int, ...] = (0,)

    @classmethod
    def smoke(cls, study: str) -> Config:
        return cls(study, robot_demos=(6,), human_clips=8, tracking_clips=8, train_steps=200, eval_per_group=4)


def run(cfg: Config, out: ResultDir, cache: Path) -> dict:
    env = SO101Env()
    max_demos = max(cfg.robot_demos)

    def robot(seed):
        return cached(
            cache / f"robot_s{seed}.pkl", lambda: record_robot_demos(max_demos, seed=seed, env=env, zones=ROBOT_ZONES)
        )

    def human(tracker, n, seed):
        return cached(
            cache / f"human_{tracker}_{n}_s{seed}.pkl", lambda: record_human_clips(n, seed=1000 + seed, tracker=tracker)
        )

    def arm(name, episodes, seed, layers="separate"):
        tc = TrainConfig(steps=cfg.train_steps, human_ratio=cfg.human_ratio, seed=seed, log_every=1000)
        pcfg = PolicyConfig(embodiment_layers=layers)
        policy = cached(cache / f"policy_{name}_s{seed}.pkl", lambda: train_policy(episodes, pcfg, tc))
        groups = {}
        for group, zones, base in (("robot_zones", ROBOT_ZONES, 100_000), ("new_zones", NEW_ZONES, 110_000)):
            logs = cached(
                cache / f"eval_{name}_{group}_s{seed}.pkl",
                lambda zones=zones, base=base: run_batch(env, policy, cfg.eval_per_group, base, zones=zones),
            )
            out.save_logs(logs, f"{name}_s{seed}_{group}")
            groups[group] = logs
        return groups

    arms: dict[str, dict] = {}

    def add(name, label, groups, extra):
        row = arms.setdefault(
            name, {"label": label, **extra, "robot_zones": [], "new_zones": [], "failures_by_stage": {}}
        )
        for group, logs in groups.items():
            row[group] += [bool(log.success) for log in logs]
        for stage, count in failure_breakdown(groups["robot_zones"] + groups["new_zones"]).items():
            row["failures_by_stage"][stage] = row["failures_by_stage"].get(stage, 0) + count

    data_tables = {}
    for seed in cfg.seeds:
        demos = robot(seed)
        if cfg.study == "amount":
            clips, reports, errors = human("mediapipe", cfg.human_clips, seed)
            data_tables["mediapipe"] = _clip_table(reports, errors)
            for n in cfg.robot_demos:
                add(
                    f"robot{n}",
                    f"{n} robot demos",
                    arm(f"robot{n}", demos[:n], seed),
                    {"robot_demos": n, "human_clips": 0},
                )
                add(
                    f"robot{n}_video",
                    f"{n} robot demos + {cfg.human_clips} hand clips",
                    arm(f"robot{n}_video", demos[:n] + clips, seed),
                    {"robot_demos": n, "human_clips": len(clips)},
                )
            n = min(cfg.robot_demos)
            add(
                f"robot{n}_video_shared",
                f"{n} robot demos + {cfg.human_clips} hand clips, no embodiment-specific layers",
                arm(f"robot{n}_video_shared", demos[:n] + clips, seed, layers="shared"),
                {"robot_demos": n, "human_clips": len(clips)},
            )
        else:
            n = min(cfg.robot_demos)
            add(
                f"robot{n}", f"{n} robot demos", arm(f"robot{n}", demos[:n], seed), {"robot_demos": n, "human_clips": 0}
            )
            for tracker in ("mediapipe", "hamer", "tool", "perfect"):
                clips, reports, errors = human(tracker, cfg.tracking_clips, seed)
                data_tables[tracker] = _clip_table(reports, errors)
                add(
                    f"robot{n}_{tracker}",
                    f"{n} robot demos + {cfg.tracking_clips} clips, {tracker} tracking",
                    arm(f"robot{n}_{tracker}", demos[:n] + clips, seed),
                    {"robot_demos": n, "human_clips": len(clips), "tracker": tracker},
                )

    rows = []
    for name, row in arms.items():
        both = row["robot_zones"] + row["new_zones"]
        rows.append(
            {
                "arm": name,
                **{k: v for k, v in row.items() if k not in ("robot_zones", "new_zones")},
                "success": success_summary(both),
                "success_robot_zones": success_summary(row["robot_zones"]),
                "success_new_zones": success_summary(row["new_zones"]),
            }
        )
    return {
        "arms": rows,
        "human_data": data_tables,
        "tracker_noise_assumed": {k: asdict(v) for k, v in TRACKERS.items()},
        "robot_demo_zones": list(ROBOT_ZONES),
        "new_zones": list(NEW_ZONES),
    }


def _clip_table(reports, errors) -> dict:
    table = session_summary(reports)
    table["position_rmse_mm"] = float(np.nanmean([e["position_rmse_mm"] for e in errors]))
    table["aperture_rmse_mm"] = float(np.nanmean([e["aperture_rmse_mm"] for e in errors]))
    return table


def plot(results: dict, path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = results["arms"]
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    x = np.arange(len(rows))
    for off, key, color, label in (
        (-0.2, "success_robot_zones", "#4477aa", "zones covered by robot demos"),
        (0.2, "success_new_zones", "#ee6677", "zones only seen in hand clips"),
    ):
        rate = np.array([r[key]["rate"] for r in rows])
        lo = np.array([r[key]["ci_low"] for r in rows])
        hi = np.array([r[key]["ci_high"] for r in rows])
        ax.bar(
            x + off, 100 * rate, 0.4, yerr=[100 * (rate - lo), 100 * (hi - rate)], capsize=2, color=color, label=label
        )
    ax.set_xticks(x, [r["arm"].replace("_", "\n") for r in rows], fontsize=7)
    ax.set_ylabel("success [%]")
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, fontsize=8)
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--study", choices=["amount", "tracking"], default="amount")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--name")
    ap.add_argument("--seeds", type=int, nargs="+")
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--cache", type=Path, default=Path("outputs"))
    args = ap.parse_args()
    configure_threads()
    cfg = Config.smoke(args.study) if args.smoke else Config(study=args.study)
    if args.seeds:
        cfg.seeds = tuple(args.seeds)
    name = args.name or f"sim_cotrain_{args.study}"
    out = ResultDir(name, args.results)
    results = run(cfg, out, args.cache / "sim_cotrain")  # both studies share demos and the 10-demo baseline
    out.write_summary(asdict(cfg), results)
    plot(results, out.path / "success.png", f"Simulation: co-training with synthetic hand clips ({args.study})")
    for r in results["arms"]:
        a, b = r["success_robot_zones"], r["success_new_zones"]
        print(f"{r['label']:<70} robot zones {a['successes']}/{a['n']}  new zones {b['successes']}/{b['n']}")


if __name__ == "__main__":
    main()
