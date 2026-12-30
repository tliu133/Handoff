#!/usr/bin/env python
"""Fill the result tables in README.md from results/*/summary.json.

    python scripts/update_readme.py           # rewrite the tables
    python scripts/update_readme.py --check   # fail if README.md is out of date (used in CI)

Every number in the README comes from here, so a table can only show what a script has written
to results/. Rows for the real robot stay "TBD" until measured results are added.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TBD = "TBD (needs the robot, see HW_TODO.md)"
NOT_RUN = "_Not run yet._"


def load(name: str, root: Path) -> dict | None:
    path = root / name / "summary.json"
    return json.loads(path.read_text()) if path.exists() else None


def rate(s: dict) -> str:
    if not s["n"]:
        return "-"
    return f"{s['successes']}/{s['n']} ({100 * s['ci_low']:.0f}-{100 * s['ci_high']:.0f}%)"


def num(x, fmt: str = ".2f") -> str:
    return "-" if x is None or x != x else format(x, fmt)


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def takeover_loop(root: Path) -> str:
    d = load("sim_takeover_loop", root)
    if d is None:
        return NOT_RUN
    c, r = d["config"], d["results"]
    rows = []
    control = {row["round"]: row for row in r["control"]}
    for row in r["rounds"]:
        shared = row.get("shared_control")
        ctrl = control.get(row["round"])
        rows.append(
            [
                row["round"],
                rate(row["autonomous"]),
                f"{row['takeover_data_s']:.0f} s",
                rate(ctrl["autonomous"]) if ctrl else "-",
                f"{sum(x['added_demo_s'] for k, x in control.items() if k <= row['round']):.0f} s" if ctrl else "-",
                num(shared["takeovers_per_episode"]) if shared else "-",
                f"{shared['human_s']:.0f} s" if shared else "-",
                rate(shared["success"]) if shared else "-",
            ]
        )
    head = [
        "Round",
        "Success alone, takeover data",
        "Takeover data so far",
        "Success alone, extra demos",
        "Extra demos so far",
        "Takeovers per episode",
        "Human time in round",
        "Success with help",
    ]
    note = (
        f"Simulation, {c['task']}, {c['n_demos']} scripted demos to start, {c['episodes_per_round']} shared-control "
        f"episodes per round with a scripted operator, {c['eval_episodes']} evaluation episodes per policy "
        f"(same scenes for every policy). Success counts with 95% Wilson intervals."
    )
    return table(head, rows) + "\n\n" + note


def failure_detection(root: Path) -> str:
    d = load("sim_failure_detection", root)
    if d is None:
        return NOT_RUN
    c, r = d["config"], d["results"]
    rows = [
        [
            f"`{x['score']}`",
            f"{x['detected']}/{x['n_failed']}",
            f"{x['detected_early']}/{x['n_failed']}",
            f"{x['false_alarm']}/{x['n_success']}",
            num(x["lead_s"], "+.1f") + " s",
            num(x["auroc"]),
        ]
        for x in r["detectors"]
    ]
    rows.append(["real robot", TBD, "", "", "", ""])
    ps = r["policy_success"]
    note = (
        f"Simulation, policy from {c['n_demos']} scripted demos. Thresholds from {r['calibration']['successful']} "
        f"successful calibration runs at a tolerated false-alarm rate of {c['alpha']:.0%}. Test: {c['seen_runs']} runs "
        f"with training objects (policy success {rate(ps['test_seen'])}) and {c['unseen_runs']} with unseen objects "
        f"({rate(ps['test_unseen'])}). Lead time is failure time minus alarm time, averaged over detected failures; "
        f"negative means the alarm came after the failure was already visible in the simulator state."
    )
    head = ["Score", "Failures flagged", "Flagged before the failure", "False alarms", "Mean lead time", "AUROC"]
    return table(head, rows) + "\n\n" + note


def cotrain(root: Path, study: str) -> str:
    d = load(f"sim_cotrain_{study}", root)
    if d is None:
        return NOT_RUN
    c, r = d["config"], d["results"]
    rows = [
        [x["label"], rate(x["success_robot_zones"]), rate(x["success_new_zones"]), rate(x["success"])]
        for x in r["arms"]
    ]
    rows.append(["real robot", TBD, "", ""])
    out = table(["Training data", "Positions covered by robot demos", "Positions only in hand clips", "All"], rows)
    out += (
        f"\n\nSimulation with synthetic hand clips (animated hand keypoints seen by the two simulated cameras). "
        f"{c['eval_per_group']} evaluation episodes per group and seed, seeds {list(c['seeds'])}, "
        f"{c['train_steps']} training steps each. Robot demos cover start zones {r['robot_demo_zones']}, "
        f"hand clips cover all four."
    )
    if study == "tracking":
        rows = [
            [
                name,
                f"{t['usable']}/{t['clips']}",
                f"{100 * t['mean_dropout']:.1f}%",
                num(t.get("position_rmse_mm"), ".1f") + " mm",
            ]
            for name, t in r["human_data"].items()
        ]
        rows.append(["real cameras", TBD, "", ""])
        out += "\n\n" + table(["Tracker (simulated noise)", "Usable clips", "Frames lost", "Position error"], rows)
        out += (
            "\n\nThe tracker noise levels are assumptions (`handoff/sim/human.py`), not measurements of "
            "MediaPipe, HaMeR or the marker gripper. This table shows how sensitive co-training is to "
            "tracking noise of that size, nothing more."
        )
    return out


def failure_predictor(root: Path) -> str:
    d = load("sim_failure_predictor", root)
    if d is None:
        return NOT_RUN
    c, r = d["config"], d["results"]
    rows = [
        [
            f"`{x['score']}`" if " " not in x["score"] else x["score"],
            f"{x['detected']}/{x['n_failed']}",
            f"{x['detected_early']}/{x['n_failed']}",
            f"{x['false_alarm']}/{x['n_success']}",
            num(x["lead_s"], "+.1f") + " s",
            num(x["auroc"]),
        ]
        for x in r["detectors"]
    ]
    rows.append(["real robot", TBD, "", "", "", ""])
    t = r["training_rounds"]
    note = (
        f"Simulation. The predictor was trained on {t['episodes']} shared-control episodes "
        f"({t['takeovers_with_driving']} takeovers in which the scripted operator actually drove, "
        f"{t['predictor']['positives']} positive planning steps) and tested on {c['test_runs']} unseen runs. "
        f"All thresholds are set for a false-alarm rate of {c['target_fpr']:.0%} on the test runs' successes, "
        f"so the columns compare detectors at equal false alarms."
    )
    head = ["Score", "Failures flagged", "Flagged before the failure", "False alarms", "Mean lead time", "AUROC"]
    return table(head, rows) + "\n\n" + note


SECTIONS = {
    "takeover_loop": takeover_loop,
    "failure_detection": failure_detection,
    "cotrain_amount": lambda root: cotrain(root, "amount"),
    "cotrain_tracking": lambda root: cotrain(root, "tracking"),
    "failure_predictor": failure_predictor,
}


def render(readme: str, root: Path) -> str:
    for name, fn in SECTIONS.items():
        pattern = re.compile(rf"(<!-- BEGIN:{name} -->\n).*?(<!-- END:{name} -->)", re.S)
        if not pattern.search(readme):
            raise SystemExit(f"README.md has no block for {name}")
        body = fn(root)
        readme = pattern.sub(lambda m, body=body: m.group(1) + body + "\n" + m.group(2), readme)
    return readme


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--readme", type=Path, default=ROOT / "README.md")
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    args = ap.parse_args()
    current = args.readme.read_text()
    new = render(current, args.results)
    if args.check:
        if new != current:
            sys.exit("README.md does not match results/. Run: python scripts/update_readme.py")
        return
    args.readme.write_text(new)


if __name__ == "__main__":
    main()
