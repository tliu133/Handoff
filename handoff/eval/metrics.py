"""Success rates with confidence intervals and failure-detection metrics."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (95 % by default)."""
    if n == 0:
        return 0.0, 1.0
    p = successes / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def success_summary(outcomes: list[bool]) -> dict[str, float | int]:
    n, k = len(outcomes), int(sum(outcomes))
    lo, hi = wilson_interval(k, n)
    return {"n": n, "successes": k, "rate": k / n if n else float("nan"), "ci_low": lo, "ci_high": hi}


def format_rate(summary: dict[str, float | int]) -> str:
    return (
        f"{summary['successes']}/{summary['n']} ({100 * summary['rate']:.0f}%, "
        f"95% CI {100 * summary['ci_low']:.0f}-{100 * summary['ci_high']:.0f}%)"
    )


@dataclass
class DetectionEpisode:
    """What a detector needs to be judged on one episode."""

    steps: np.ndarray  # control step of every planning step
    values: np.ndarray  # alarm score at those steps
    success: bool
    failure_step: int | None  # first sign of the failure (None for successful episodes)


def first_alarm(ep: DetectionEpisode, threshold: float) -> int | None:
    above = np.flatnonzero(ep.values > threshold)
    return int(ep.steps[above[0]]) if len(above) else None


def detection_metrics(episodes: list[DetectionEpisode], threshold: float, fps: float = 30.0) -> dict[str, float | int]:
    """Episode-level detection statistics at one threshold.

    ``detected``         failed episodes with an alarm at any time
    ``detected_early``   failed episodes whose alarm came before the first sign of failure
    ``false_alarm``      successful episodes with an alarm
    ``lead_s``           mean of (failure time - alarm time) over detected failures; positive means
                         the alarm came first
    """
    failed = [ep for ep in episodes if not ep.success]
    ok = [ep for ep in episodes if ep.success]
    leads, detected, early = [], 0, 0
    for ep in failed:
        alarm = first_alarm(ep, threshold)
        if alarm is None:
            continue
        detected += 1
        if ep.failure_step is not None:
            leads.append((ep.failure_step - alarm) / fps)
            early += alarm < ep.failure_step
    false_alarms = sum(first_alarm(ep, threshold) is not None for ep in ok)
    return {
        "n_failed": len(failed),
        "n_success": len(ok),
        "detected": detected,
        "detected_early": early,
        "false_alarm": false_alarms,
        "tpr": detected / len(failed) if failed else float("nan"),
        "tpr_early": early / len(failed) if failed else float("nan"),
        "fpr": false_alarms / len(ok) if ok else float("nan"),
        "lead_s": float(np.mean(leads)) if leads else float("nan"),
    }


def auroc(episodes: list[DetectionEpisode]) -> float:
    """Area under the ROC curve of the episode maximum as a failed-vs-successful classifier."""
    pos = [np.max(ep.values) for ep in episodes if not ep.success and len(ep.values)]
    neg = [np.max(ep.values) for ep in episodes if ep.success and len(ep.values)]
    if not pos or not neg:
        return float("nan")
    pos, neg = np.asarray(pos)[:, None], np.asarray(neg)[None, :]
    return float(((pos > neg).sum() + 0.5 * (pos == neg).sum()) / (pos.size * neg.size))


def threshold_at_fpr(episodes: list[DetectionEpisode], fpr: float) -> float:
    """Smallest threshold whose false-alarm rate on the given successful episodes is at most ``fpr``."""
    maxima = np.sort([np.max(ep.values) for ep in episodes if ep.success and len(ep.values)])
    if len(maxima) == 0:
        return float("inf")
    allowed = int(math.floor(fpr * len(maxima)))
    return float(maxima[len(maxima) - 1 - allowed])
