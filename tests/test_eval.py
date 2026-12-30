import numpy as np
import pytest

from handoff.eval.metrics import (
    DetectionEpisode,
    auroc,
    detection_metrics,
    format_rate,
    success_summary,
    threshold_at_fpr,
    wilson_interval,
)


def test_wilson_interval_known_values():
    lo, hi = wilson_interval(8, 10)
    assert lo == pytest.approx(0.4902, abs=1e-3) and hi == pytest.approx(0.9433, abs=1e-3)
    assert wilson_interval(0, 0) == (0.0, 1.0)
    lo, hi = wilson_interval(20, 20)
    assert hi == 1.0 and 0.8 < lo < 0.9
    lo, hi = wilson_interval(0, 20)
    assert lo == 0.0 and 0.1 < hi < 0.2


def test_success_summary_and_format():
    s = success_summary([True] * 15 + [False] * 5)
    assert s["n"] == 20 and s["successes"] == 15 and s["rate"] == 0.75
    assert format_rate(s).startswith("15/20 (75%, 95% CI ")


def _ep(values, success, failure_step=None):
    values = np.asarray(values, dtype=float)
    return DetectionEpisode(np.arange(len(values)) * 8, values, success, failure_step)


def test_detection_metrics_counts_and_lead_time():
    episodes = [
        _ep([0, 0, 5, 5], False, failure_step=40),  # alarm at step 16, 24 steps early
        _ep([0, 0, 0, 5], False, failure_step=8),  # alarm at step 24, 16 steps late
        _ep([0, 0, 0, 0], False, failure_step=8),  # missed
        _ep([0, 0, 0, 0], True),
        _ep([0, 3, 0, 0], True),  # false alarm
    ]
    m = detection_metrics(episodes, threshold=1.0, fps=8.0)
    assert (m["n_failed"], m["n_success"]) == (3, 2)
    assert (m["detected"], m["detected_early"], m["false_alarm"]) == (2, 1, 1)
    assert m["tpr"] == pytest.approx(2 / 3) and m["fpr"] == 0.5
    assert m["lead_s"] == pytest.approx((24 - 16) / 2 / 8.0)


def test_auroc_and_threshold_at_fpr():
    good = [_ep([0.1 * i], True) for i in range(10)]  # maxima 0.0 .. 0.9
    bad = [_ep([2.0], False, 0), _ep([0.45], False, 0)]
    assert auroc(good + bad) == pytest.approx((10 + 5) / 20)
    assert np.isnan(auroc(good))
    assert threshold_at_fpr(good, 0.0) == pytest.approx(0.9)
    thr = threshold_at_fpr(good, 0.2)
    assert sum(ep.values.max() > thr for ep in good) == 2
