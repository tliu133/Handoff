import math

import numpy as np
import pytest

from handoff.monitor.conformal import conformal_quantile, episode_max, min_calibration_episodes
from handoff.monitor.monitor import Monitor, smooth
from handoff.monitor.scores import EmbeddingDistance, chunk_consistency, energy_distance, sample_spread
from handoff.policy.policy import Plan


def _plan(samples, embedding=None, step=0):
    return Plan(
        samples=samples, actions=samples[0], embedding=np.zeros(4) if embedding is None else embedding, step=step
    )


def test_spread_grows_with_disagreement():
    rng = np.random.default_rng(0)
    base = rng.normal(size=(1, 16, 5))
    tight = base + 0.01 * rng.normal(size=(8, 16, 5))
    loose = base + 0.3 * rng.normal(size=(8, 16, 5))
    assert sample_spread(np.repeat(base, 8, 0)) < 1e-9
    assert sample_spread(tight) == pytest.approx(0.01, rel=0.3)
    assert sample_spread(loose) > 10 * sample_spread(tight)
    assert sample_spread(base) == 0.0  # a single sample carries no spread


def test_energy_distance_properties():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(64, 6)), rng.normal(size=(64, 6))
    shifted = b + 2.0
    assert energy_distance(a, a) == 0.0
    assert energy_distance(a, b) < 0.1
    assert energy_distance(a, shifted) > 5 * energy_distance(a, b)


def test_consistency_compares_the_overlap():
    rng = np.random.default_rng(0)
    prev = rng.normal(size=(8, 16, 5)) * 0.01 + np.linspace(0, 1, 16)[None, :, None]
    follow_up = np.concatenate([prev[:, 8:], prev[:, -1:].repeat(8, 1)], axis=1)  # same plan, shifted by 8 steps
    other = follow_up + 0.5
    assert chunk_consistency(prev, follow_up, executed=8) == pytest.approx(0.0, abs=1e-6)
    assert chunk_consistency(prev, other, executed=8) > 0.3
    assert chunk_consistency(prev, other, executed=16) == 0.0  # nothing overlaps


def test_embedding_distance_flags_far_points():
    rng = np.random.default_rng(0)
    bank = rng.normal(size=(500, 8))
    dist = EmbeddingDistance(k=5).fit(bank)
    inside = np.mean([dist(x) for x in rng.normal(size=(50, 8))])
    outside = np.mean([dist(x) for x in rng.normal(size=(50, 8)) + 6.0])
    assert outside > 3 * inside
    loo = dist.leave_one_out()
    assert loo.shape == (500,) and abs(loo.mean() - inside) < 0.5 * inside


def test_conformal_quantile():
    values = np.arange(1, 20)  # 19 values
    assert conformal_quantile(values, 0.05) == 19  # ceil(20 * 0.95) = 19th smallest
    assert conformal_quantile(values, 0.5) == 10
    assert conformal_quantile(values[:5], 0.05) == math.inf  # too few runs for 5 %
    assert min_calibration_episodes(0.05) == 19
    with pytest.raises(ValueError):
        conformal_quantile([], 0.1)


def test_conformal_coverage_on_exchangeable_data():
    """Empirical false-alarm rate of the threshold stays near alpha."""
    rng = np.random.default_rng(0)
    alarms = []
    for _ in range(300):
        cal = [rng.normal(size=30) for _ in range(39)]
        thr = conformal_quantile(episode_max(cal), 0.1)
        alarms.append(rng.normal(size=30).max() > thr)
    assert 0.05 < np.mean(alarms) < 0.15


def test_monitor_calibrates_and_alarms():
    rng = np.random.default_rng(0)
    monitor = Monitor(EmbeddingDistance().fit(rng.normal(size=(200, 4))), n_action_steps=8, smoothing=0.0)

    def run(n_plans, spread, shift=0.0):
        monitor.reset()
        raws = []
        for i in range(n_plans):
            samples = rng.normal(size=(8, 16, 5)) * spread
            raws.append(monitor.update(_plan(samples, rng.normal(size=4) + shift, step=8 * i)))
        return raws

    first = run(3, 0.05)
    assert not monitor.calibrated and not first[0].alarm and first[0].raw["consistency"] == 0.0
    assert first[1].raw["consistency"] > 0.0

    calibration = []
    for _ in range(25):
        readings = run(10, 0.05)
        calibration.append({k: np.array([r.raw[k] for r in readings]) for k in readings[0].raw})
    threshold = monitor.calibrate(calibration, alpha=0.1)
    assert np.isfinite(threshold) and monitor.n_calibration == 25

    assert sum(r.alarm for r in run(10, 0.05)) <= 1
    assert any(r.alarm for r in run(10, 0.5))  # the samples disagree
    assert any(r.alarm for r in run(10, 0.05, shift=8.0))  # the observation is unfamiliar
    # thresholds for single scores come from the same calibration runs
    assert np.isfinite(monitor.threshold_for(calibration, "spread", 0.1))
    assert np.isfinite(monitor.threshold_for(calibration, "spread+embed", 0.1))


def test_monitor_state_roundtrip(tmp_path):
    monitor = Monitor(None)
    cal = [{"spread": np.array([0.1, 0.2]), "embed": np.array([0.0, 0.0]), "consistency": np.array([0.0, 0.1])}] * 12
    monitor.calibrate(cal, alpha=0.1)
    monitor.save(tmp_path / "monitor.json")
    other = Monitor(None).load_state(tmp_path / "monitor.json")
    assert other.threshold == monitor.threshold and other.loc == monitor.loc


def test_smoothing():
    assert np.allclose(smooth(np.array([1.0, 0.0, 0.0]), 0.5), [1.0, 0.5, 0.25])
    assert np.allclose(smooth(np.array([1.0, 3.0]), 0.0), [1.0, 3.0])
