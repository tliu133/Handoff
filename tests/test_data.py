import numpy as np
import pytest

from handoff.data.episode import Episode, load_episodes, save_episodes, summarize
from handoff.policy.dataset import MixedSampler, Normalizer, WindowDataset, lowdim_features, lowdim_size


def test_episode_roundtrip(tmp_path, episode_factory):
    ep = episode_factory(images=("front",))
    ep.mask[:10] = False
    ep.meta = {"zone": 2}
    save_episodes([ep, episode_factory(embodiment="human", source="hand", seed=1)], tmp_path)
    save_episodes([episode_factory(seed=2)], tmp_path)  # appends, does not overwrite
    loaded = load_episodes(tmp_path)
    assert len(loaded) == 3
    back = loaded[0]
    assert np.array_equal(back.ee, ep.ee) and np.array_equal(back.mask, ep.mask)
    assert back.images["front"].dtype == np.uint8 and back.meta == {"zone": 2}
    assert loaded[1].embodiment == "human" and loaded[1].joints is None


def test_episode_validation():
    with pytest.raises(ValueError):
        Episode(ee=np.zeros((5, 5)), action=np.zeros((4, 5)))
    with pytest.raises(ValueError):
        Episode(ee=np.zeros((5, 5)), action=np.zeros((5, 5)), embodiment="dog")
    with pytest.raises(ValueError):
        Episode(ee=np.zeros((5, 5)), action=np.zeros((5, 5)), env=np.zeros((3, 6)))


def test_summary_counts_labelled_time(episode_factory):
    takeover = episode_factory(n=60, source="takeover")
    takeover.mask[:] = False
    takeover.mask[20:50] = True
    s = summarize([episode_factory(n=30), takeover])
    assert s["robot/demo"]["labelled_s"] == pytest.approx(1.0)
    assert s["robot/takeover"]["labelled_s"] == pytest.approx(1.0)
    assert s["robot/takeover"]["steps"] == 60


def test_windows_follow_mask_and_pad(episode_factory):
    ep = episode_factory(n=20)
    ep.mask[:] = False
    ep.mask[[0, 19]] = True
    data = WindowDataset([ep], n_obs=2, horizon=8, min_labelled=1)
    assert len(data) == 2
    assert data.low.shape == (2, 2, lowdim_size(True)) and data.action.shape == (2, 8, 5)
    assert np.allclose(data.low[0, 0], data.low[0, 1])  # first step: history padded with itself
    assert np.allclose(data.action[1], ep.action[19])  # last step: future padded with the last action
    assert data.weight[0].tolist() == [1.0] + [0.0] * 7 and data.weight[1].all()
    # a single labelled step in the middle of an episode is too short to learn a chunk from
    assert len(WindowDataset([ep], n_obs=2, horizon=8)) == 1


def test_lowdim_features_are_relative(episode_factory):
    ep = episode_factory()
    f = lowdim_features(ep.ee, ep.env)
    assert f.shape == (len(ep), 17)
    assert np.allclose(f[:, 11:14], ep.env[:, :3] - ep.ee[:, :3])
    assert lowdim_features(ep.ee, None).shape == (len(ep), 5)


def test_normalizer_roundtrip():
    x = np.random.default_rng(0).normal(size=(100, 4)).astype(np.float32)
    x[:, 3] = 2.0  # constant column must not divide by zero
    norm = Normalizer.fit(x)
    z = norm.encode(x)
    assert z.min() >= -1 - 1e-5 and z.max() <= 1 + 1e-5
    assert np.allclose(norm.decode(z), x, atol=1e-5)
    assert np.allclose(Normalizer.from_state(norm.state()).lo, norm.lo)


def test_mixed_sampler_ratio(episode_factory):
    eps = [episode_factory(seed=i) for i in range(2)] + [
        episode_factory(embodiment="human", source="hand", seed=9)
    ] * 10
    data = WindowDataset(eps)
    idx = MixedSampler(data, 0.25, np.random.default_rng(0)).sample(64)
    assert (data.embodiment[idx] == 1).sum() == 16
    # with one embodiment only the ratio is ignored
    only_robot = WindowDataset(eps[:2])
    idx = MixedSampler(only_robot, 0.5, np.random.default_rng(0)).sample(32)
    assert (only_robot.embodiment[idx] == 0).all()
