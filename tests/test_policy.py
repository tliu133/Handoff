import numpy as np
import torch

from handoff.policy.diffusion import Diffusion, cosine_alphas_cumprod
from handoff.policy.network import CoTrainNet
from handoff.policy.policy import DiffusionPolicy, PolicyConfig, PolicyRunner
from handoff.policy.train import TrainConfig, train_policy

SMALL = dict(cond_dim=32, unet_dims=(16, 32), n_train_steps=20, n_infer_steps=4)


def test_schedule_is_monotone():
    acp = cosine_alphas_cumprod(50)
    assert acp[0] > 0.99 and acp[-1] < 0.01
    assert (acp[1:] < acp[:-1]).all()


def test_sampler_recovers_a_point_mass():
    """With a perfect noise model for data concentrated at one point, DDIM lands on that point."""
    diff = Diffusion(50, 10)
    target = torch.tensor([0.3, -0.5, 0.1, 0.0, 0.8]).expand(4, 8, 5)

    def model(x, t, cond=None):
        a = diff.alphas_cumprod[t].view(-1, 1, 1)
        return (x - a.sqrt() * target) / (1 - a).sqrt()

    out = diff.sample(model, (4, 8, 5), cond=torch.zeros(4, 1))
    assert torch.allclose(out, target, atol=1e-3)


def test_network_shapes_and_embodiment_layers():
    net = CoTrainNet(low_dim=17, n_obs=2, cond_dim=32, unet_dims=(16, 32))
    low = torch.randn(6, 2, 17)
    emb = torch.tensor([0, 0, 0, 1, 1, 1])
    cond = net.encode(low, emb)
    out = net(torch.randn(6, 16, 5), torch.randint(0, 50, (6,)), cond, emb)
    assert cond.shape == (6, 32) and out.shape == (6, 16, 5)

    # a batch of human samples must leave the robot-only layers untouched
    net.zero_grad()
    human = torch.ones(4, dtype=torch.long)
    net(
        torch.randn(4, 16, 5), torch.randint(0, 50, (4,)), net.encode(torch.randn(4, 2, 17), human), human
    ).sum().backward()
    assert all(p.grad is None or p.grad.abs().sum() == 0 for p in net.head["robot"].parameters())
    assert any(p.grad.abs().sum() > 0 for p in net.head["human"].parameters())
    assert any(p.grad.abs().sum() > 0 for p in net.trunk.parameters())

    shared = CoTrainNet(low_dim=17, cond_dim=32, unet_dims=(16, 32), embodiment_layers="shared")
    assert list(shared.head.keys()) == ["all"]
    assert sum(p.numel() for p in shared.parameters()) < sum(p.numel() for p in net.parameters())


def test_training_reduces_loss_and_checkpoint_roundtrip(tmp_path, episode_factory):
    episodes = [episode_factory(seed=i) for i in range(6)]
    episodes += [episode_factory(embodiment="human", source="hand", seed=100 + i) for i in range(6)]
    cfg = PolicyConfig(**SMALL)
    first = train_policy(episodes, cfg, TrainConfig(steps=20, batch_size=32, log_every=1000), log=None)
    policy = train_policy(episodes, cfg, TrainConfig(steps=300, batch_size=32, log_every=1000), log=None)
    assert policy.meta["final_loss"] < 0.6 * first.meta["final_loss"]
    assert policy.meta["windows"] == {"robot": 240, "human": 240}

    path = policy.save(tmp_path / "policy.pt")
    loaded = DiffusionPolicy.load(path)
    low = np.random.default_rng(0).normal(size=(2, 17)).astype(np.float32) * 0.05
    a = policy.plan(low, n_samples=3, generator=torch.Generator().manual_seed(1))
    b = loaded.plan(low, n_samples=3, generator=torch.Generator().manual_seed(1))
    assert a.samples.shape == (3, 16, 5) and a.actions.shape == (16, 5) and a.embedding.shape == (32,)
    assert np.allclose(a.samples, b.samples, atol=1e-5)
    c = policy.plan(low, n_samples=3, embodiment="human", generator=torch.Generator().manual_seed(1))
    assert not np.allclose(a.samples, c.samples, atol=1e-3)


def test_policy_learns_to_follow_the_data(episode_factory):
    """On straight-line episodes the predicted chunk should continue along the line."""
    episodes = [episode_factory(n=30, seed=i) for i in range(20)]
    cfg = PolicyConfig(cond_dim=64, unet_dims=(32, 64))
    policy = train_policy(episodes, cfg, TrainConfig(steps=1200, batch_size=64, log_every=5000), log=None)
    ep = episodes[3]
    obs = {"ee": ep.ee[10], "env": ep.env[10]}
    runner = PolicyRunner(policy, n_samples=4)
    action, plan = runner.act(obs)
    assert plan is not None and plan.step == 0
    err = np.abs(plan.actions - ep.action[10:26]).mean()
    span = np.abs(ep.action[-1] - ep.action[0]).max()
    assert err < 0.25 * span


def test_runner_replans_every_n_steps(episode_factory):
    policy = train_policy([episode_factory()], PolicyConfig(n_action_steps=4, **SMALL), TrainConfig(steps=5), log=None)
    ep = episode_factory()
    runner = PolicyRunner(policy, n_samples=2)
    planned = []
    for t in range(10):
        _, plan = runner.act({"ee": ep.ee[t], "env": ep.env[t]})
        planned.append(plan is not None)
    assert planned == [True, False, False, False, True, False, False, False, True, False]
    runner.reset()
    assert runner.act({"ee": ep.ee[0], "env": ep.env[0]})[1].step == 0


def test_image_policy_runs(episode_factory):
    episodes = [episode_factory(n=20, seed=i, images=("front",)) for i in range(2)]
    cfg = PolicyConfig(use_env=False, cameras=("front",), **SMALL)
    policy = train_policy(episodes, cfg, TrainConfig(steps=3, batch_size=8), log=None)
    runner = PolicyRunner(policy, n_samples=2)
    ep = episodes[0]
    action, plan = runner.act({"ee": ep.ee[0], "images": {"front": ep.images["front"][0]}})
    assert action.shape == (5,) and np.isfinite(plan.samples).all()


def test_windows_inside_takeover_segments_do_not_learn_from_other_steps(episode_factory):
    from handoff.policy.dataset import WindowDataset, labelled_windows

    mask = np.zeros(60, dtype=bool)
    mask[10:30] = True  # a takeover in the middle of an episode
    mask[50:60] = True  # one that lasts until the end
    starts, ends = labelled_windows(mask, min_labelled=8)
    assert starts.tolist() == [*range(10, 23), *range(50, 60)]
    assert set(ends[:13]) == {30} and set(ends[13:]) == {60}

    ep = episode_factory(60)
    ep.mask = mask
    ep.action[30:50] = 99.0  # whatever happened after the hand-back must not become a target
    data = WindowDataset([ep], n_obs=2, horizon=16)
    assert len(data) == 23
    first, last_mid, tail = data.weight[0], data.weight[12], data.weight[-1]
    assert first.all()  # 16 labelled steps follow step 10
    assert last_mid.tolist() == [1.0] * 8 + [0.0] * 8
    assert tail.all()  # past the end of the episode the last action is repeated
    assert (data.action[data.weight > 0] < 99).all()
    assert WindowDataset([episode_factory(40)]).weight.all()


def test_weighted_loss_ignores_switched_off_steps():
    from handoff.policy.diffusion import Diffusion

    diffusion = Diffusion()
    x0 = torch.zeros(4, 16, 5)

    def model(x, t):
        out = torch.zeros_like(x)
        out[:, 8:] = 1e3  # garbage in the second half of the chunk
        return out

    weight = torch.zeros(4, 16)
    weight[:, :8] = 1.0
    torch.manual_seed(0)
    masked = diffusion.loss(model, x0, weight=weight)
    torch.manual_seed(0)
    full = diffusion.loss(model, x0)
    assert masked < 5.0 < full
