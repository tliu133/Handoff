"""Training loop for the co-trained diffusion policy.

    python -m handoff.policy.train --data data/robot data/human --out outputs/cotrain.pt --steps 4000

Human and robot windows are mixed with a fixed ratio in every batch. ``init`` continues from an
existing policy (used when retraining on aggregated takeover data).
"""

from __future__ import annotations

import argparse
import copy
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from handoff.data.episode import Episode, load_episodes
from handoff.policy.dataset import MixedSampler, Normalizer, WindowDataset
from handoff.policy.policy import DiffusionPolicy, PolicyConfig


@dataclass
class TrainConfig:
    steps: int = 4000
    batch_size: int = 128
    lr: float = 1e-3
    weight_decay: float = 1e-4
    human_ratio: float | None = 0.5  # share of human windows per batch; None = proportional to the data
    ema: float = 0.995
    image_shift: int = 4  # random translation of the images [px]
    seed: int = 0
    log_every: int = 500


def _augment(batch: dict[str, torch.Tensor], shift: int, rng: np.random.Generator) -> None:
    """Shift every image window by a random offset (same offset for all frames of a window)."""
    for key in [k for k in batch if k.startswith("image.")]:
        frames = batch[key]
        b, n, h, w, c = frames.shape
        stacked = frames.permute(0, 1, 4, 2, 3).reshape(b, n * c, h, w).float()
        padded = torch.nn.functional.pad(stacked, (shift, shift, shift, shift), mode="replicate")
        out = torch.empty_like(frames)
        for i in range(b):
            dx, dy = rng.integers(0, 2 * shift + 1, 2)
            crop = padded[i, :, dy : dy + h, dx : dx + w].reshape(n, c, h, w)
            out[i] = crop.permute(0, 2, 3, 1).to(frames.dtype)
        batch[key] = out


def train_policy(
    episodes: list[Episode],
    cfg: PolicyConfig | None = None,
    tc: TrainConfig | None = None,
    init: DiffusionPolicy | None = None,
    device: str = "cpu",
    log: Callable[[str], None] | None = print,
) -> DiffusionPolicy:
    tc = tc or TrainConfig()
    cfg = init.cfg if init is not None else (cfg or PolicyConfig())
    torch.manual_seed(tc.seed)
    rng = np.random.default_rng(tc.seed)
    data = WindowDataset(episodes, cfg.n_obs, cfg.horizon, cfg.use_env, cfg.cameras)
    if init is not None:
        policy = init
    else:
        policy = DiffusionPolicy(cfg, Normalizer.fit(data.low), Normalizer.fit(data.action), device=device)
    sampler = MixedSampler(data, tc.human_ratio, rng)
    net = policy.net
    ema = copy.deepcopy(net)
    opt = torch.optim.AdamW(net.parameters(), lr=tc.lr, weight_decay=tc.weight_decay)
    warmup = max(1, min(200, tc.steps // 10))

    def lr_scale(step: int) -> float:  # linear warm-up, then cosine decay
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + np.cos(np.pi * (step - warmup) / max(1, tc.steps - warmup)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_scale)
    losses: list[float] = []
    t0 = time.time()
    net.train()
    for step in range(1, tc.steps + 1):
        batch = data.batch(sampler.sample(tc.batch_size))
        if cfg.cameras and tc.image_shift > 0:
            _augment(batch, tc.image_shift, rng)
        loss = policy.loss(batch)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            decay = min(tc.ema, (1 + step) / (10 + step))
            for p_ema, p in zip(ema.parameters(), net.parameters(), strict=True):
                p_ema.lerp_(p, 1 - decay)
        losses.append(loss.item())
        if log and (step % tc.log_every == 0 or step == tc.steps):
            log(f"step {step}/{tc.steps}  loss {np.mean(losses[-tc.log_every :]):.4f}  {time.time() - t0:.0f}s")
    net.load_state_dict(ema.state_dict())
    net.eval()
    policy.meta = {
        "train": asdict(tc),
        "windows": {"robot": int(len(sampler.robot)), "human": int(len(sampler.human))},
        "final_loss": float(np.mean(losses[-100:])),
        "train_seconds": time.time() - t0,
    }
    return policy


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", type=Path, required=True, help="directories of episode files")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--human-ratio", type=float, default=0.5)
    ap.add_argument("--cameras", nargs="*", default=[], help="train from these cameras instead of object state")
    ap.add_argument("--backbone", default="small", choices=["small", "resnet18"])
    ap.add_argument("--shared-layers", action="store_true", help="no embodiment-specific layers (ablation)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    episodes = [ep for d in args.data for ep in load_episodes(d)]
    cfg = PolicyConfig(
        use_env=not args.cameras,
        cameras=tuple(args.cameras),
        image_backbone=args.backbone,
        embodiment_layers="shared" if args.shared_layers else "separate",
    )
    tc = TrainConfig(steps=args.steps, batch_size=args.batch_size, human_ratio=args.human_ratio, seed=args.seed)
    policy = train_policy(episodes, cfg, tc, device=args.device)
    print(f"saved {policy.save(args.out)}")


if __name__ == "__main__":
    main()
