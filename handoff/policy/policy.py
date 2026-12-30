"""Diffusion policy wrapper: normalisation, sampling, checkpoints and receding-horizon execution."""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from handoff.data.episode import EMBODIMENTS
from handoff.policy.dataset import Normalizer, lowdim_features, lowdim_size
from handoff.policy.diffusion import Diffusion
from handoff.policy.network import CoTrainNet


@dataclass
class PolicyConfig:
    n_obs: int = 2
    horizon: int = 16
    n_action_steps: int = 8
    use_env: bool = True  # privileged object state (simulation); set False for image policies
    cameras: tuple[str, ...] = ()
    image_backbone: str = "small"
    cond_dim: int = 128
    unet_dims: tuple[int, ...] = (64, 128)
    embodiment_layers: str = "separate"
    n_train_steps: int = 50
    n_infer_steps: int = 10

    def __post_init__(self) -> None:
        self.cameras = tuple(self.cameras)
        self.unet_dims = tuple(self.unet_dims)
        if self.horizon % (2 ** (len(self.unet_dims) - 1)):
            raise ValueError("horizon must be divisible by 2**(len(unet_dims) - 1)")
        if not 0 < self.n_action_steps <= self.horizon:
            raise ValueError("n_action_steps must be in 1..horizon")


@dataclass
class Plan:
    """Everything the policy produced at one replanning step; the monitor reads this."""

    samples: np.ndarray  # (K, horizon, 5) action chunks in normalised units
    actions: np.ndarray  # (horizon, 5) the chunk that will be executed, in real units
    embedding: np.ndarray  # (cond_dim,) conditioning vector of the observation
    step: int = 0


class DiffusionPolicy:
    def __init__(self, cfg: PolicyConfig, low_norm: Normalizer, act_norm: Normalizer, device: str = "cpu"):
        self.cfg = cfg
        self.low_norm, self.act_norm = low_norm, act_norm
        self.device = torch.device(device)
        self.net = CoTrainNet(
            low_dim=lowdim_size(cfg.use_env),
            n_obs=cfg.n_obs,
            cond_dim=cfg.cond_dim,
            unet_dims=cfg.unet_dims,
            cameras=cfg.cameras,
            image_backbone=cfg.image_backbone,
            embodiment_layers=cfg.embodiment_layers,
        ).to(self.device)
        self.diffusion = Diffusion(cfg.n_train_steps, cfg.n_infer_steps)
        self.meta: dict[str, Any] = {}

    # ------------------------------------------------------------------ training
    def loss(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        low = self.low_norm.encode(batch["low"].to(self.device))
        emb = batch["embodiment"].to(self.device)
        images = {cam: batch[f"image.{cam}"].to(self.device) for cam in self.cfg.cameras}
        cond = self.net.encode(low, emb, images)
        x0 = self.act_norm.encode(batch["action"].to(self.device))
        weight = batch["weight"].to(self.device) if "weight" in batch else None
        return self.diffusion.loss(self.net, x0, weight=weight, cond=cond, embodiment=emb)

    # ------------------------------------------------------------------ inference
    @torch.no_grad()
    def embed(
        self, low: np.ndarray, images: dict[str, np.ndarray] | None = None, embodiment: str = "robot"
    ) -> np.ndarray:
        """Conditioning vectors for a batch of observation windows (B, n_obs, low_dim)."""
        self.net.eval()
        low_t = self.low_norm.encode(torch.as_tensor(low, dtype=torch.float32, device=self.device))
        emb = torch.full((low_t.shape[0],), EMBODIMENTS.index(embodiment), device=self.device)
        imgs = {c: torch.as_tensor(images[c], device=self.device) for c in self.cfg.cameras} if self.cfg.cameras else {}
        return self.net.encode(low_t, emb, imgs).cpu().numpy()

    @torch.no_grad()
    def plan(
        self,
        low: np.ndarray,
        images: dict[str, np.ndarray] | None = None,
        n_samples: int = 1,
        embodiment: str = "robot",
        generator: torch.Generator | None = None,
    ) -> Plan:
        """Sample ``n_samples`` action chunks for one observation window (n_obs, low_dim)."""
        self.net.eval()
        low_t = self.low_norm.encode(torch.as_tensor(low[None], dtype=torch.float32, device=self.device))
        emb = torch.full((1,), EMBODIMENTS.index(embodiment), device=self.device)
        imgs = (
            {c: torch.as_tensor(images[c][None], device=self.device) for c in self.cfg.cameras}
            if self.cfg.cameras
            else {}
        )
        cond = self.net.encode(low_t, emb, imgs)
        samples = self.diffusion.sample(
            self.net,
            (n_samples, self.cfg.horizon, 5),
            generator=generator,
            cond=cond.expand(n_samples, -1),
            embodiment=emb.expand(n_samples),
        )
        return Plan(
            samples=samples.cpu().numpy(),
            actions=self.act_norm.decode(samples[0]).cpu().numpy(),
            embedding=cond[0].cpu().numpy(),
        )

    # ------------------------------------------------------------------ checkpoints
    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "config": asdict(self.cfg),
                "low_norm": self.low_norm.state(),
                "act_norm": self.act_norm.state(),
                "state_dict": self.net.state_dict(),
                "meta": self.meta,
            },
            path,
        )
        return path

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> DiffusionPolicy:
        ckpt = torch.load(path, map_location=device, weights_only=True)
        policy = cls(
            PolicyConfig(**ckpt["config"]),
            Normalizer.from_state(ckpt["low_norm"]),
            Normalizer.from_state(ckpt["act_norm"]),
            device=device,
        )
        policy.net.load_state_dict(ckpt["state_dict"])
        policy.meta = ckpt.get("meta", {})
        return policy


@dataclass
class PolicyRunner:
    """Executes a policy chunk by chunk: plan, run ``n_action_steps`` actions, plan again."""

    policy: DiffusionPolicy
    n_samples: int = 8
    seed: int = 0
    _obs: deque = field(default_factory=deque, repr=False)
    _queue: deque = field(default_factory=deque, repr=False)

    def __post_init__(self) -> None:
        self._gen = torch.Generator().manual_seed(self.seed)
        self._step = 0

    def reset(self, seed: int | None = None) -> None:
        """Forget the observation history and any queued actions (start of an episode or hand-back)."""
        self._obs.clear()
        self._queue.clear()
        self._step = 0
        if seed is not None:
            self._gen.manual_seed(seed)

    def observe(self, obs: dict[str, Any]) -> None:
        """Feed an observation without acting (keeps the history fresh while a person is in control)."""
        cfg = self.policy.cfg
        low = lowdim_features(obs["ee"], obs["env"] if cfg.use_env else None)
        images = {c: obs["images"][c] for c in cfg.cameras} if cfg.cameras else {}
        if not self._obs:
            self._obs.extend([(low, images)] * cfg.n_obs)
        else:
            self._obs.append((low, images))
            while len(self._obs) > cfg.n_obs:
                self._obs.popleft()

    def act(self, obs: dict[str, Any]) -> tuple[np.ndarray, Plan | None]:
        """Next action; the second value is the new plan on steps where the policy replanned."""
        self.observe(obs)
        plan = None
        if not self._queue:
            cfg = self.policy.cfg
            low = np.stack([o[0] for o in self._obs])
            images = {c: np.stack([o[1][c] for o in self._obs]) for c in cfg.cameras}
            plan = self.policy.plan(low, images, n_samples=self.n_samples, generator=self._gen)
            plan.step = self._step
            self._queue.extend(plan.actions[: cfg.n_action_steps])
        self._step += 1
        return np.asarray(self._queue.popleft(), dtype=np.float32), plan
