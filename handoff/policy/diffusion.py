"""Noise schedule, training target and DDIM sampler for the action diffusion model."""

from __future__ import annotations

import math
from collections.abc import Callable

import torch


def cosine_alphas_cumprod(n_steps: int, s: float = 0.008) -> torch.Tensor:
    """Cumulative signal level of the cosine schedule (Nichol & Dhariwal, 2021)."""
    t = torch.linspace(0, n_steps, n_steps + 1, dtype=torch.float64) / n_steps
    f = torch.cos((t + s) / (1 + s) * math.pi / 2) ** 2
    betas = (1 - f[1:] / f[:-1]).clamp(max=0.999)
    return torch.cumprod(1 - betas, dim=0).float()


class Diffusion:
    """Epsilon-prediction DDPM training with deterministic DDIM sampling."""

    def __init__(self, n_train_steps: int = 50, n_infer_steps: int = 10):
        self.n_train_steps = n_train_steps
        self.n_infer_steps = n_infer_steps
        self.alphas_cumprod = cosine_alphas_cumprod(n_train_steps)

    def add_noise(self, x0: torch.Tensor, noise: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        a = self.alphas_cumprod.to(x0.device)[t].view(-1, *([1] * (x0.dim() - 1)))
        return a.sqrt() * x0 + (1 - a).sqrt() * noise

    def loss(self, model: Callable, x0: torch.Tensor, weight: torch.Tensor | None = None, **cond) -> torch.Tensor:
        """Noise-prediction loss. ``weight`` (B, H) switches individual steps of the chunk on or off."""
        t = torch.randint(0, self.n_train_steps, (x0.shape[0],), device=x0.device)
        noise = torch.randn_like(x0)
        pred = model(self.add_noise(x0, noise, t), t, **cond)
        if weight is None:
            return torch.nn.functional.mse_loss(pred, noise)
        err = ((pred - noise) ** 2).mean(dim=-1)
        return (err * weight).sum() / weight.sum().clamp_min(1.0)

    @torch.no_grad()
    def sample(self, model: Callable, shape: tuple[int, ...], generator: torch.Generator | None = None, **cond):
        device = next(iter(cond.values())).device if cond else torch.device("cpu")
        x = torch.randn(shape, generator=generator).to(device)
        acp = self.alphas_cumprod.to(device)
        steps = torch.linspace(self.n_train_steps - 1, 0, self.n_infer_steps).round().long().tolist()
        for i, t in enumerate(steps):
            a_t = acp[t]
            a_prev = acp[steps[i + 1]] if i + 1 < len(steps) else torch.tensor(1.0, device=device)
            eps = model(x, torch.full((shape[0],), t, device=device, dtype=torch.long), **cond)
            x0 = ((x - (1 - a_t).sqrt() * eps) / a_t.sqrt()).clamp(-1.5, 1.5)
            x = a_prev.sqrt() * x0 + (1 - a_prev).sqrt() * eps
        return x
