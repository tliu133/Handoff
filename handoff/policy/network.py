"""Denoising network for co-training on human and robot data.

Layout (following the finding that the two embodiments should share a trunk but not their
input/output layers):

    low-dim obs --[stem, one per embodiment]--+
    images -------[CNN, shared]---------------+--> fuse --> conditioning vector
    noisy actions --[input layer, per embodiment]--> 1-D U-Net (shared) --[head, per embodiment]--> noise

``embodiment_layers="shared"`` collapses the per-embodiment layers into one set, which is the
ablation without embodiment-specific parameters.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from handoff.data.episode import EMBODIMENTS


class SinusoidalEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / (half - 1))
        args = t.float()[:, None] * freqs[None]
        return torch.cat([args.sin(), args.cos()], dim=-1)


class ConvBlock(nn.Sequential):
    def __init__(self, c_in: int, c_out: int, kernel: int = 5, groups: int = 8):
        super().__init__(nn.Conv1d(c_in, c_out, kernel, padding=kernel // 2), nn.GroupNorm(groups, c_out), nn.Mish())


class FilmResBlock(nn.Module):
    """Two conv blocks; the conditioning vector scales and shifts the features in between."""

    def __init__(self, c_in: int, c_out: int, cond_dim: int):
        super().__init__()
        self.block1 = ConvBlock(c_in, c_out)
        self.block2 = ConvBlock(c_out, c_out)
        self.film = nn.Linear(cond_dim, 2 * c_out)
        self.skip = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.block1(x)
        scale, shift = self.film(cond).unsqueeze(-1).chunk(2, dim=1)
        h = self.block2(h * (1 + scale) + shift)
        return h + self.skip(x)


class Unet1D(nn.Module):
    """Small temporal U-Net over the action chunk (the horizon must be divisible by 2**(levels-1))."""

    def __init__(self, in_dim: int, cond_dim: int, dims: tuple[int, ...] = (64, 128)):
        super().__init__()
        self.down = nn.ModuleList()
        self.pool = nn.ModuleList()
        c = in_dim
        for i, d in enumerate(dims):
            self.down.append(nn.ModuleList([FilmResBlock(c, d, cond_dim), FilmResBlock(d, d, cond_dim)]))
            self.pool.append(nn.Conv1d(d, d, 3, stride=2, padding=1) if i < len(dims) - 1 else nn.Identity())
            c = d
        self.mid = FilmResBlock(c, c, cond_dim)
        self.up = nn.ModuleList()
        self.unpool = nn.ModuleList()
        for d in reversed(dims[:-1]):
            self.unpool.append(nn.ConvTranspose1d(c, c, 4, stride=2, padding=1))
            self.up.append(nn.ModuleList([FilmResBlock(c + d, d, cond_dim), FilmResBlock(d, d, cond_dim)]))
            c = d
        self.out_dim = c

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        skips = []
        for (b1, b2), pool in zip(self.down, self.pool, strict=True):
            x = b2(b1(x, cond), cond)
            skips.append(x)
            x = pool(x)
        x = self.mid(x, cond)
        for unpool, (b1, b2), skip in zip(self.unpool, self.up, reversed(skips[:-1]), strict=True):
            x = b2(b1(torch.cat([unpool(x), skip], dim=1), cond), cond)
        return x


class SpatialSoftmax(nn.Module):
    """Expected image coordinates of every feature map (keeps where things are, drops texture)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        probs = torch.softmax(x.flatten(2), dim=-1).view(b, c, h, w)
        ys = torch.linspace(-1, 1, h, device=x.device)
        xs = torch.linspace(-1, 1, w, device=x.device)
        return torch.cat([(probs.sum(2) * xs).sum(-1), (probs.sum(3) * ys).sum(-1)], dim=1)


class ImageEncoder(nn.Module):
    """Compact CNN for small images. ``backbone="resnet18"`` uses torchvision when it is installed."""

    def __init__(self, backbone: str = "small", out_dim: int = 64):
        super().__init__()
        if backbone == "resnet18":
            from torchvision.models import resnet18

            net = resnet18(weights=None, norm_layer=lambda c: nn.GroupNorm(c // 16, c))
            self.features = nn.Sequential(*list(net.children())[:-2])
            channels = 512
        elif backbone == "small":
            layers, c = [], 3
            for d in (32, 64, 64):
                layers += [nn.Conv2d(c, d, 3, stride=2, padding=1), nn.GroupNorm(8, d), nn.Mish()]
                c = d
            self.features = nn.Sequential(*layers)
            channels = c
        else:
            raise ValueError(f"unknown backbone {backbone!r}")
        self.pool = SpatialSoftmax()
        self.proj = nn.Linear(2 * channels, out_dim)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """``images``: (B, H, W, 3) uint8 or float in [0, 255]."""
        x = images.float().permute(0, 3, 1, 2) / 255.0 - 0.5
        return self.proj(self.pool(self.features(x)))


class CoTrainNet(nn.Module):
    def __init__(
        self,
        low_dim: int,
        action_dim: int = 5,
        n_obs: int = 2,
        cond_dim: int = 128,
        unet_dims: tuple[int, ...] = (64, 128),
        cameras: tuple[str, ...] = (),
        image_backbone: str = "small",
        embodiment_layers: str = "separate",
    ):
        super().__init__()
        if embodiment_layers not in ("separate", "shared"):
            raise ValueError(embodiment_layers)
        self.cameras = tuple(cameras)
        self.n_obs = n_obs
        self.keys = EMBODIMENTS if embodiment_layers == "separate" else ("all",)
        width = unet_dims[0]
        self.stem = nn.ModuleDict(
            {
                k: nn.Sequential(nn.Linear(low_dim * n_obs, cond_dim), nn.Mish(), nn.Linear(cond_dim, cond_dim))
                for k in self.keys
            }
        )
        self.image_encoder = nn.ModuleDict({cam: ImageEncoder(image_backbone) for cam in self.cameras})
        image_feat = 64 * n_obs * len(self.cameras)
        self.fuse = nn.Sequential(nn.Linear(cond_dim + image_feat, cond_dim), nn.Mish(), nn.Linear(cond_dim, cond_dim))
        self.time = nn.Sequential(SinusoidalEmbedding(64), nn.Linear(64, cond_dim), nn.Mish())
        self.action_in = nn.ModuleDict({k: nn.Conv1d(action_dim, width, 1) for k in self.keys})
        self.trunk = Unet1D(width, 2 * cond_dim, unet_dims)
        self.head = nn.ModuleDict(
            {k: nn.Sequential(ConvBlock(self.trunk.out_dim, width), nn.Conv1d(width, action_dim, 1)) for k in self.keys}
        )

    def _per_embodiment(self, layers: nn.ModuleDict, x: torch.Tensor, embodiment: torch.Tensor) -> torch.Tensor:
        if len(self.keys) == 1:
            return layers["all"](x)
        out = None
        for i, key in enumerate(self.keys):
            sel = embodiment == i
            if not sel.any():
                continue
            y = layers[key](x[sel])
            if out is None:
                out = y.new_zeros((x.shape[0], *y.shape[1:]))
            out[sel] = y
        return out

    def encode(self, low: torch.Tensor, embodiment: torch.Tensor, images: dict[str, torch.Tensor] | None = None):
        """Conditioning vector of an observation window: (B, n_obs, low_dim) [+ images] -> (B, cond_dim)."""
        feats = [self._per_embodiment(self.stem, low.flatten(1), embodiment)]
        for cam in self.cameras:
            frames = images[cam]  # (B, n_obs, H, W, 3)
            b = frames.shape[0]
            feats.append(self.image_encoder[cam](frames.flatten(0, 1)).view(b, -1))
        return self.fuse(torch.cat(feats, dim=-1))

    def forward(self, noisy: torch.Tensor, t: torch.Tensor, cond: torch.Tensor, embodiment: torch.Tensor):
        """Predict the noise in ``noisy`` (B, horizon, action_dim)."""
        x = self._per_embodiment(self.action_in, noisy.transpose(1, 2), embodiment)
        x = self.trunk(x, torch.cat([cond, self.time(t)], dim=-1))
        return self._per_embodiment(self.head, x, embodiment).transpose(1, 2)
