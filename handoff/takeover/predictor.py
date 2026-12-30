"""Failure predictor trained on when a person chose to take over.

Every planning step of earlier shared-control episodes becomes one example: the policy's
observation embedding and the three uncertainty scores are the input, and the label says whether
a real takeover started within ``lead_s`` seconds after that step. Takeovers in which the person
handed control straight back without doing anything count as "nothing was wrong".

The trained model plugs into :class:`handoff.monitor.monitor.Monitor` as an extra score named
``learned`` and is thresholded exactly like the others.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from handoff.monitor.scores import SCORE_NAMES
from handoff.policy.policy import Plan
from handoff.takeover.session import EpisodeLog
from handoff.takeover.state_machine import Mode


def real_takeover_steps(log: EpisodeLog, min_labelled: int = 5) -> list[int]:
    """Steps at which the robot asked or the person stepped in, for takeovers that involved actual driving."""
    out: list[int] = []
    pending: int | None = None
    labelled = np.asarray(log.labelled, dtype=bool)
    transitions = list(log.transitions)
    for i, (step, mode, _reason) in enumerate(transitions):
        if mode == Mode.REQUEST.value:
            pending = step
        elif mode == Mode.HUMAN.value:
            start = pending if pending is not None else step
            pending = None
            end = next((s for s, m, _ in transitions[i + 1 :] if m == Mode.AUTO.value), len(labelled))
            if labelled[step:end].sum() >= min_labelled:
                out.append(start)
    return out


def plan_examples(log: EpisodeLog, lead_s: float = 2.0) -> tuple[np.ndarray, np.ndarray]:
    """Features (P, D) and labels (P,) for the planning steps of one episode."""
    if not log.readings:
        return np.zeros((0, 0), dtype=np.float32), np.zeros(0, dtype=np.float32)
    raw = np.stack([[r.raw[n] for n in SCORE_NAMES] for r in log.readings])
    x = np.concatenate([np.stack(log.embeddings), raw], axis=1).astype(np.float32)
    steps = log.plan_steps()
    lead = int(round(lead_s * log.fps))
    y = np.zeros(len(steps), dtype=np.float32)
    for t in real_takeover_steps(log):
        y[(steps <= t) & (steps >= t - lead)] = 1.0
    return x, y


@dataclass
class PredictorConfig:
    hidden: int = 64
    epochs: int = 300
    lr: float = 3e-3
    weight_decay: float = 1e-3
    lead_s: float = 2.0
    seed: int = 0


class FailurePredictor:
    def __init__(self, cfg: PredictorConfig | None = None):
        self.cfg = cfg or PredictorConfig()
        self.net: nn.Module | None = None
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None
        self.stats: dict[str, float] = {}

    def fit(self, logs: list[EpisodeLog]) -> FailurePredictor:
        xs, ys = zip(*(plan_examples(log, self.cfg.lead_s) for log in logs if log.readings), strict=True)
        x, y = np.concatenate(xs), np.concatenate(ys)
        if y.sum() == 0 or y.sum() == len(y):
            raise ValueError("need both takeover and no-takeover examples to train the predictor")
        self.mean, self.std = x.mean(0), x.std(0) + 1e-6
        torch.manual_seed(self.cfg.seed)
        self.net = nn.Sequential(
            nn.Linear(x.shape[1], self.cfg.hidden), nn.Mish(), nn.Dropout(0.1), nn.Linear(self.cfg.hidden, 1)
        )
        xt = torch.as_tensor((x - self.mean) / self.std)
        yt = torch.as_tensor(y)
        pos_weight = torch.tensor((len(y) - y.sum()) / y.sum())
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.cfg.lr, weight_decay=self.cfg.weight_decay)
        self.net.train()
        for _ in range(self.cfg.epochs):
            loss = nn.functional.binary_cross_entropy_with_logits(self.net(xt).squeeze(1), yt, pos_weight=pos_weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
        self.net.eval()
        self.stats = {"examples": int(len(y)), "positives": int(y.sum()), "final_loss": float(loss.item())}
        return self

    @torch.no_grad()
    def logits(self, x: np.ndarray) -> np.ndarray:
        if self.net is None:
            raise RuntimeError("fit() the predictor first")
        xt = torch.as_tensor(((np.atleast_2d(x) - self.mean) / self.std).astype(np.float32))
        return self.net(xt).squeeze(1).numpy()

    def __call__(self, plan: Plan, raw: dict[str, float]) -> float:
        """Monitor hook: score of one planning step (higher = a takeover is more likely)."""
        x = np.concatenate([plan.embedding, [raw[n] for n in SCORE_NAMES]])
        return float(self.logits(x)[0])

    def series(self, log: EpisodeLog) -> np.ndarray:
        """Scores for every planning step of a recorded episode."""
        x, _ = plan_examples(log, self.cfg.lead_s)
        return self.logits(x) if len(x) else np.zeros(0)
