"""Inspectable, outcome-supervised clipped objectives for grouped rollouts."""
from dataclasses import dataclass
from math import isfinite

import torch
from torch import Tensor


@dataclass(frozen=True)
class Config:
    low: float = 0.2
    high: float = 0.2
    beta: float = 0.04
    reduction: str = "sequence"

    def __post_init__(self):
        if not (0 <= self.low < 1 and 0 <= self.high < 1):
            raise ValueError("clip widths must lie in [0, 1)")
        if not isfinite(self.beta) or self.beta < 0:
            raise ValueError("invalid KL weight")
        if self.reduction not in ("sequence", "token"):
            raise ValueError("invalid reduction")


def advantage(rewards: Tensor) -> Tensor:
    """One row per prompt. A constant group gives zero policy gradient."""
    if rewards.ndim != 2 or rewards.shape[1] < 2 or not rewards.shape[0]:
        raise ValueError("expected [batch, group] with group >= 2")
    r = rewards.detach().to(torch.float64 if rewards.dtype == torch.float64 else torch.float32)
    if not torch.isfinite(r).all():
        raise ValueError("non-finite rewards")
    return (r - r.mean(1, keepdim=True)) / r.std(1, unbiased=False, keepdim=True).clamp_min(1e-8)


def objective(new: Tensor, old: Tensor, ref: Tensor, rewards: Tensor,
              mask: Tensor, config: Config = Config()) -> Tensor:
    """Log probabilities and boolean completion mask: [batch, group, tokens]."""
    if new.ndim != 3 or not new.is_floating_point() or any(
            x.shape != new.shape for x in (old, ref, mask)):
        raise ValueError("expected matching [B, G, T] tensors")
    if rewards.shape != new.shape[:2] or mask.dtype != torch.bool or not mask.any(-1).all():
        raise ValueError("invalid rewards or empty completion")
    a = advantage(rewards).unsqueeze(-1)
    # Ignore padding before exponentiating. It may contain -inf from log_softmax.
    current = new.masked_fill(~mask, 0)
    if current.dtype in (torch.float16, torch.bfloat16):
        current = current.float()
    ratio = (current - old.detach().masked_fill(~mask, 0)).exp()
    clipped = ratio.clamp(1 - config.low, 1 + config.high)
    losses = -torch.minimum(ratio * a, clipped * a)
    if config.beta:
        # DeepSeekMath eq. (4), ref / current. expm1 avoids cancellation near zero.
        delta = ref.detach().masked_fill(~mask, 0) - current
        losses = losses + config.beta * (torch.expm1(delta) - delta)
    losses = losses.masked_fill(~mask, 0)
    if not torch.isfinite(losses).all():
        raise FloatingPointError("non-finite per-token loss")
    if config.reduction == "token":
        return losses.sum() / mask.sum()
    return (losses.sum(-1) / mask.sum(-1)).mean()
