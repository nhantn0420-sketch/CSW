"""Regression losses on the original 1-5 star scale.

Implemented independently with the current PyTorch API (no code taken from the
reference repositories). Both losses are per-batch means and refuse inputs whose
shapes differ, so that ``[B, 1]`` vs ``[B]`` can never silently broadcast to ``[B, B]``.
"""

from __future__ import annotations

from typing import Callable

import torch

LossFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


def _check(pred: torch.Tensor, target: torch.Tensor) -> None:
    if pred.shape != target.shape:
        raise ValueError(f"Loss shape mismatch: pred {tuple(pred.shape)} vs target {tuple(target.shape)}")
    if pred.ndim != 1:
        raise ValueError(f"Expected 1-D tensors of shape [B], got {tuple(pred.shape)}")
    if pred.numel() == 0:
        raise ValueError("Empty batch")


def mse_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """mean((pred - target)^2), computed in float32."""
    _check(pred, target)
    err = pred.float() - target.float()
    return torch.mean(err * err)


def smooth_l1_loss(pred: torch.Tensor, target: torch.Tensor, beta: float = 1.0) -> torch.Tensor:
    """Smooth L1 / Huber-style loss, mean over the batch.

    ``0.5 * e^2 / beta`` if ``|e| < beta`` else ``|e| - 0.5 * beta`` (``e = pred - target``).
    """
    if beta <= 0:
        raise ValueError("beta must be > 0")
    _check(pred, target)
    abs_err = torch.abs(pred.float() - target.float())
    loss = torch.where(abs_err < beta, 0.5 * abs_err * abs_err / beta, abs_err - 0.5 * beta)
    return loss.mean()


def get_loss_fn(name: str, smooth_l1_beta: float = 1.0) -> LossFn:
    if name == "mse":
        return mse_loss
    if name == "smooth_l1":
        return lambda pred, target: smooth_l1_loss(pred, target, beta=smooth_l1_beta)
    raise ValueError(f"Unknown loss {name!r}; expected 'mse' or 'smooth_l1'")
