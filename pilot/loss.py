"""PILOT v1 per-linear raw-transition objective."""
from __future__ import annotations

import torch

PILOT_V1_LOSS_NAME = "pilot_v1_per_linear_raw_transition"
PILOT_V1_EPS = 1e-8


def v1_linear_loss(
    student: torch.Tensor,
    teacher: torch.Tensor,
    *,
    eps: float = PILOT_V1_EPS,
) -> torch.Tensor:
    """Return the PILOT v1 loss for tensors shaped ``[B, S, tokens, channels]``.

    Absolute linear outputs are reconstructed at every denoising step, and raw
    consecutive output differences are reconstructed for steps 1..S-1. The
    normalization and reductions define the released PILOT v1 objective.
    """
    if student.shape != teacher.shape:
        raise ValueError(f"linear trajectory mismatch: {tuple(student.shape)} vs {tuple(teacher.shape)}")
    if student.ndim != 4:
        raise ValueError(f"v1 linear loss expects [B,S,N,H], got {tuple(student.shape)}")
    if any(int(v) <= 0 for v in student.shape):
        raise ValueError(f"v1 linear loss received an empty dimension: {tuple(student.shape)}")
    if float(eps) <= 0:
        raise ValueError(f"eps must be positive, got {eps}")

    yh = student.float()
    y = teacher.float().to(yh.device)
    value = ((yh - y).pow(2).flatten(2).sum(-1)
             / (y.pow(2).flatten(2).mean(-1) + float(eps))).sum()
    if y.shape[1] == 1:
        return value
    dy = y[:, 1:] - y[:, :-1]
    dyh = yh[:, 1:] - yh[:, :-1]
    transition = ((dyh - dy).pow(2).flatten(2).sum(-1)
                  / (dy.pow(2).flatten(2).mean(-1) + float(eps))).sum()
    return value + transition
