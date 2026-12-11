"""Fixed symmetric/asymmetric W4A4 STE quantizers for PILOT v1."""
from __future__ import annotations

import torch


def round_ste(x: torch.Tensor) -> torch.Tensor:
    return (x.round() - x).detach() + x


def _qrange(bits: int, symmetric: bool) -> tuple[torch.Tensor, torch.Tensor]:
    if symmetric:
        qmax = torch.tensor(2 ** (bits - 1) - 1)
        return -qmax - 1, qmax
    return torch.tensor(0), torch.tensor(2 ** bits - 1)


class ActivationQuantizer(torch.nn.Module):
    """Dynamic per-token A4 without learned clipping."""

    def __init__(self, *, sym: bool):
        super().__init__()
        self.bits = 4
        self.sym = bool(sym)
        self.q_min, self.q_max = _qrange(self.bits, self.sym)
        self.enable = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.enable:
            return x
        dtype = x.dtype
        flat = x.reshape(-1, x.shape[-1])
        xmax = torch.maximum(flat.amax(1, keepdim=True), torch.zeros_like(flat[:, :1]))
        xmin = torch.minimum(flat.amin(1, keepdim=True), torch.zeros_like(flat[:, :1]))
        qmax = self.q_max.to(x)
        if self.sym:
            peak = torch.maximum(xmax, xmin.abs())
            scale = peak / qmax
            scale = torch.where(peak == 0, torch.ones_like(scale), scale)
            q = torch.clamp(round_ste(flat / scale), -(qmax + 1), qmax)
            return (q * scale).reshape_as(x).to(dtype)
        both_zero = (xmin == 0) & (xmax == 0)
        xmin = torch.where(both_zero, -torch.ones_like(xmin), xmin)
        xmax = torch.where(both_zero, torch.ones_like(xmax), xmax)
        scale = (xmax - xmin) / qmax
        zero = torch.round(-xmin / scale)
        q = torch.clamp(round_ste(flat / scale) + zero, 0, qmax)
        return ((q - zero) * scale).reshape_as(x).to(dtype)


class WeightQuantizer(torch.nn.Module):
    """Symmetric per-output-channel W4 fake quantization."""

    def __init__(self):
        super().__init__()
        self.register_buffer("maxq", torch.tensor(7))
        self.register_buffer("scale", torch.zeros(1))
        self.enable = True

    def find_params(self, x: torch.Tensor) -> None:
        if not self.enable:
            return
        flat = x.flatten(1)
        xmax = flat.abs().amax(1).clamp(min=1e-5)
        self.scale = (xmax / self.maxq.to(x.device)).reshape(-1, *([1] * (x.dim() - 1)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.enable or not self.ready():
            return x
        scale = self.scale.to(x)
        maxq = self.maxq.to(x)
        q = torch.clamp(round_ste(x / scale), -(maxq + 1), maxq)
        return (q * scale).to(x.dtype)

    def ready(self) -> bool:
        return bool(torch.all(self.scale != 0))
