"""PILOT W4A4 linear used by the v1 calibration structure.

For a shared positive diagonal ``d = exp(u)`` the quantized local mapping is

    Y_hat = Q_a(X diag(d)) Q_w(W diag(d)^-1)^T.

Only ``u`` is calibrated.  Weight and activation clipping are intentionally not
part of the released action-head method.  Selected down projections also use a
fixed normalized Hadamard basis; it is folded into the weight once and applied
to the input on every execution path.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

from .hadamard import right_hadamard_transform
from .quant_utils import ActivationQuantizer, WeightQuantizer


@dataclass
class PILOTConfig:
    a_asym: bool = False
    diag_alpha: float = 0.6
    pre_hadamard: bool = False

    def as_dict(self) -> dict:
        return asdict(self)

    def for_role(self, **overrides) -> "PILOTConfig":
        return replace(self, **overrides)


class SharedDiag(nn.Module):
    """Per-channel log diagonal shared by linears that consume one tensor."""

    def __init__(self, size: int, enabled: bool = True):
        super().__init__()
        self.size = int(size)
        self.enabled = bool(enabled)
        self.u = nn.Parameter(torch.zeros(self.size), requires_grad=enabled)

    def d(self, ref: torch.Tensor | None = None) -> torch.Tensor:
        if self.enabled:
            out = torch.exp(self.u)
        else:
            out = torch.ones(self.size, device=self.u.device, dtype=self.u.dtype)
        if ref is not None:
            out = out.to(device=ref.device, dtype=ref.dtype)
        return out


class PILOTLinear(nn.Module):
    """Fake-quantized linear with one shared learnable input diagonal."""

    def __init__(self, linear: nn.Linear, config: PILOTConfig, diag: SharedDiag):
        super().__init__()
        if not isinstance(linear, nn.Linear):
            raise TypeError(type(linear))
        if diag.size != linear.in_features:
            raise ValueError((diag.size, linear.in_features))
        self.linear = linear
        self.config = config
        self._diag = [diag]
        self.weight_quantizer = WeightQuantizer()
        self.act_quantizer = ActivationQuantizer(sym=not config.a_asym)

        self.pre_hadamard = bool(config.pre_hadamard)
        if self.pre_hadamard:
            linear.weight.data = right_hadamard_transform(
                linear.weight.data, compute_dtype=torch.float64
            )
        self._folded = False
        self._bypass = False

    @property
    def diag(self) -> SharedDiag:
        return self._diag[0]

    @property
    def in_features(self) -> int:
        return self.linear.in_features

    @property
    def out_features(self) -> int:
        return self.linear.out_features

    @property
    def weight(self) -> torch.Tensor:
        return self.linear.weight

    @property
    def bias(self):
        return self.linear.bias

    def _apply_hadamard(self, x: torch.Tensor) -> torch.Tensor:
        return right_hadamard_transform(x)

    def transformed_activation(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.diag.d(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pre_hadamard:
            x = self._apply_hadamard(x)
        if self._bypass:
            return self.linear(x)
        if self._folded:
            xq = self.act_quantizer(self.transformed_activation(x)).to(x.dtype)
            return self.linear(xq)

        d = self.diag.d(x)
        xd = x * d
        wd = self.linear.weight / d.unsqueeze(0).to(self.linear.weight)
        self.weight_quantizer.find_params(wd)
        wq = self.weight_quantizer(wd)
        xq = self.act_quantizer(xd)
        return F.linear(xq, wq, self.linear.bias)

    @torch.no_grad()
    def reparameterize(self) -> None:
        """Fold ``diag(d)^-1`` using the same dtype arithmetic as calibration."""
        if self._folded:
            return
        weight = self.linear.weight.data
        d = self.diag.d()
        self.linear.weight.data = (
            weight / d.unsqueeze(0).to(weight)
        ).to(weight.dtype)
        self._folded = True

    @torch.no_grad()
    def finalize_fakequant(self) -> None:
        """Materialize the per-output-channel RTN W4 fake-quantized weight."""
        if not self._folded:
            raise RuntimeError("reparameterize() must run before finalization")
        weight = self.linear.weight.data
        self.weight_quantizer.find_params(weight)
        self.linear.weight.data = self.weight_quantizer(weight).to(weight.dtype)
        self.weight_quantizer.enable = False


def iter_quant_linears(module: nn.Module) -> Iterable[PILOTLinear]:
    for child in module.modules():
        if isinstance(child, PILOTLinear):
            yield child


def set_quant_enabled(
    module: nn.Module, *, weight: bool = True, act: bool = True
) -> None:
    for child in iter_quant_linears(module):
        child.weight_quantizer.enable = bool(weight)
        child.act_quantizer.enable = bool(act)


def set_fp_bypass(module: nn.Module, enabled: bool) -> None:
    """Execute the exact folded-Hadamard BF16 function before diagonal folding."""
    for child in iter_quant_linears(module):
        if enabled and child._folded:
            raise RuntimeError("FP bypass is valid only before reparameterization")
        child._bypass = bool(enabled)
