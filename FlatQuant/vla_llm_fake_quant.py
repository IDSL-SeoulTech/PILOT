from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F

from flatquant.flat_linear import FlatQuantizedLinear



@dataclass
class FlatQuantW4A4Args:
    """Minimal args object required by FlatQuantizedLinear for W4A4 fake quant."""

    w_bits: int = 4
    a_bits: int = 4
    q_bits: int = 16
    k_bits: int = 16
    v_bits: int = 16
    w_asym: bool = False
    a_asym: bool = False
    q_asym: bool = False
    k_asym: bool = False
    v_asym: bool = False
    w_groupsize: int = -1
    a_groupsize: int = -1
    q_groupsize: int = -1
    k_groupsize: int = -1
    v_groupsize: int = -1
    lac: bool = True
    lwc: bool = True
    direct_inv: bool = True
    add_diag: bool = True
    separate_vtrans: bool = False
    # The pi0.5 installer folds this value-cache basis change into its action expert.
    use_vcache_trans: bool = True
    # Optional positive parameterization used by the stored FlatQuant transform state.
    log_positive_diag: bool = False
    diag_init: str = "sq_style"
    diag_alpha: float = 0.3

    def __post_init__(self) -> None:
        fixed = {
            "w_bits": 4,
            "a_bits": 4,
            "q_bits": 16,
            "k_bits": 16,
            "v_bits": 16,
            "w_asym": False,
            "a_asym": False,
            "q_asym": False,
            "k_asym": False,
            "v_asym": False,
            "w_groupsize": -1,
            "a_groupsize": -1,
            "q_groupsize": -1,
            "k_groupsize": -1,
            "v_groupsize": -1,
        }
        mismatched = {name: getattr(self, name) for name, value in fixed.items()
                      if getattr(self, name) != value}
        if mismatched:
            raise ValueError(f"released FlatQuant W4A4 recipe mismatch: {mismatched}")


class FlatQuantW4A4Linear(FlatQuantizedLinear):
    """FlatQuant fake-quant Linear with nn.Linear-compatible attributes.

    HF VLM backbones often inspect ``q_proj.weight.dtype`` directly. The bundled
    FlatQuantizedLinear stores the wrapped Linear under ``.linear``; these
    compatibility properties keep existing model code working after replacement.
    """

    def __init__(self, linear: nn.Linear, args: FlatQuantW4A4Args | None = None, name: str = "") -> None:
        if not isinstance(linear, nn.Linear):
            raise TypeError(f"FlatQuantW4A4Linear expects nn.Linear, got {type(linear)!r}")
        super().__init__(args or FlatQuantW4A4Args(), linear)
        self.flatquant_name = str(name)
        self.in_features = int(linear.in_features)
        self.out_features = int(linear.out_features)
        self._folded_eval_weight_fake_quant = True

    @property
    def weight(self) -> nn.Parameter:
        return self.linear.weight

    @property
    def bias(self) -> nn.Parameter | None:
        return self.linear.bias

    def extra_repr(self) -> str:
        bias = self.linear.bias is not None
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, bias={bias}, "
            f"w_bits={self.args.w_bits}, a_bits={self.args.a_bits}, "
            f"lwc={bool(self.args.lwc)}, lac={bool(self.args.lac)}, fake_quant=True"
        )

    def apply_trans(self, weight: torch.Tensor, qa_trans: Any) -> torch.Tensor:
        if qa_trans is None:
            return weight
        if isinstance(qa_trans, (list, tuple)):
            if len(qa_trans) != 2:
                raise ValueError(f"{self.flatquant_name}: structured qa_trans must have length 2")
            from flatquant.flat_utils import kronecker_matmul

            left, right = qa_trans
            if not torch.is_tensor(left) or not torch.is_tensor(right):
                raise TypeError(f"{self.flatquant_name}: structured qa_trans entries must be tensors")
            if weight.shape[-1] != int(left.shape[0]) * int(right.shape[0]):
                raise ValueError(
                    f"{self.flatquant_name}: qa_trans shape mismatch for weight {tuple(weight.shape)} "
                    f"and factors {tuple(left.shape)}, {tuple(right.shape)}"
                )
            return kronecker_matmul(weight, left.to(weight), right.to(weight))
        if not callable(qa_trans):
            raise TypeError(f"{self.flatquant_name}: qa_trans must be callable or a 2-tensor sequence")
        return qa_trans(weight, inv_t=True)

    def _eval_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        x_dtype = hidden_states.dtype
        hidden_states = self.act_quantizer(hidden_states).to(x_dtype)
        weight = self.linear.weight
        if self._folded_eval_weight_fake_quant and self.weight_quantizer.enable and self.args.w_bits < 16:
            self.weight_quantizer.find_params(weight)
            weight = self.weight_quantizer(weight)
        return F.linear(hidden_states, weight, self.linear.bias)


def validate_flatquant_args(args: FlatQuantW4A4Args, *, allow_cache_quant: bool = False) -> FlatQuantW4A4Args:
    for name in ("w_bits", "a_bits", "q_bits", "k_bits", "v_bits"):
        value = int(getattr(args, name))
        if value < 2 or value > 16:
            raise ValueError(f"{name} must be in [2, 16], got {value}")
    if int(args.a_groupsize) != -1:
        raise NotImplementedError("FlatQuant VLA activation group quantization is not implemented; use --a-groupsize -1")
    for name in ("w_groupsize", "q_groupsize", "k_groupsize", "v_groupsize"):
        if int(getattr(args, name)) != -1:
            raise NotImplementedError(f"FlatQuant VLA {name} is not implemented in the fake-quant Linear/cache path; use -1")
    if not allow_cache_quant:
        if int(args.q_bits) < 16 or int(args.k_bits) < 16 or int(args.v_bits) < 16:
            raise NotImplementedError("FlatQuant VLA keeps q_bits=k_bits=v_bits=16; Q tensor and K/V cache quantization are not implemented for pi0.5/GR00T")
        for name in ("q_asym", "k_asym", "v_asym"):
            if bool(getattr(args, name)):
                raise NotImplementedError(f"FlatQuant VLA keeps Q tensor and K/V cache quantization disabled; use --{name.replace('_', '-')} only with cache quantization support")
    if str(args.diag_init) not in {"sq_style", "one_style"}:
        raise ValueError("diag_init must be 'sq_style' or 'one_style'")
    return args


def flatquant_args_from_namespace(namespace: Any, *, allow_cache_quant: bool = False) -> FlatQuantW4A4Args:
    def get(name: str, default: Any) -> Any:
        return getattr(namespace, name, default)

    return validate_flatquant_args(
        FlatQuantW4A4Args(
            w_bits=int(get("w_bits", 4)),
            a_bits=int(get("a_bits", 4)),
            q_bits=int(get("q_bits", 16)),
            k_bits=int(get("k_bits", 16)),
            v_bits=int(get("v_bits", 16)),
            w_asym=bool(get("w_asym", False)),
            a_asym=bool(get("a_asym", False)),
            q_asym=bool(get("q_asym", False)),
            k_asym=bool(get("k_asym", False)),
            v_asym=bool(get("v_asym", False)),
            w_groupsize=int(get("w_groupsize", -1)),
            a_groupsize=int(get("a_groupsize", -1)),
            q_groupsize=int(get("q_groupsize", -1)),
            k_groupsize=int(get("k_groupsize", -1)),
            v_groupsize=int(get("v_groupsize", -1)),
            lwc=bool(get("lwc", True)),
            lac=bool(get("lac", True)),
            direct_inv=bool(get("direct_inv", True)),
            add_diag=bool(get("add_diag", True)),
            separate_vtrans=bool(get("separate_vtrans", False)),
            use_vcache_trans=bool(get("use_vcache_trans", True)),
            log_positive_diag=bool(get("log_positive_diag", False)),
            diag_init=str(get("diag_init", "sq_style")),
            diag_alpha=float(get("diag_alpha", 0.3)),
        ),
        allow_cache_quant=allow_cache_quant,
    )



def linear_shape(module: nn.Module) -> tuple[int, int]:
    weight = getattr(module, "weight", None)
    if weight is None:
        raise TypeError(f"module has no weight attribute: {type(module)!r}")
    shape = tuple(int(v) for v in weight.shape)
    if len(shape) != 2:
        raise ValueError(f"expected 2D Linear weight, got shape={shape}")
    return shape  # out_features, in_features



def force_fake_quant_forward(root: nn.Module) -> None:
    """Keep W and A fake quant active even when the parent model is in eval mode."""

    for module in root.modules():
        if isinstance(module, FlatQuantW4A4Linear):
            module._eval_mode = False


def args_dict(args: FlatQuantW4A4Args | None = None) -> dict[str, Any]:
    return asdict(args or FlatQuantW4A4Args())
