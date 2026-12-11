"""pi0.5 action-expert adapter for the released PILOT calibration.

Each layer has four shared-diagonal groups: attention Q/K/V, attention output,
MLP gate/up, and MLP down.  The MLP-down input uses the fixed Hadamard basis
released with the model.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch.nn as nn

_PILOT_ROOT = Path(__file__).resolve().parents[1]
if str(_PILOT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PILOT_ROOT))

from pilot.quant_linear import (  # noqa: E402
    PILOTConfig,
    PILOTLinear,
    SharedDiag,
    iter_quant_linears,
)

ROLES = ("qkv", "o", "ug", "d")


def resolve_pi05_expert(policy) -> nn.Module:
    for path in (
        "model.paligemma_with_expert.gemma_expert.model",
        "paligemma_with_expert.gemma_expert.model",
    ):
        obj = policy
        for attr in path.split("."):
            if not hasattr(obj, attr):
                break
            obj = getattr(obj, attr)
        else:
            if hasattr(obj, "layers"):
                return obj
    raise AttributeError("cannot resolve pi0.5 action expert (.gemma_expert.model.layers)")


def pi05_linear_groups(expert: nn.Module) -> list[tuple[str, str, tuple[nn.Module, ...]]]:
    """Return shared-input linear groups in the fixed PILOT v1 order."""
    out = []
    for layer_index, layer in enumerate(expert.layers):
        attn, mlp = layer.self_attn, layer.mlp
        members = {
            "qkv": (attn.q_proj, attn.k_proj, attn.v_proj),
            "o": (attn.o_proj,),
            "ug": (mlp.gate_proj, mlp.up_proj),
            "d": (mlp.down_proj,),
        }
        for role in ROLES:
            out.append((f"L{layer_index:02d}.{role}", role, members[role]))
    return out


def _wrap(container: nn.Module, attr: str, cfg: PILOTConfig, diag: SharedDiag) -> None:
    linear = getattr(container, attr)
    if not isinstance(linear, nn.Linear):
        raise TypeError((attr, type(linear)))
    setattr(container, attr, PILOTLinear(linear, cfg, diag))


def wrap_pi05_expert(
    expert: nn.Module,
    base_config: PILOTConfig | None = None,
    *,
    down_hadamard: bool = True,
) -> dict:
    """Wrap all released pi0.5 action-expert W4A4 roles."""
    base = base_config or PILOTConfig()
    cfgs = {role: base for role in ROLES}
    if down_hadamard:
        cfgs["d"] = base.for_role(pre_hadamard=True, a_asym=False)

    per_layer = []
    for layer in expert.layers:
        attn, mlp = layer.self_attn, layer.mlp
        qkv_in = attn.q_proj.in_features
        if attn.k_proj.in_features != qkv_in or attn.v_proj.in_features != qkv_in:
            raise ValueError("pi0.5 q/k/v projections do not share an input width")
        ug_in = mlp.gate_proj.in_features
        if mlp.up_proj.in_features != ug_in:
            raise ValueError("pi0.5 gate/up projections do not share an input width")
        diags = nn.ModuleDict(
            {
                "qkv": SharedDiag(qkv_in),
                "o": SharedDiag(attn.o_proj.in_features),
                "ug": SharedDiag(ug_in),
                "d": SharedDiag(mlp.down_proj.in_features),
            }
        )
        layer.pilot_diags = diags
        _wrap(attn, "q_proj", cfgs["qkv"], diags["qkv"])
        _wrap(attn, "k_proj", cfgs["qkv"], diags["qkv"])
        _wrap(attn, "v_proj", cfgs["qkv"], diags["qkv"])
        _wrap(attn, "o_proj", cfgs["o"], diags["o"])
        _wrap(mlp, "gate_proj", cfgs["ug"], diags["ug"])
        _wrap(mlp, "up_proj", cfgs["ug"], diags["ug"])
        _wrap(mlp, "down_proj", cfgs["d"], diags["d"])
        per_layer.append(
            {
                "qkv": qkv_in,
                "o": attn.o_proj.in_features,
                "ug": ug_in,
                "d": mlp.down_proj.in_features,
            }
        )

    count = sum(1 for _ in iter_quant_linears(expert))
    return {
        "num_layers": len(expert.layers),
        "num_quant_linears": count,
        "per_layer_shapes": per_layer,
        "role_configs": {role: cfgs[role].as_dict() for role in ROLES},
        "down_hadamard": bool(down_hadamard),
    }
