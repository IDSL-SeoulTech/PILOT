"""GR00T N1.7 DiT action-head adapter for released PILOT calibration.

Only attention and feed-forward core linears are quantized.  The FF2 input uses
the released fixed Hadamard basis and symmetric dynamic A4 quantization.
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

ROLES = ("q", "kv", "o", "ff0", "ff2")
_ROLE_DIAG_KEY = {"q": "q", "kv": "kv", "o": "o", "ff0": "ff0", "ff2": "d"}


def resolve_groot_dit(policy) -> nn.Module:
    for path in ("model.action_head.model", "action_head.model"):
        obj = policy
        for attr in path.split("."):
            if not hasattr(obj, attr):
                break
            obj = getattr(obj, attr)
        else:
            if hasattr(obj, "transformer_blocks"):
                return obj
    raise AttributeError("cannot resolve GR00T DiT (policy.model.action_head.model)")


def resolve_action_horizon(policy) -> int:
    head = policy.model.action_head
    for holder in (getattr(head, "config", None), head):
        value = getattr(holder, "action_horizon", None)
        if value is not None:
            return int(value)
    raise AttributeError("action_horizon not found on action_head(.config)")


def groot_linear_groups(dit: nn.Module) -> list[tuple[str, str, tuple[nn.Module, ...]]]:
    """Return shared-input linear groups in the fixed PILOT v1 order."""
    out = []
    for block_index, block in enumerate(dit.transformer_blocks):
        attn, ff = block.attn1, block.ff
        members = {
            "q": (attn.to_q,),
            "kv": (attn.to_k, attn.to_v),
            "o": (attn.to_out[0],),
            "ff0": (ff.net[0].proj,),
            "ff2": (ff.net[2],),
        }
        for role in ROLES:
            out.append((f"B{block_index:02d}.{role}", role, members[role]))
    return out


def build_role_configs(
    base: PILOTConfig, *, ff2_hadamard: bool = True
) -> dict[str, PILOTConfig]:
    cfgs = {role: base for role in ROLES}
    if ff2_hadamard:
        cfgs["ff2"] = base.for_role(pre_hadamard=True, a_asym=False)
    return cfgs


def _wrap(container: nn.Module, attr: str, cfg: PILOTConfig, diag: SharedDiag) -> None:
    linear = getattr(container, attr)
    if not isinstance(linear, nn.Linear):
        raise TypeError((attr, type(linear)))
    setattr(container, attr, PILOTLinear(linear, cfg, diag))


def _wrap_item(container, index: int, cfg: PILOTConfig, diag: SharedDiag) -> None:
    linear = container[index]
    if not isinstance(linear, nn.Linear):
        raise TypeError((index, type(linear)))
    container[index] = PILOTLinear(linear, cfg, diag)


def wrap_groot_dit(
    dit: nn.Module,
    base_config: PILOTConfig | None = None,
    *,
    ff2_hadamard: bool = True,
) -> dict:
    """Wrap all released GR00T N1.7 DiT W4A4 roles."""
    base = base_config or PILOTConfig()
    cfgs = build_role_configs(base, ff2_hadamard=ff2_hadamard)
    per_block = []
    for block in dit.transformer_blocks:
        attn, ff = block.attn1, block.ff
        geglu = ff.net[0]
        if not hasattr(geglu, "proj"):
            raise TypeError(type(geglu))
        diags = nn.ModuleDict(
            {
                "q": SharedDiag(attn.to_q.in_features),
                "kv": SharedDiag(attn.to_k.in_features),
                "o": SharedDiag(attn.to_out[0].in_features),
                "ff0": SharedDiag(geglu.proj.in_features),
                "d": SharedDiag(ff.net[2].in_features),
            }
        )
        block.pilot_diags = diags
        _wrap(attn, "to_q", cfgs["q"], diags["q"])
        _wrap(attn, "to_k", cfgs["kv"], diags["kv"])
        _wrap(attn, "to_v", cfgs["kv"], diags["kv"])
        _wrap_item(attn.to_out, 0, cfgs["o"], diags["o"])
        _wrap(geglu, "proj", cfgs["ff0"], diags["ff0"])
        _wrap_item(ff.net, 2, cfgs["ff2"], diags["d"])
        per_block.append(
            {
                role: diags[_ROLE_DIAG_KEY[role]].size
                for role in ROLES
            }
        )

    enc_dim = dit.transformer_blocks[0].attn1.to_k.in_features
    out_dim = dit.proj_out_2.out_features

    count = sum(1 for _ in iter_quant_linears(dit))
    return {
        "num_blocks": len(dit.transformer_blocks),
        "num_quant_linears": count,
        "per_block_shapes": per_block,
        "enc_dim": enc_dim,
        "out_dim": out_dim,
        "role_configs": {role: cfgs[role].as_dict() for role in ROLES},
        "ff2_hadamard": bool(ff2_hadamard),
    }
