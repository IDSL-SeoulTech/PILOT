"""Fold PILOT diagonals, apply RTN fake quantization, and save/load checkpoints."""
from __future__ import annotations

from pathlib import Path
import torch
import torch.nn as nn

from .quant_linear import PILOTConfig, iter_quant_linears

ACTION_STATE_FORMAT = "pilot_actionhead_state_v2"


def reparameterize_all(module: nn.Module) -> int:
    n = 0
    for m in iter_quant_linears(module):
        m.reparameterize()
        n += 1
    return n



def finalize(
    module: nn.Module,
    *,
    mode: str = "fakequant",
) -> None:
    """Fold the v1 diagonal and apply per-channel RTN W4."""
    if mode != "fakequant":
        raise ValueError(f"PILOT supports only RTN/fakequant finalization, got {mode!r}")
    reparameterize_all(module)
    for m in iter_quant_linears(module):
        m.finalize_fakequant()


# ---- checkpoint --------------------------------------------------------------
_VOLATILE = ("weight_quantizer.scale", "weight_quantizer.maxq")


def save_state(module: nn.Module, path: str | Path, *, config: PILOTConfig,
               metadata: dict | None = None, folded: bool = True) -> dict:
    n = sum(1 for _ in iter_quant_linears(module))
    ckpt = {
        "format": ACTION_STATE_FORMAT,
        "config": config.as_dict(),
        "metadata": dict(metadata or {}),
        "folded": bool(folded),
        "num_quant_linears": int(n),
        "state_dict": {k: v.detach().cpu() for k, v in module.state_dict().items()
                       if not any(s in k for s in _VOLATILE)},
    }
    p = Path(path).expanduser().resolve()
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, p)
    return {"path": str(p), "num_quant_linears": int(n), "folded": bool(folded)}


def load_state(module: nn.Module, path: str | Path, *, strict: bool = False) -> dict:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if ckpt.get("format") != ACTION_STATE_FORMAT:
        raise ValueError(f"unexpected checkpoint format {ckpt.get('format')!r}")
    if bool(ckpt.get("folded", False)):
        for m in iter_quant_linears(module):
            m._folded = True
            m.weight_quantizer.enable = False
    state = ckpt["state_dict"]
    # Materialize any saved bias on a freshly rebuilt bias-free linear.
    mods = dict(module.named_modules())
    for key, val in state.items():
        if key.endswith(".bias"):
            owner = mods.get(key.rsplit(".", 1)[0])
            if isinstance(owner, nn.Linear) and owner.bias is None:
                owner.bias = nn.Parameter(torch.zeros_like(val))
    # strict must be enforced AFTER filtering the by-design-volatile quantizer buffers —
    # torch's own strict mode raises on them before any filter could run.
    missing, unexpected = module.load_state_dict(state, strict=False)
    real_missing = [k for k in missing if not any(s in k for s in _VOLATILE)]
    if strict and (real_missing or unexpected):
        raise RuntimeError(
            f"load_state strict: missing={real_missing[:5]} unexpected={list(unexpected)[:5]}")
    return {"config": ckpt.get("config", {}), "metadata": ckpt.get("metadata", {}),
            "folded": bool(ckpt.get("folded", False)),
            "missing": real_missing, "unexpected": list(unexpected)}
