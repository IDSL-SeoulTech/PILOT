"""Apply a calibrated PILOT action-head checkpoint to a loaded GR00T N1.7 policy.

The wrapped module structure is rebuilt and the folded action state is loaded.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

_PILOT_ROOT = Path(__file__).resolve().parents[1]
if str(_PILOT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PILOT_ROOT))

from pilot.finalize import ACTION_STATE_FORMAT, load_state  # noqa: E402
from pilot.quant_linear import PILOTConfig, iter_quant_linears  # noqa: E402
from groot.wrap import resolve_groot_dit, wrap_groot_dit  # noqa: E402


def _verify_backbone_provenance(meta: dict, backbone_transforms_path: str | None) -> None:
    import hashlib
    prov = meta.get("backbone_provenance")
    if not prov:
        raise RuntimeError("PILOT action-state checkpoint is missing FlatQuant provenance")
    if not backbone_transforms_path:
        raise RuntimeError("FlatQuant transform checkpoint is required")
    transform_path = Path(backbone_transforms_path).expanduser().resolve()
    if not transform_path.is_file():
        raise FileNotFoundError(
            f"FlatQuant backbone transform state does not exist: {transform_path}"
        )
    h = hashlib.sha256()
    with transform_path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    if prov.get("sha256") and h.hexdigest() != prov["sha256"]:
        raise RuntimeError(
            f"backbone checkpoint mismatch: calibrated against {prov.get('name')} "
            f"(sha {prov['sha256'][:12]}...), installed file sha {h.hexdigest()[:12]}...")


def apply_pilot_action_head(policy, ckpt_path: str, *,
                            backbone_transforms_path: str) -> dict:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if ckpt.get("format") != ACTION_STATE_FORMAT:
        raise ValueError(f"unexpected checkpoint format {ckpt.get('format')!r}")
    meta = ckpt.get("metadata", {})
    if meta.get("model") != "groot_n17":
        raise ValueError(f"checkpoint is for model={meta.get('model')!r}, expected groot_n17")
    cfg = PILOTConfig(**ckpt["config"])
    wrap_args = dict(meta.get("wrap_args") or {})
    _verify_backbone_provenance(meta, backbone_transforms_path)

    dit = resolve_groot_dit(policy)
    dev = next(dit.parameters()).device
    dtype = next(dit.parameters()).dtype
    report = wrap_groot_dit(
        dit, cfg,
        ff2_hadamard=bool(wrap_args.get("ff2_hadamard", True)),
    )
    dit.to(dev)
    load_report = load_state(dit, ckpt_path)
    if load_report["missing"]:
        raise RuntimeError(f"action-head checkpoint missing keys: {load_report['missing'][:5]}")
    bad_unexpected = [k for k in load_report["unexpected"] if k.endswith(".u")]
    if bad_unexpected:
        raise RuntimeError(
            f"checkpoint holds Theta keys the rebuilt wrap lacks (wrap_args mismatch): {bad_unexpected[:5]}")
    dit.to(dtype=dtype)
    # The shared log diagonals stay FP32 exactly as calibrated.
    from pilot.calibrate import theta_named_parameters
    for _n, prm in theta_named_parameters(dit):
        prm.data = prm.data.float()

    n_folded = sum(1 for m in iter_quant_linears(dit) if m._folded)
    out = {"num_quant_linears": report["num_quant_linears"], "folded": n_folded,
           "backbone_provenance": meta.get("backbone_provenance"),
           "finalize": meta.get("finalize")}
    if n_folded != report["num_quant_linears"]:
        raise RuntimeError(f"only {n_folded}/{report['num_quant_linears']} linears folded after load")
    return out
