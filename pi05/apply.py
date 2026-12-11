"""Apply a calibrated PILOT pi0.5 action-expert checkpoint to a loaded policy.

The wrapper rebuilds the fixed W4A4 expert and loads its folded action state.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import torch

_THIS_DIR = Path(__file__).resolve().parent
_PILOT_ROOT = _THIS_DIR.parent
for p in (str(_THIS_DIR), str(_PILOT_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from pilot.finalize import ACTION_STATE_FORMAT, load_state  # noqa: E402
from pilot.quant_linear import PILOTConfig, iter_quant_linears  # noqa: E402
from wrap import resolve_pi05_expert, wrap_pi05_expert  # noqa: E402


def _verify_backbone_provenance(meta: dict, backbone_transforms_path: str | None,
                                backbone_method: str | None = None) -> None:
    prov = meta.get("backbone_provenance")
    if not prov:
        raise RuntimeError("PILOT action-state checkpoint is missing FlatQuant provenance")
    expected_method = str(meta.get("backbone_method") or prov.get("method") or "").lower()
    actual_method = str(backbone_method or "").lower()
    if expected_method and actual_method and expected_method != actual_method:
        raise RuntimeError(
            "backbone method mismatch: head was built for "
            f"{expected_method!r}, but eval installed {actual_method!r}"
        )
    if expected_method and not actual_method:
        raise RuntimeError("backbone method is required for checkpoint provenance verification")

    expected_sha = str(prov.get("sha256") or "")
    if not expected_sha:
        # Full-precision checkpoints do not have a transform-state file to hash.
        return
    if not backbone_transforms_path:
        raise RuntimeError("backbone transform checkpoint is required for provenance verification")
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
            "backbone checkpoint mismatch: head was calibrated against "
            f"{prov.get('name')} (sha {prov['sha256'][:12]}...) but "
            f"{backbone_transforms_path} has sha {h.hexdigest()[:12]}...")


def apply_pilot_pi05_action_head(policy, ckpt_path: str, *,
                                 backbone_transforms_path: str,
                                 backbone_method: str = "flatquant") -> dict:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if ckpt.get("format") != ACTION_STATE_FORMAT:
        raise ValueError(f"unexpected checkpoint format {ckpt.get('format')!r}")
    meta = ckpt.get("metadata", {})
    if meta.get("model") != "pi05":
        raise ValueError(f"checkpoint is for model={meta.get('model')!r}, expected pi05")
    cfg = PILOTConfig(**ckpt["config"])
    wrap_args = dict(meta.get("wrap_args") or {})
    _verify_backbone_provenance(meta, backbone_transforms_path, backbone_method)

    expert = resolve_pi05_expert(policy)
    dev = next(expert.parameters()).device
    report = wrap_pi05_expert(
        expert, cfg,
        down_hadamard=bool(wrap_args.get("down_hadamard", True)),
    )
    expert.to(dev)
    load_report = load_state(expert, ckpt_path)
    if load_report["missing"]:
        raise RuntimeError(f"pi05 action-head checkpoint missing keys: {load_report['missing'][:5]}")
    bad_unexpected = [k for k in load_report["unexpected"] if k.endswith(".u")]
    if bad_unexpected:
        raise RuntimeError(
            f"checkpoint holds Theta keys the rebuilt wrap lacks (wrap_args mismatch): {bad_unexpected[:5]}")
    # No blanket dtype cast: the lerobot pi05 expert is mixed-precision (adaRMS dense /
    # norms stay fp32 while linears are bf16), and load_state_dict already casts loaded
    # values into each existing param's dtype. A uniform .to(dtype) would push the fp32
    # adaRMS dense to bf16 and break against the always-fp32 timestep conditioning.
    # The shared log diagonals stay FP32 exactly as calibrated.
    from pilot.calibrate import theta_named_parameters
    for _n, prm in theta_named_parameters(expert):
        prm.data = prm.data.float()

    n_folded = sum(1 for m in iter_quant_linears(expert) if m._folded)
    if n_folded != report["num_quant_linears"]:
        raise RuntimeError(f"only {n_folded}/{report['num_quant_linears']} linears folded after load")
    return {"num_quant_linears": report["num_quant_linears"], "folded": n_folded,
            "finalize": meta.get("finalize"),
            "backbone_method": meta.get("backbone_method") or
                               (meta.get("backbone_provenance") or {}).get("method"),
            "backbone_provenance": meta.get("backbone_provenance")}
