from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import torch
from torch import nn

_FLATQUANT_ROOT = Path(__file__).resolve().parents[1]
if str(_FLATQUANT_ROOT) not in sys.path:
    sys.path.insert(0, str(_FLATQUANT_ROOT))

from vla_flatquant_transforms import (  # noqa: E402
    FlatQuantGemmaAttention,
    _IdentitySingleTrans,
    args_from_flatquant_metadata,
    load_flatquant_transform_state,
    read_flatquant_transform_metadata,
    reparameterize_flatquant_modules,
    validate_flatquant_eval_state,
    wrap_gemma_language_model_with_flatquant,
)
from vla_llm_fake_quant import (  # noqa: E402
    args_dict,
    linear_shape,
)


PI05_EXPECTED_NUM_LAYERS = 18
PI05_VCACHE_MODE_KEY = "pi05_vcache_mode"
PI05_VCACHE_MODE_CONSUMER_CLOSED = "consumer_closed_v1"
PI05_EXPECTED_LLM_SHAPES = {
    "self_attn.q_proj": (2048, 2048),
    "self_attn.k_proj": (256, 2048),
    "self_attn.v_proj": (256, 2048),
    "self_attn.o_proj": (2048, 2048),
    "mlp.gate_proj": (16384, 2048),
    "mlp.up_proj": (16384, 2048),
    "mlp.down_proj": (2048, 16384),
}


def _getattr_chain(root: Any, attrs: tuple[str, ...]) -> Any | None:
    cur = root
    for attr in attrs:
        if not hasattr(cur, attr):
            return None
        cur = getattr(cur, attr)
    return cur


def _looks_like_language_model(module: Any) -> bool:
    layers = getattr(module, "layers", None)
    if layers is None or len(layers) == 0:
        return False
    layer0 = layers[0]
    return hasattr(layer0, "self_attn") and hasattr(layer0, "mlp")


def resolve_pi05_language_model(root: Any) -> tuple[nn.Module, str]:
    """Resolve the pi0.5 PaliGemma language_model from a policy or inner model."""

    candidates = (
        ("model.paligemma_with_expert.paligemma.model.language_model", ("model", "paligemma_with_expert", "paligemma", "model", "language_model")),
    )
    for path, attrs in candidates:
        module = _getattr_chain(root, attrs)
        if module is not None and _looks_like_language_model(module):
            return module, path
    raise AttributeError(
        "Could not resolve pi0.5 LLM backbone. Expected path like "
        "model.paligemma_with_expert.paligemma.model.language_model"
    )


def resolve_pi05_action_expert(root: Any) -> tuple[nn.Module, str]:
    """Resolve the Gemma action-expert decoder whose attention consumes prefix KV."""

    candidates = (
        (
            "model.paligemma_with_expert.gemma_expert.model",
            ("model", "paligemma_with_expert", "gemma_expert", "model"),
        ),
        (
            "paligemma_with_expert.gemma_expert.model",
            ("paligemma_with_expert", "gemma_expert", "model"),
        ),
        ("gemma_expert.model", ("gemma_expert", "model")),
    )
    for path, attrs in candidates:
        module = _getattr_chain(root, attrs)
        layers = getattr(module, "layers", None)
        if layers is not None and len(layers) > 0 and hasattr(layers[0], "self_attn"):
            return module, path
    raise AttributeError(
        "Could not resolve pi0.5 action expert. Expected path like "
        "model.paligemma_with_expert.gemma_expert.model"
    )


def _attention_config_int(attn: nn.Module, expert: nn.Module, name: str, default: int) -> int:
    for source in (getattr(attn, "config", None), getattr(expert, "config", None)):
        value = getattr(source, name, None)
        if value is not None:
            return int(value)
    return int(default)


def close_pi05_action_expert_vcache_transform(
    root: Any,
    language_model: nn.Module | None = None,
    *,
    strict: bool = True,
) -> dict[str, Any]:
    """Close each learned prefix-V basis change through the action expert.

    FlatQuant folds a per-layer matrix R into the PaliGemma v_proj, hence the
    cached prefix values are V_prefix R. The action expert attends jointly to
    prefix and suffix values, so its own v_proj must emit V_suffix R and its
    o_proj must consume the rotated per-head context. For every layer this
    function folds R into expert v_proj and R^{-T} into each query-head input
    block of expert o_proj. This is exact at W16/A16 and has no runtime op.

    All layer and projection shapes are validated before any expert weight changes.
    """

    language_model = language_model or resolve_pi05_language_model(root)[0]
    expert, expert_path = resolve_pi05_action_expert(root)
    if bool(getattr(expert, "_pi05_vcache_consumer_closed", False)):
        return {
            "closed": True,
            "already_closed": True,
            "expert_path": expert_path,
            "closed_layers": int(getattr(expert, "_pi05_vcache_consumer_closed_layers", 0)),
            "mode": PI05_VCACHE_MODE_CONSUMER_CLOSED,
        }

    backbone_layers = list(getattr(language_model, "layers", ()))
    expert_layers = list(getattr(expert, "layers", ()))
    errors: list[str] = []
    if not backbone_layers:
        errors.append("backbone language_model.layers is empty")
    if len(backbone_layers) != len(expert_layers):
        errors.append(
            f"layer-count mismatch: backbone={len(backbone_layers)} expert={len(expert_layers)}"
        )

    plans: list[dict[str, Any]] = []
    for layer_idx, (backbone_layer, expert_layer) in enumerate(
        zip(backbone_layers, expert_layers)
    ):
        backbone_attn = getattr(backbone_layer, "self_attn", None)
        expert_attn = getattr(expert_layer, "self_attn", None)
        prefix = f"layer {layer_idx}"
        if not isinstance(backbone_attn, FlatQuantGemmaAttention):
            errors.append(
                f"{prefix}: backbone self_attn must be FlatQuantGemmaAttention, "
                f"got {type(backbone_attn)!r}"
            )
            continue
        if not bool(getattr(backbone_attn, "_eval_mode", False)):
            errors.append(f"{prefix}: backbone attention must be reparameterized first")
            continue
        if bool(getattr(getattr(backbone_attn, "args", None), "separate_vtrans", False)):
            errors.append(
                f"{prefix}: separate_vtrans=True leaves R as a runtime operation; "
                "consumer-closed zero-overhead mode requires separate_vtrans=False"
            )
            continue
        value_trans = getattr(backbone_attn, "vcache_trans", None)
        if value_trans is None or isinstance(value_trans, _IdentitySingleTrans):
            errors.append(f"{prefix}: expected a real value-cache transform, got identity/None")
            continue
        if expert_attn is None:
            errors.append(f"{prefix}: expert layer has no self_attn")
            continue

        linears: dict[str, nn.Linear] = {}
        for leaf in ("q_proj", "k_proj", "v_proj", "o_proj"):
            module = getattr(expert_attn, leaf, None)
            if not isinstance(module, nn.Linear):
                errors.append(
                    f"{prefix}: expert {leaf} must be nn.Linear before action-head "
                    f"quantization, got {type(module)!r}"
                )
            else:
                linears[leaf] = module
        if len(linears) != 4:
            continue

        head_dim = int(backbone_attn.head_dim)
        expert_head_dim = int(
            getattr(
                expert_attn,
                "head_dim",
                _attention_config_int(expert_attn, expert, "head_dim", head_dim),
            )
        )
        if expert_head_dim != head_dim:
            errors.append(
                f"{prefix}: head-dim mismatch: backbone={head_dim} expert={expert_head_dim}"
            )
            continue
        num_heads = _attention_config_int(
            expert_attn,
            expert,
            "num_attention_heads",
            linears["q_proj"].out_features // head_dim,
        )
        num_kv_heads = _attention_config_int(
            expert_attn,
            expert,
            "num_key_value_heads",
            linears["v_proj"].out_features // head_dim,
        )
        expected = {
            "q_proj.out_features": num_heads * head_dim,
            "k_proj.out_features": num_kv_heads * head_dim,
            "v_proj.out_features": num_kv_heads * head_dim,
            "o_proj.in_features": num_heads * head_dim,
        }
        actual = {
            "q_proj.out_features": int(linears["q_proj"].out_features),
            "k_proj.out_features": int(linears["k_proj"].out_features),
            "v_proj.out_features": int(linears["v_proj"].out_features),
            "o_proj.in_features": int(linears["o_proj"].in_features),
        }
        bad_shapes = [
            f"{name}={actual[name]} expected={want}"
            for name, want in expected.items()
            if actual[name] != want
        ]
        if bad_shapes:
            errors.append(f"{prefix}: " + ", ".join(bad_shapes))
            continue

        matrix = value_trans.get_matrix().detach()
        matrix_inv_t = value_trans.get_matrix(inv_t=True).detach()
        if tuple(matrix.shape) != (head_dim, head_dim):
            errors.append(
                f"{prefix}: vcache matrix shape={tuple(matrix.shape)} expected={(head_dim, head_dim)}"
            )
            continue
        if tuple(matrix_inv_t.shape) != (head_dim, head_dim):
            errors.append(
                f"{prefix}: inverse-transpose shape={tuple(matrix_inv_t.shape)} "
                f"expected={(head_dim, head_dim)}"
            )
            continue
        if not torch.isfinite(matrix).all() or not torch.isfinite(matrix_inv_t).all():
            errors.append(f"{prefix}: vcache transform contains non-finite values")
            continue
        singular_values = torch.linalg.svdvals(matrix.detach().to(torch.float64).cpu())
        condition_number = float(singular_values.max() / singular_values.min())
        plans.append(
            {
                "layer": layer_idx,
                "v_proj": linears["v_proj"],
                "o_proj": linears["o_proj"],
                "num_heads": num_heads,
                "num_kv_heads": num_kv_heads,
                "head_dim": head_dim,
                "matrix": matrix,
                "matrix_inv_t": matrix_inv_t,
                "condition_number": condition_number,
            }
        )

    if errors:
        if strict:
            raise RuntimeError(
                "pi0.5 value-cache consumer closure validation failed: " + "; ".join(errors[:4])
            )
        return {
            "closed": False,
            "already_closed": False,
            "expert_path": expert_path,
            "closed_layers": 0,
            "mode": PI05_VCACHE_MODE_CONSUMER_CLOSED,
            "errors": errors,
        }

    with torch.no_grad():
        for plan in plans:
            v_proj = plan["v_proj"]
            o_proj = plan["o_proj"]
            num_heads = int(plan["num_heads"])
            num_kv_heads = int(plan["num_kv_heads"])
            head_dim = int(plan["head_dim"])

            # v'=vR: W_v' = blockdiag(R^T) W_v, b_v' = b_v blockdiag(R).
            matrix = plan["matrix"].to(device=v_proj.weight.device, dtype=torch.float64)
            v_weight = v_proj.weight.detach().to(torch.float64).reshape(
                num_kv_heads, head_dim, v_proj.in_features
            )
            v_weight = torch.matmul(matrix.T.unsqueeze(0), v_weight)
            v_proj.weight.copy_(v_weight.reshape_as(v_proj.weight).to(v_proj.weight.dtype))
            if v_proj.bias is not None:
                v_bias = v_proj.bias.detach().to(torch.float64).reshape(num_kv_heads, head_dim)
                v_bias = torch.matmul(v_bias, matrix)
                v_proj.bias.copy_(v_bias.reshape_as(v_proj.bias).to(v_proj.bias.dtype))

            # c'=c blockdiag(R): W_o' = W_o blockdiag(R^{-T}).
            matrix_inv_t = plan["matrix_inv_t"].to(
                device=o_proj.weight.device, dtype=torch.float64
            )
            o_weight = o_proj.weight.detach().to(torch.float64).reshape(
                o_proj.out_features, num_heads, head_dim
            )
            o_weight = torch.matmul(o_weight, matrix_inv_t)
            o_proj.weight.copy_(o_weight.reshape_as(o_proj.weight).to(o_proj.weight.dtype))
            setattr(expert_layers[int(plan["layer"])].self_attn, "_pi05_vcache_consumer_closed", True)

    setattr(expert, "_pi05_vcache_consumer_closed", True)
    setattr(expert, "_pi05_vcache_consumer_closed_layers", len(plans))
    condition_numbers = [float(plan["condition_number"]) for plan in plans]
    return {
        "closed": True,
        "already_closed": False,
        "expert_path": expert_path,
        "closed_layers": len(plans),
        "mode": PI05_VCACHE_MODE_CONSUMER_CLOSED,
        "runtime_overhead": "none_weight_folded",
        "vcache_condition_numbers": condition_numbers,
        "vcache_condition_max": max(condition_numbers) if condition_numbers else None,
    }


def _iter_pi05_targets(language_model: nn.Module):
    for layer_idx, layer in enumerate(language_model.layers):
        yield layer_idx, "self_attn.q_proj", layer.self_attn, "q_proj"
        yield layer_idx, "self_attn.k_proj", layer.self_attn, "k_proj"
        yield layer_idx, "self_attn.v_proj", layer.self_attn, "v_proj"
        yield layer_idx, "self_attn.o_proj", layer.self_attn, "o_proj"
        yield layer_idx, "mlp.gate_proj", layer.mlp, "gate_proj"
        yield layer_idx, "mlp.up_proj", layer.mlp, "up_proj"
        yield layer_idx, "mlp.down_proj", layer.mlp, "down_proj"


def inspect_pi05_llm_backbone(root: Any, *, strict: bool = True) -> dict[str, Any]:
    language_model, path = resolve_pi05_language_model(root)
    layers = list(language_model.layers)
    hidden_size = int(getattr(language_model.config, "hidden_size", -1))
    intermediate_size = int(getattr(language_model.config, "intermediate_size", -1))
    num_heads = int(getattr(language_model.config, "num_attention_heads", -1))
    num_kv_heads = int(getattr(language_model.config, "num_key_value_heads", -1))
    head_dim = int(getattr(language_model.config, "head_dim", -1))
    contract_values = {
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "num_attention_heads": num_heads,
        "num_key_value_heads": num_kv_heads,
        "head_dim": head_dim,
    }
    invalid_contract = [name for name, value in contract_values.items() if value <= 0]
    expected_shapes = {
        "self_attn.q_proj": (num_heads * head_dim, hidden_size),
        "self_attn.k_proj": (num_kv_heads * head_dim, hidden_size),
        "self_attn.v_proj": (num_kv_heads * head_dim, hidden_size),
        "self_attn.o_proj": (hidden_size, num_heads * head_dim),
        "mlp.gate_proj": (intermediate_size, hidden_size),
        "mlp.up_proj": (intermediate_size, hidden_size),
        "mlp.down_proj": (hidden_size, intermediate_size),
    }
    target_rows = []
    mismatches = []
    for layer_idx, suffix, parent, child_name in _iter_pi05_targets(language_model):
        module = getattr(parent, child_name)
        shape = linear_shape(module)
        expected = expected_shapes[suffix]
        row = {
            "name": f"{path}.layers.{layer_idx}.{suffix}",
            "layer": int(layer_idx),
            "suffix": suffix,
            "shape": list(shape),
            "expected_shape": list(expected),
            "matches_expected": tuple(shape) == tuple(expected),
        }
        target_rows.append(row)
        if tuple(shape) != tuple(expected):
            mismatches.append(row)

    report = {
        "model": "pi05",
        "scope": "llm_backbone_only",
        "llm_path": path,
        "num_layers": len(layers),
        "expected_num_layers": PI05_EXPECTED_NUM_LAYERS,
        "target_linear_count": len(target_rows),
        "expected_target_linear_count": len(layers) * 7,
        "config": {
            **contract_values,
        },
        "invalid_shape_contract_fields": invalid_contract,
        "targets": target_rows,
        "shape_mismatches": mismatches,
    }
    if strict and invalid_contract:
        raise RuntimeError(
            "pi0.5 FlatQuant cannot derive the GQA/MLP shape contract; "
            f"invalid config fields={invalid_contract}"
        )
    if strict and mismatches:
        first = mismatches[0]
        raise RuntimeError(
            "pi0.5 FlatQuant GQA/MLP shape mismatch: "
            f"{first['name']} has {first['shape']}, expected {first['expected_shape']} "
            f"({len(mismatches)} mismatched projections)"
        )
    return report


def apply_flatquant_pi05_llm_transform_w4a4(
    root: Any,
    *,
    matrix_path: str | Path,
    strict: bool = True,
) -> dict[str, Any]:
    """Install the released pi0.5 FlatQuant W4A4 LLM transform checkpoint."""
    inspect_report = inspect_pi05_llm_backbone(root, strict=strict)
    metadata = read_flatquant_transform_metadata(matrix_path)
    args = args_from_flatquant_metadata(metadata)
    declared_mode = str(metadata.get(PI05_VCACHE_MODE_KEY, "")).strip()
    if not bool(args.use_vcache_trans):
        raise RuntimeError("released pi0.5 FlatQuant states require the V-cache transform")
    if declared_mode and declared_mode != PI05_VCACHE_MODE_CONSUMER_CLOSED:
        raise RuntimeError(f"unsupported pi0.5 V-cache mode {declared_mode!r}")

    language_model, _path = resolve_pi05_language_model(root)
    wrap_report = wrap_gemma_language_model_with_flatquant(language_model, args=args)
    load_report = load_flatquant_transform_state(
        language_model, matrix_path, strict=strict, expected_model="pi05"
    )
    reparam_report = reparameterize_flatquant_modules(language_model)
    eval_state_report = validate_flatquant_eval_state(language_model)
    closure_report = close_pi05_action_expert_vcache_transform(
        root, language_model, strict=strict
    )
    post_report = inspect_pi05_llm_backbone(root, strict=strict)
    return {
        **post_report,
        "method": "flatquant_transform_w4a4",
        "weight_bits": int(args.w_bits),
        "activation_bits": int(args.a_bits),
        "flatquant_args": args_dict(args),
        "transform_wrappers": wrap_report,
        "transform_state": {"enabled": True, **load_report},
        "reparameterize": {"enabled": True, **reparam_report},
        "eval_state": {"enabled": True, **eval_state_report},
        "vcache_mode": PI05_VCACHE_MODE_CONSUMER_CLOSED,
        "consumer_closure": {"enabled": True, **closure_report},
        "matched_count": post_report["target_linear_count"],
        "excluded_scopes": [
            "vision_tower", "vision_model", "gemma_expert_quantization",
            "action_in_proj", "action_out_proj",
        ],
    }
