from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from torch import nn

_FLATQUANT_ROOT = Path(__file__).resolve().parents[1]
if str(_FLATQUANT_ROOT) not in sys.path:
    sys.path.insert(0, str(_FLATQUANT_ROOT))

from vla_flatquant_transforms import (  # noqa: E402
    args_from_flatquant_metadata,
    load_flatquant_transform_state,
    read_flatquant_transform_metadata,
    reparameterize_flatquant_modules,
    validate_flatquant_eval_state,
    wrap_qwen3vl_text_language_model_with_flatquant,
)
from vla_llm_fake_quant import (  # noqa: E402
    args_dict,
    linear_shape,
)


GROOT_N17_EXPECTED_LLM_SHAPES = {
    "self_attn.q_proj": (2048, 2048),
    "self_attn.k_proj": (1024, 2048),
    "self_attn.v_proj": (1024, 2048),
    "self_attn.o_proj": (2048, 2048),
    "mlp.gate_proj": (6144, 2048),
    "mlp.up_proj": (6144, 2048),
    "mlp.down_proj": (2048, 6144),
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


def resolve_groot_n17_language_model(root: Any) -> tuple[nn.Module, str]:
    """Resolve the GR00T N1.7 Cosmos/Qwen3-VL text language_model."""

    candidates = (
        ("model.backbone.model.model.language_model", ("model", "backbone", "model", "model", "language_model")),
        ("model.backbone.model.language_model", ("model", "backbone", "model", "language_model")),
        ("backbone.model.model.language_model", ("backbone", "model", "model", "language_model")),
        ("backbone.model.language_model", ("backbone", "model", "language_model")),
        ("model.model.language_model", ("model", "model", "language_model")),
        ("model.language_model", ("model", "language_model")),
        ("language_model", ("language_model",)),
    )
    for path, attrs in candidates:
        module = _getattr_chain(root, attrs)
        if module is not None and _looks_like_language_model(module):
            return module, path
    raise AttributeError(
        "Could not resolve GR00T N1.7 LLM backbone. Expected path like "
        "model.backbone.model.model.language_model, model.backbone.model.language_model, "
        "backbone.model.model.language_model, or backbone.model.language_model"
    )


def _iter_groot_n17_targets(language_model: nn.Module):
    for layer_idx, layer in enumerate(language_model.layers):
        yield layer_idx, "self_attn.q_proj", layer.self_attn, "q_proj"
        yield layer_idx, "self_attn.k_proj", layer.self_attn, "k_proj"
        yield layer_idx, "self_attn.v_proj", layer.self_attn, "v_proj"
        yield layer_idx, "self_attn.o_proj", layer.self_attn, "o_proj"
        yield layer_idx, "mlp.gate_proj", layer.mlp, "gate_proj"
        yield layer_idx, "mlp.up_proj", layer.mlp, "up_proj"
        yield layer_idx, "mlp.down_proj", layer.mlp, "down_proj"


def inspect_groot_n17_llm_backbone(root: Any, *, strict: bool = True) -> dict[str, Any]:
    language_model, path = resolve_groot_n17_language_model(root)
    layers = list(language_model.layers)
    target_rows = []
    mismatches = []
    for layer_idx, suffix, parent, child_name in _iter_groot_n17_targets(language_model):
        module = getattr(parent, child_name)
        shape = linear_shape(module)
        expected = GROOT_N17_EXPECTED_LLM_SHAPES[suffix]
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
        "model": "groot_n17",
        "scope": "llm_backbone_only",
        "llm_path": path,
        "num_layers": len(layers),
        "target_linear_count": len(target_rows),
        "expected_target_linear_count": len(layers) * 7,
        "config": {
            "hidden_size": int(getattr(language_model.config, "hidden_size", -1)),
            "intermediate_size": int(getattr(language_model.config, "intermediate_size", -1)),
            "num_attention_heads": int(getattr(language_model.config, "num_attention_heads", -1)),
            "num_key_value_heads": int(getattr(language_model.config, "num_key_value_heads", -1)),
            "head_dim": int(getattr(language_model.config, "head_dim", -1)),
        },
        "targets": target_rows,
        "shape_mismatches": mismatches,
        "preserved_non_linear_attention_ops": ["q_norm", "k_norm", "MRoPE/position_embeddings", "KV cache update"],
    }
    return report


def apply_flatquant_groot_n17_llm_transform_w4a4(
    root: Any,
    *,
    matrix_path: str | Path,
    strict: bool = True,
) -> dict[str, Any]:
    """Install a calibrated GR00T N1.7 FlatQuant W4A4 LLM state."""
    inspect_report = inspect_groot_n17_llm_backbone(root, strict=strict)
    args = args_from_flatquant_metadata(read_flatquant_transform_metadata(matrix_path))
    language_model, _path = resolve_groot_n17_language_model(root)
    wrap_report = wrap_qwen3vl_text_language_model_with_flatquant(language_model, args=args)
    load_report = load_flatquant_transform_state(
        language_model, matrix_path, strict=strict, expected_model="groot_n17"
    )
    reparam_report = reparameterize_flatquant_modules(language_model)
    eval_state_report = validate_flatquant_eval_state(language_model)

    post_report = inspect_groot_n17_llm_backbone(root, strict=strict)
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
        "matched_count": post_report["target_linear_count"],
        "excluded_scopes": [
            "visual", "vision_model", "action_head", "vl_self_attention",
            "embeddings", "lm_head",
        ],
    }
