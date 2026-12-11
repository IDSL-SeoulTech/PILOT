from __future__ import annotations

import inspect
import math
from pathlib import Path
from typing import Any, Callable

import torch
from torch import nn
from torch.nn.utils import parametrize

from flatquant.function_utils import get_decompose_dim, get_init_scale
from flatquant.trans_utils import (
    InvDecomposeTransMatrix,
    InvSingleTransMatrix,
    SVDDecomposeTransMatrix,
    SVDSingleTransMatrix,
)
from vla_llm_fake_quant import FlatQuantW4A4Args, FlatQuantW4A4Linear, force_fake_quant_forward


class _LogExpPositiveDiag(nn.Module):
    """Expose a finite positive ``exp(u)`` using only dtype-derived bounds."""

    def forward(self, unconstrained: torch.Tensor) -> torch.Tensor:
        if not unconstrained.dtype.is_floating_point:
            raise TypeError("log-positive diagonal parameter must be floating point")
        # The transform path casts the effective scale to the activation dtype.
        # Bound for the narrowest supported activation type so an FP32 scale cannot
        # overflow merely by being consumed by FP16 inference.
        finfo = torch.finfo(torch.float16)
        # IEEE FP16 minimum positive subnormal is 2^-24. Using ``finfo.tiny``
        # (minimum normal) would silently change FlatQuant's valid 1e-5 initializer.
        lower = math.log(2.0 ** -24)
        # A factor-of-two margin avoids roundoff overflowing exp(log(max)). This is
        # a numerical dtype bound, not a calibration hyperparameter.
        upper = math.log(finfo.max) - math.log(2.0)
        return torch.exp(unconstrained.clamp(min=lower, max=upper))

    def right_inverse(self, scale: torch.Tensor) -> torch.Tensor:
        if not torch.isfinite(scale).all() or bool((scale <= 0).any()):
            raise ValueError("log-positive diagonal initialization must be finite and > 0")
        return torch.log(scale)


def _maybe_parameterize_positive_diag(trans: nn.Module, args: FlatQuantW4A4Args) -> None:
    if not bool(getattr(args, "log_positive_diag", False)):
        return
    if not bool(getattr(trans, "add_diag", False)) or not hasattr(trans, "diag_scale"):
        return
    parametrize.register_parametrization(trans, "diag_scale", _LogExpPositiveDiag())


def _decompose_trans(args: FlatQuantW4A4Args, size: int) -> nn.Module:
    left, right = get_decompose_dim(int(size))
    cls = InvDecomposeTransMatrix if bool(args.direct_inv) else SVDDecomposeTransMatrix
    trans = cls(left, right, add_diag=bool(args.add_diag))
    _maybe_parameterize_positive_diag(trans, args)
    return trans




def _single_trans(args: FlatQuantW4A4Args, size: int) -> nn.Module:
    cls = InvSingleTransMatrix if bool(args.direct_inv) else SVDSingleTransMatrix
    return cls(int(size))


class _IdentitySingleTrans(nn.Module):
    """No-op stand-in for a value-cache SingleTransMatrix.

    Used when a model configuration has no value-cache basis transform. It keeps
    the structured output-projection fold well-defined without adding state.
    """

    def __init__(self, size: int) -> None:
        super().__init__()
        self.size = int(size)
        self._eval_mode = False

    def forward(self, inp: torch.Tensor, inv_t: bool = False) -> torch.Tensor:
        return inp

    def get_matrix(self, inv_t: bool = False) -> torch.Tensor:
        return torch.eye(self.size)

    def to_eval_mode(self) -> None:
        self._eval_mode = True


def _update_smax(current: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    x_max = x.detach().reshape(-1, x.shape[-1]).abs().max(dim=0)[0].to(current.device)
    return torch.maximum(current, x_max)


def _maybe_init_diag(trans: nn.Module | None, weight_smax: torch.Tensor, act_smax: torch.Tensor, alpha: float) -> None:
    if trans is not None and getattr(trans, "add_diag", False) and hasattr(trans, "diag_scale"):
        scale = get_init_scale(weight_smax.detach().to(act_smax.device), act_smax.detach(), alpha).to(trans.diag_scale)
        if parametrize.is_parametrized(trans, "diag_scale"):
            # ``diag_scale`` is the effective exp(u); initialize the stored u exactly.
            parametrization = trans.parametrizations.diag_scale[0]
            raw = parametrization.right_inverse(scale)
            trans.parametrizations.diag_scale.original.data.copy_(raw)
        else:
            trans.diag_scale.data.copy_(scale)


def _structured_o_proj_trans(o_trans: nn.Module | None, vcache_trans: nn.Module | None) -> list[torch.Tensor] | None:
    if o_trans is None or vcache_trans is None:
        return None
    return [o_trans.get_matrix(inv_t=True), vcache_trans.get_matrix(inv_t=True)]


def _apply_o_head_trans(attn_output: torch.Tensor, o_trans: nn.Module | None, *, num_heads: int, head_dim: int, module_name: str) -> torch.Tensor:
    if attn_output.ndim != 4:
        raise ValueError(f"{module_name}: expected attention output rank 4 before o_trans, got {tuple(attn_output.shape)}")
    if int(attn_output.shape[-2]) != int(num_heads) or int(attn_output.shape[-1]) != int(head_dim):
        raise ValueError(f"{module_name}: expected attention output [B,S,{num_heads},{head_dim}] before o_trans, got {tuple(attn_output.shape)}")
    if o_trans is None:
        return attn_output
    init_shape = attn_output.shape
    flat = attn_output.reshape(-1, int(num_heads), int(head_dim))
    matrix = o_trans.get_matrix().T.to(flat)
    return torch.matmul(matrix, flat).reshape(init_shape)


def _cache_update_like_installed_attention(
    past_key_values: Any,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
    layer_idx: int,
    cache_kwargs: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Match installed Gemma/Qwen3-VL attention cache update semantics."""

    update = past_key_values.update
    try:
        signature = inspect.signature(update)
    except (TypeError, ValueError):
        return update(key_states, value_states, layer_idx)

    required_positional = [
        param
        for param in signature.parameters.values()
        if param.kind in (param.POSITIONAL_ONLY, param.POSITIONAL_OR_KEYWORD)
        and param.default is inspect.Signature.empty
    ]
    if len(required_positional) >= 4:
        return update(key_states, value_states, layer_idx, cache_kwargs)
    return update(key_states, value_states, layer_idx)


def _attention_interface_gemma(config: Any):
    from transformers.models.gemma import modeling_gemma as gemma_mod

    return gemma_mod.ALL_ATTENTION_FUNCTIONS.get_interface(
        config._attn_implementation,
        gemma_mod.eager_attention_forward,
    )


def _attention_interface_qwen3vl(config: Any):
    from transformers.models.qwen3_vl import modeling_qwen3_vl as qwen3vl_mod

    if config._attn_implementation == "eager":
        return qwen3vl_mod.eager_attention_forward
    return qwen3vl_mod.ALL_ATTENTION_FUNCTIONS[config._attn_implementation]


class FlatQuantTransMLP(nn.Module):
    def __init__(self, module: nn.Module, args: FlatQuantW4A4Args | None = None) -> None:
        super().__init__()
        self.args = args or FlatQuantW4A4Args()
        self.config = getattr(module, "config", None)
        self.hidden_size = int(getattr(module, "hidden_size", module.gate_proj.in_features))
        self.intermediate_size = int(getattr(module, "intermediate_size", module.gate_proj.out_features))
        self.act_fn = module.act_fn
        self.gate_proj = FlatQuantW4A4Linear(module.gate_proj, self.args, name="gate_proj")
        self.up_proj = FlatQuantW4A4Linear(module.up_proj, self.args, name="up_proj")
        self.down_proj = FlatQuantW4A4Linear(module.down_proj, self.args, name="down_proj")
        self.up_gate_trans = _decompose_trans(self.args, self.gate_proj.in_features)
        self.down_trans = _decompose_trans(self.args, self.down_proj.in_features)
        self._ori_mode = False
        self._eval_mode = False
        self.diag_init = str(getattr(self.args, "diag_init", "sq_style"))
        if self.diag_init == "sq_style":
            self.register_buffer("up_smax", torch.ones_like(self.up_proj.linear.weight.abs().max(dim=0)[0], dtype=torch.float32) * 1e-5, persistent=False)
            self.register_buffer("down_smax", torch.ones_like(self.down_proj.linear.weight.abs().max(dim=0)[0], dtype=torch.float32) * 1e-5, persistent=False)

    def _ori_forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.diag_init == "sq_style" and hasattr(self, "up_smax"):
            self.up_smax = _update_smax(self.up_smax, x)
        hidden = self.act_fn(self.gate_proj._ori_forward(x)) * self.up_proj._ori_forward(x)
        if self.diag_init == "sq_style" and hasattr(self, "down_smax"):
            self.down_smax = _update_smax(self.down_smax, hidden)
        return self.down_proj._ori_forward(hidden)

    def _trans_forward(self, x: torch.Tensor) -> torch.Tensor:
        x_t = self.up_gate_trans(x)
        hidden = self.act_fn(self.gate_proj(x_t, qa_trans=self.up_gate_trans)) * self.up_proj(x_t, qa_trans=self.up_gate_trans)
        hidden_t = self.down_trans(hidden)
        return self.down_proj(hidden_t, qa_trans=self.down_trans)

    def _eval_forward(self, x: torch.Tensor) -> torch.Tensor:
        # After reparameterize the projection weights carry the folded transforms,
        # but the online (Kronecker) input transforms cannot be fused into an
        # elementwise RMSNorm and must still be applied at runtime -- exactly like
        # the FlatQuant `_trans_forward` path. Only the `diag_scale` part
        # is fused (into the LayerNorm here / into up_proj for down_trans), which is
        # why `use_diag` is False on these transforms after reparameterize. The
        # eval-mode linears ignore `qa_trans` and use their pre-folded weights.
        x_t = self.up_gate_trans(x)
        hidden = self.act_fn(self.gate_proj(x_t)) * self.up_proj(x_t)
        hidden_t = self.down_trans(hidden)
        return self.down_proj(hidden_t)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._ori_mode:
            return self._ori_forward(x)
        if self._eval_mode:
            return self._eval_forward(x)
        return self._trans_forward(x)

    def set_quant_state(self, enabled: bool = True) -> None:
        self._ori_mode = False
        self._eval_mode = False
        for module in (self.gate_proj, self.up_proj, self.down_proj):
            module._eval_mode = False
            module.weight_quantizer.enable = bool(enabled)
            module.act_quantizer.enable = bool(enabled)

    def to_quant_mode(self) -> None:
        self.set_quant_state(True)

    def to_ori_mode(self) -> None:
        self._ori_mode = True
        self._eval_mode = False

    def to_eval_mode(self) -> None:
        self._ori_mode = False
        self._eval_mode = True
        for module in (self.gate_proj, self.up_proj, self.down_proj):
            module._eval_mode = True
            module.weight_quantizer.enable = True
            module.act_quantizer.enable = True

    def init_diag_scale(self, alpha: float | None = None) -> None:
        if self.diag_init != "sq_style" or not hasattr(self, "up_smax") or not hasattr(self, "down_smax"):
            return
        alpha = float(self.args.diag_alpha if alpha is None else alpha)
        upw_smax = torch.cat([self.up_proj.linear.weight, self.gate_proj.linear.weight], dim=0).abs().max(dim=0)[0]
        downw_smax = self.down_proj.linear.weight.abs().max(dim=0)[0]
        _maybe_init_diag(self.up_gate_trans, upw_smax, self.up_smax, alpha)
        _maybe_init_diag(self.down_trans, downw_smax, self.down_smax, alpha)
        del self.up_smax, self.down_smax
        self.diag_init = "done"

    def reparameterize(self) -> None:
        self.up_gate_trans.to_eval_mode()
        self.down_trans.to_eval_mode()
        self.gate_proj.reparameterize(qa_trans=self.up_gate_trans)
        self.up_proj.reparameterize(qa_trans=self.up_gate_trans)
        self.down_proj.reparameterize(qa_trans=self.down_trans)
        if getattr(self.up_gate_trans, "add_diag", False):
            self.up_gate_trans.use_diag = False
        if getattr(self.down_trans, "add_diag", False):
            up_weight = self.up_proj.linear.weight
            ori_dtype = up_weight.dtype
            folded = up_weight.to(torch.float64).T.mul(self.down_trans.diag_scale.to(torch.float64)).T
            self.up_proj.linear.weight.data = folded.to(ori_dtype)
            self.down_trans.use_diag = False
        self.to_eval_mode()

    def rep_matrix_only(self) -> None:
        self.up_gate_trans.to_eval_mode()
        self.down_trans.to_eval_mode()


class _FlatQuantAttentionBase(nn.Module):
    def _init_common(self, module: nn.Module, args: FlatQuantW4A4Args | None, *, name: str) -> None:
        self.args = args or FlatQuantW4A4Args()
        self._flatquant_name = name
        self.config = module.config
        self.layer_idx = module.layer_idx
        self.head_dim = int(getattr(module, "head_dim", getattr(self.config, "head_dim", self.config.hidden_size // self.config.num_attention_heads)))
        self.num_attention_heads = int(getattr(self.config, "num_attention_heads"))
        self.num_key_value_heads = int(getattr(self.config, "num_key_value_heads", self.num_attention_heads))
        self.num_key_value_groups = int(getattr(module, "num_key_value_groups", self.num_attention_heads // self.num_key_value_heads))
        self.hidden_size = int(getattr(self.config, "hidden_size", self.num_attention_heads * self.head_dim))
        self.scaling = module.scaling
        self.attention_dropout = module.attention_dropout
        self.is_causal = module.is_causal
        self.q_proj = FlatQuantW4A4Linear(module.q_proj, self.args, name="q_proj")
        self.k_proj = FlatQuantW4A4Linear(module.k_proj, self.args, name="k_proj")
        self.v_proj = FlatQuantW4A4Linear(module.v_proj, self.args, name="v_proj")
        self.o_proj = FlatQuantW4A4Linear(module.o_proj, self.args, name="o_proj")
        self.ln_trans = _decompose_trans(self.args, self.q_proj.in_features)
        self.o_trans = _single_trans(self.args, self.num_attention_heads)
        self.kcache_trans = None
        if bool(getattr(self.args, "use_vcache_trans", True)):
            self.vcache_trans = _single_trans(self.args, self.head_dim)
        else:
            self.vcache_trans = _IdentitySingleTrans(self.head_dim)
        self._ori_mode = False
        self._eval_mode = False
        for attr in ("layer_type",):
            if hasattr(module, attr):
                setattr(self, attr, getattr(module, attr))
        self.diag_init = str(getattr(self.args, "diag_init", "sq_style"))
        if self.diag_init == "sq_style":
            self.register_buffer("ln_smax", torch.ones_like(self.q_proj.linear.weight.abs().max(dim=0)[0], dtype=torch.float32) * 1e-5, persistent=False)

    def _record_ln_smax(self, hidden_states: torch.Tensor) -> None:
        if self.diag_init == "sq_style" and hasattr(self, "ln_smax"):
            self.ln_smax = _update_smax(self.ln_smax, hidden_states)

    def _project_qkv(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self._ori_mode:
            self._record_ln_smax(hidden_states)
            return self.q_proj._ori_forward(hidden_states), self.k_proj._ori_forward(hidden_states), self.v_proj._ori_forward(hidden_states)
        if self._eval_mode:
            # The reparameterized q/k/v weights carry the folded ln_trans (and, for
            # non-separate v, the folded vcache out_trans). The online ln_trans input
            # transform cannot be fused into the RMSNorm, so it must still be applied
            # here -- the eval-mode linears ignore `qa_trans` and use folded weights.
            hidden_t = self.ln_trans(hidden_states)
            return self.q_proj(hidden_t), self.k_proj(hidden_t), self.v_proj(hidden_t)
        hidden_t = self.ln_trans(hidden_states)
        q = self.q_proj(hidden_t, qa_trans=self.ln_trans)
        k = self.k_proj(hidden_t, qa_trans=self.ln_trans)
        if bool(self.args.separate_vtrans):
            v = self.v_proj(hidden_t, qa_trans=self.ln_trans)
        else:
            v = self.v_proj(hidden_t, qa_trans=self.ln_trans, out_trans=self.vcache_trans)
        return q, k, v

    def _reshape_qkv(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, input_shape: torch.Size) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q_expected = self.num_attention_heads * self.head_dim
        kv_expected = self.num_key_value_heads * self.head_dim
        if q.shape[-1] != q_expected:
            raise ValueError(f"{self._flatquant_name}: q_proj output {q.shape[-1]} != {q_expected}")
        if k.shape[-1] != kv_expected or v.shape[-1] != kv_expected:
            raise ValueError(f"{self._flatquant_name}: k/v output dims {(k.shape[-1], v.shape[-1])} != {kv_expected}")
        q = q.view(*input_shape, self.num_attention_heads, self.head_dim).transpose(1, 2)
        k = k.view(*input_shape, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        v = v.view(*input_shape, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        return q, k, v

    def _maybe_transform_value_states(self, value_states: torch.Tensor) -> torch.Tensor:
        if self._ori_mode:
            return value_states
        if bool(self.args.separate_vtrans):
            return self.vcache_trans(value_states)
        return value_states

    def _finish_attention_output(self, attn_output: torch.Tensor, input_shape: torch.Size) -> torch.Tensor:
        if self._ori_mode:
            if attn_output.ndim != 4:
                raise ValueError(f"{self._flatquant_name}: expected rank-4 attention output, got {tuple(attn_output.shape)}")
            attn_output = attn_output.reshape(*input_shape, -1).contiguous()
            return self.o_proj._ori_forward(attn_output)
        attn_output = _apply_o_head_trans(attn_output, self.o_trans, num_heads=self.num_attention_heads, head_dim=self.head_dim, module_name=self._flatquant_name)
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        if self._eval_mode:
            return self.o_proj(attn_output)
        return self.o_proj(attn_output, qa_trans=_structured_o_proj_trans(self.o_trans, self.vcache_trans))

    def set_quant_state(self, enabled: bool = True) -> None:
        self._ori_mode = False
        self._eval_mode = False
        for module in (self.q_proj, self.k_proj, self.v_proj, self.o_proj):
            module._eval_mode = False
            module.weight_quantizer.enable = bool(enabled)
            module.act_quantizer.enable = bool(enabled)

    def to_quant_mode(self) -> None:
        self.set_quant_state(True)

    def to_ori_mode(self) -> None:
        self._ori_mode = True
        self._eval_mode = False

    def to_eval_mode(self) -> None:
        self._ori_mode = False
        self._eval_mode = True
        for module in (self.q_proj, self.k_proj, self.v_proj, self.o_proj):
            module._eval_mode = True
            module.weight_quantizer.enable = True
            module.act_quantizer.enable = True

    def init_diag_scale(self, alpha: float | None = None) -> None:
        if self.diag_init != "sq_style" or not hasattr(self, "ln_smax"):
            return
        alpha = float(self.args.diag_alpha if alpha is None else alpha)
        qkvw_smax = torch.cat([self.q_proj.linear.weight, self.k_proj.linear.weight, self.v_proj.linear.weight], dim=0).abs().max(dim=0)[0]
        _maybe_init_diag(self.ln_trans, qkvw_smax, self.ln_smax, alpha)
        del self.ln_smax
        self.diag_init = "done"

    def reparameterize(self) -> None:
        self.ln_trans.to_eval_mode()
        self.vcache_trans.to_eval_mode()
        self.o_trans.to_eval_mode()
        self.q_proj.reparameterize(qa_trans=self.ln_trans)
        self.k_proj.reparameterize(qa_trans=self.ln_trans)
        if bool(self.args.separate_vtrans):
            self.v_proj.reparameterize(qa_trans=self.ln_trans)
        else:
            self.v_proj.reparameterize(qa_trans=self.ln_trans, out_trans=self.vcache_trans)
        self.o_proj.reparameterize(qa_trans=_structured_o_proj_trans(self.o_trans, self.vcache_trans))
        self.to_eval_mode()

    def rep_matrix_only(self) -> None:
        self.ln_trans.to_eval_mode()
        self.vcache_trans.to_eval_mode()
        self.o_trans.to_eval_mode()


class FlatQuantGemmaAttention(_FlatQuantAttentionBase):
    def __init__(self, module: nn.Module, args: FlatQuantW4A4Args | None = None) -> None:
        super().__init__()
        self._init_common(module, args, name="FlatQuantGemmaAttention")

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: torch.Tensor | None = None,
        past_key_values: Any | None = None,
        cache_position: torch.LongTensor | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        from transformers.models.gemma import modeling_gemma as gemma_mod

        input_shape = hidden_states.shape[:-1]
        q, k, v = self._project_qkv(hidden_states)
        query_states, key_states, value_states = self._reshape_qkv(q, k, v, input_shape)
        cos, sin = position_embeddings
        query_states, key_states = gemma_mod.apply_rotary_pos_emb(query_states, key_states, cos, sin)
        value_states = self._maybe_transform_value_states(value_states)
        if past_key_values is not None:
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = _cache_update_like_installed_attention(
                past_key_values,
                key_states,
                value_states,
                self.layer_idx,
                cache_kwargs,
            )
        attn_output, attn_weights = _attention_interface_gemma(self.config)(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            **kwargs,
        )
        attn_output = self._finish_attention_output(attn_output, input_shape)
        return attn_output, attn_weights


class FlatQuantQwen3VLTextAttention(_FlatQuantAttentionBase):
    def __init__(self, module: nn.Module, args: FlatQuantW4A4Args | None = None) -> None:
        super().__init__()
        self._init_common(module, args, name="FlatQuantQwen3VLTextAttention")
        self.q_norm = module.q_norm
        self.k_norm = module.k_norm

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        past_key_values: Any | None = None,
        cache_position: torch.LongTensor | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        from transformers.models.qwen3_vl import modeling_qwen3_vl as qwen3vl_mod

        input_shape = hidden_states.shape[:-1]
        q, k, v = self._project_qkv(hidden_states)
        q_expected = self.num_attention_heads * self.head_dim
        kv_expected = self.num_key_value_heads * self.head_dim
        if q.shape[-1] != q_expected or k.shape[-1] != kv_expected or v.shape[-1] != kv_expected:
            raise ValueError(
                f"FlatQuantQwen3VLTextAttention q/k/v dims {(q.shape[-1], k.shape[-1], v.shape[-1])} "
                f"!= {(q_expected, kv_expected, kv_expected)}"
            )
        query_states = self.q_norm(q.view(*input_shape, self.num_attention_heads, self.head_dim)).transpose(1, 2)
        key_states = self.k_norm(k.view(*input_shape, self.num_key_value_heads, self.head_dim)).transpose(1, 2)
        value_states = v.view(*input_shape, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        cos, sin = position_embeddings
        query_states, key_states = qwen3vl_mod.apply_rotary_pos_emb(query_states, key_states, cos, sin)
        value_states = self._maybe_transform_value_states(value_states)
        if past_key_values is not None:
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = _cache_update_like_installed_attention(
                past_key_values,
                key_states,
                value_states,
                self.layer_idx,
                cache_kwargs,
            )
        attn_output, attn_weights = _attention_interface_qwen3vl(self.config)(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            **kwargs,
        )
        attn_output = self._finish_attention_output(attn_output, input_shape)
        return attn_output, attn_weights


def _wrapped_target_names(num_layers: int) -> list[str]:
    names: list[str] = []
    for layer_idx in range(int(num_layers)):
        names.extend([
            f"layers.{layer_idx}.self_attn.q_proj",
            f"layers.{layer_idx}.self_attn.k_proj",
            f"layers.{layer_idx}.self_attn.v_proj",
            f"layers.{layer_idx}.self_attn.o_proj",
            f"layers.{layer_idx}.mlp.gate_proj",
            f"layers.{layer_idx}.mlp.up_proj",
            f"layers.{layer_idx}.mlp.down_proj",
        ])
    return names


def wrap_gemma_language_model_with_flatquant(language_model: nn.Module, args: FlatQuantW4A4Args | None = None) -> dict[str, Any]:
    args = args or FlatQuantW4A4Args()
    replaced = 0
    for layer in language_model.layers:
        if not isinstance(layer.self_attn, FlatQuantGemmaAttention):
            source = layer.self_attn
            source_device = source.q_proj.weight.device
            layer.self_attn = FlatQuantGemmaAttention(source, args=args).to(
                device=source_device
            )
            replaced += 4
        if not isinstance(layer.mlp, FlatQuantTransMLP):
            source = layer.mlp
            source_device = source.gate_proj.weight.device
            layer.mlp = FlatQuantTransMLP(source, args=args).to(device=source_device)
            replaced += 3
    force_fake_quant_forward(language_model)
    names = _wrapped_target_names(len(language_model.layers))
    return {"transform_wrapped_linears": replaced, "layers": len(language_model.layers), "target_linear_count": len(names), "wrapped_module_names": names}


def wrap_qwen3vl_text_language_model_with_flatquant(language_model: nn.Module, args: FlatQuantW4A4Args | None = None) -> dict[str, Any]:
    args = args or FlatQuantW4A4Args()
    replaced = 0
    for layer in language_model.layers:
        if not isinstance(layer.self_attn, FlatQuantQwen3VLTextAttention):
            source = layer.self_attn
            source_device = source.q_proj.weight.device
            layer.self_attn = FlatQuantQwen3VLTextAttention(source, args=args).to(
                device=source_device
            )
            replaced += 4
        if not isinstance(layer.mlp, FlatQuantTransMLP):
            source = layer.mlp
            source_device = source.gate_proj.weight.device
            layer.mlp = FlatQuantTransMLP(source, args=args).to(device=source_device)
            replaced += 3
    force_fake_quant_forward(language_model)
    names = _wrapped_target_names(len(language_model.layers))
    return {"transform_wrapped_linears": replaced, "layers": len(language_model.layers), "target_linear_count": len(names), "wrapped_module_names": names}


def set_transform_ori_mode(module: nn.Module, enabled: bool) -> None:
    for submodule in module.modules():
        if isinstance(submodule, (FlatQuantGemmaAttention, FlatQuantQwen3VLTextAttention, FlatQuantTransMLP)):
            if enabled:
                submodule.to_ori_mode()
            else:
                submodule.to_quant_mode()


def init_diag_scales(module: nn.Module, alpha: float) -> None:
    for submodule in module.modules():
        if isinstance(submodule, (FlatQuantGemmaAttention, FlatQuantQwen3VLTextAttention, FlatQuantTransMLP)):
            submodule.init_diag_scale(alpha=alpha)


def _fuse_layernorm_diag(layernorm: nn.Module | None, trans: nn.Module | None) -> bool:
    if layernorm is None or trans is None or not getattr(trans, "add_diag", False) or not hasattr(trans, "diag_scale"):
        return False
    weight = getattr(layernorm, "weight", None)
    if weight is None:
        return False
    ori_dtype = weight.data.dtype
    w64 = weight.data.to(torch.float64)
    d64 = trans.diag_scale.to(torch.float64)
    if _is_one_offset_rmsnorm(layernorm):
        # Gemma-family RMSNorm scales by (1 + w), so the fused parameter is
        # (1 + w) * d - 1 rather than w * d.
        weight.data = ((1.0 + w64).mul(d64) - 1.0).to(ori_dtype)
    else:
        weight.data = w64.mul(d64).to(ori_dtype)
    if hasattr(trans, "use_diag"):
        trans.use_diag = False
    return True


def _is_one_offset_rmsnorm(layernorm: nn.Module) -> bool:
    """True for RMSNorm variants that scale by (1 + weight) instead of weight (Gemma family)."""
    return "gemma" in type(layernorm).__name__.lower()


def reparameterize_flatquant_modules(module: nn.Module) -> dict[str, Any]:
    count = 0
    fused_layernorms = 0
    layers = getattr(module, "layers", None)
    if layers is not None:
        for layer in layers:
            if isinstance(getattr(layer, "self_attn", None), (FlatQuantGemmaAttention, FlatQuantQwen3VLTextAttention)):
                layer.self_attn.reparameterize()
                count += 1
                if _fuse_layernorm_diag(getattr(layer, "input_layernorm", None), layer.self_attn.ln_trans):
                    fused_layernorms += 1
            if isinstance(getattr(layer, "mlp", None), FlatQuantTransMLP):
                layer.mlp.reparameterize()
                count += 1
                if _fuse_layernorm_diag(getattr(layer, "post_attention_layernorm", None), layer.mlp.up_gate_trans):
                    fused_layernorms += 1
        return {"reparameterized_modules": count, "fused_layernorms": fused_layernorms}
    for _name, submodule in iter_transform_state_modules(module):
        submodule.reparameterize()
        count += 1
    return {"reparameterized_modules": count, "fused_layernorms": fused_layernorms}


def validate_flatquant_eval_state(module: nn.Module) -> dict[str, Any]:
    wrappers = 0
    linears = 0
    bad_wrappers: list[str] = []
    bad_linears: list[str] = []
    for name, submodule in module.named_modules():
        if isinstance(submodule, (FlatQuantGemmaAttention, FlatQuantQwen3VLTextAttention, FlatQuantTransMLP)):
            wrappers += 1
            if not getattr(submodule, "_eval_mode", False):
                bad_wrappers.append(name)
        if isinstance(submodule, FlatQuantW4A4Linear):
            linears += 1
            if not getattr(submodule, "_eval_mode", False):
                bad_linears.append(name)
            if not submodule.weight_quantizer.enable or not submodule.act_quantizer.enable:
                bad_linears.append(name + ":quantizer_disabled")
    if bad_wrappers or bad_linears:
        raise RuntimeError(f"FlatQuant eval state validation failed: bad_wrappers={bad_wrappers[:3]} bad_linears={bad_linears[:3]}")
    return {"wrappers": wrappers, "flatquant_linears": linears, "eval_state_valid": True}


def iter_transform_state_modules(root: nn.Module):
    for name, module in root.named_modules():
        if isinstance(module, (FlatQuantGemmaAttention, FlatQuantQwen3VLTextAttention, FlatQuantTransMLP)):
            yield name, module


def _metadata_lwc_lac(metadata: dict[str, Any] | None) -> tuple[bool, bool]:
    metadata = dict(metadata or {})
    return bool(metadata.get("lwc", True)), bool(metadata.get("lac", True))


def _runtime_transform_metadata(modules: list[tuple[str, nn.Module]]) -> dict[str, Any]:
    if not modules:
        return {}
    args = getattr(modules[0][1], "args", FlatQuantW4A4Args())
    return {
        "w_bits": int(args.w_bits),
        "a_bits": int(args.a_bits),
        "q_bits": int(args.q_bits),
        "k_bits": int(args.k_bits),
        "v_bits": int(args.v_bits),
        "w_asym": bool(args.w_asym),
        "a_asym": bool(args.a_asym),
        "q_asym": bool(args.q_asym),
        "k_asym": bool(args.k_asym),
        "v_asym": bool(args.v_asym),
        "w_groupsize": int(args.w_groupsize),
        "a_groupsize": int(args.a_groupsize),
        "q_groupsize": int(args.q_groupsize),
        "k_groupsize": int(args.k_groupsize),
        "v_groupsize": int(args.v_groupsize),
        "add_diag": bool(args.add_diag),
        "direct_inv": bool(args.direct_inv),
        "separate_vtrans": bool(args.separate_vtrans),
        "use_vcache_trans": bool(getattr(args, "use_vcache_trans", True)),
        "log_positive_diag": bool(getattr(args, "log_positive_diag", False)),
        "diag_init": str(args.diag_init),
        "diag_alpha": float(args.diag_alpha),
        "lwc": bool(args.lwc),
        "lac": bool(args.lac),
    }


def _validate_transform_config_metadata(metadata: dict[str, Any], modules: dict[str, nn.Module]) -> list[str]:
    if not modules:
        return []
    errors: list[str] = []
    bool_defaults = {
        "w_asym": False,
        "a_asym": False,
        "q_asym": False,
        "k_asym": False,
        "v_asym": False,
        "direct_inv": True,
        "separate_vtrans": False,
        "use_vcache_trans": True,
        "log_positive_diag": False,
        "add_diag": True,
        "lwc": True,
        "lac": True,
    }
    int_defaults = {
        "w_bits": 4,
        "a_bits": 4,
        "q_bits": 16,
        "k_bits": 16,
        "v_bits": 16,
        "w_groupsize": -1,
        "a_groupsize": -1,
        "q_groupsize": -1,
        "k_groupsize": -1,
        "v_groupsize": -1,
    }
    str_defaults = {"diag_init": "sq_style"}
    float_defaults = {"diag_alpha": 0.3}

    for field, default in bool_defaults.items():
        checkpoint_value = bool(metadata.get(field, default))
        runtime_values = {bool(getattr(getattr(module, "args", FlatQuantW4A4Args()), field, default)) for module in modules.values()}
        if len(runtime_values) != 1:
            errors.append(f"runtime wrappers disagree for {field}: {sorted(runtime_values)}")
            continue
        runtime_value = next(iter(runtime_values))
        if checkpoint_value != runtime_value:
            errors.append(f"{field} mismatch: checkpoint={checkpoint_value} runtime={runtime_value}")
    for field, default in int_defaults.items():
        checkpoint_value = int(metadata.get(field, default))
        runtime_values = {int(getattr(getattr(module, "args", FlatQuantW4A4Args()), field, default)) for module in modules.values()}
        if len(runtime_values) != 1:
            errors.append(f"runtime wrappers disagree for {field}: {sorted(runtime_values)}")
            continue
        runtime_value = next(iter(runtime_values))
        if checkpoint_value != runtime_value:
            errors.append(f"{field} mismatch: checkpoint={checkpoint_value} runtime={runtime_value}")
    for field, default in str_defaults.items():
        checkpoint_value = str(metadata.get(field, default))
        runtime_values = {str(getattr(getattr(module, "args", FlatQuantW4A4Args()), field, default)) for module in modules.values()}
        if len(runtime_values) != 1:
            errors.append(f"runtime wrappers disagree for {field}: {sorted(runtime_values)}")
            continue
        runtime_value = next(iter(runtime_values))
        if checkpoint_value != runtime_value:
            errors.append(f"{field} mismatch: checkpoint={checkpoint_value} runtime={runtime_value}")
    for field, default in float_defaults.items():
        checkpoint_value = float(metadata.get(field, default))
        runtime_values = {float(getattr(getattr(module, "args", FlatQuantW4A4Args()), field, default)) for module in modules.values()}
        if len(runtime_values) != 1:
            errors.append(f"runtime wrappers disagree for {field}: {sorted(runtime_values)}")
            continue
        runtime_value = next(iter(runtime_values))
        if abs(checkpoint_value - runtime_value) > 1e-12:
            errors.append(f"{field} mismatch: checkpoint={checkpoint_value} runtime={runtime_value}")
    return errors


def _validate_transform_entry_shapes(
    entries: dict[str, Any],
    modules: dict[str, nn.Module],
    *,
    lwc: bool,
    lac: bool,
) -> list[dict[str, Any]]:
    incompatible: list[dict[str, Any]] = []
    for name, entry in entries.items():
        module = modules.get(str(name))
        if module is None:
            continue
        if not isinstance(entry, dict):
            incompatible.append({"module": str(name), "error": f"entry must be dict, got {type(entry)!r}"})
            continue
        module_state = module.state_dict()
        for key, value in entry.items():
            if not _is_transform_state_key(str(key), lwc=True, lac=True):
                continue
            expected = module_state.get(str(key))
            if expected is None:
                incompatible.append({"module": str(name), "key": str(key), "error": "unexpected transform key"})
                continue
            if not torch.is_tensor(value):
                incompatible.append({"module": str(name), "key": str(key), "error": f"value must be tensor, got {type(value)!r}"})
                continue
            if value.dtype.is_floating_point and not torch.isfinite(value).all():
                incompatible.append({
                    "module": str(name),
                    "key": str(key),
                    "error": "non-finite transform tensor",
                })
                continue
            if tuple(value.shape) != tuple(expected.shape):
                incompatible.append({
                    "module": str(name),
                    "key": str(key),
                    "checkpoint_shape": list(value.shape),
                    "runtime_shape": list(expected.shape),
                })
        for key in module_state.keys():
            if _is_transform_state_key(str(key), lwc=lwc, lac=lac) and key not in entry:
                incompatible.append({"module": str(name), "key": str(key), "error": "missing transform key"})
    return incompatible


def _is_transform_state_key(key: str, *, lwc: bool = False, lac: bool = False) -> bool:
    if "trans" in key:
        return True
    if lwc and "clip_factor_w" in key:
        return True
    if lac and "clip_factor_a" in key:
        return True
    return False


def read_flatquant_transform_metadata(path: str | Path) -> dict[str, Any]:
    path = Path(path).expanduser().resolve()
    try:
        state = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        state = torch.load(path, map_location="cpu")
    if isinstance(state, dict) and isinstance(state.get("metadata"), dict):
        return dict(state["metadata"])
    return {}


def args_from_flatquant_metadata(metadata: dict[str, Any] | None) -> FlatQuantW4A4Args:
    metadata = dict(metadata or {})
    return FlatQuantW4A4Args(
        w_bits=int(metadata.get("w_bits", metadata.get("weight_bits", 4))),
        a_bits=int(metadata.get("a_bits", metadata.get("activation_bits", 4))),
        q_bits=int(metadata.get("q_bits", 16)),
        k_bits=int(metadata.get("k_bits", 16)),
        v_bits=int(metadata.get("v_bits", 16)),
        w_asym=bool(metadata.get("w_asym", False)),
        a_asym=bool(metadata.get("a_asym", False)),
        q_asym=bool(metadata.get("q_asym", False)),
        k_asym=bool(metadata.get("k_asym", False)),
        v_asym=bool(metadata.get("v_asym", False)),
        w_groupsize=int(metadata.get("w_groupsize", -1)),
        a_groupsize=int(metadata.get("a_groupsize", -1)),
        q_groupsize=int(metadata.get("q_groupsize", -1)),
        k_groupsize=int(metadata.get("k_groupsize", -1)),
        v_groupsize=int(metadata.get("v_groupsize", -1)),
        add_diag=bool(metadata.get("add_diag", True)),
        direct_inv=bool(metadata.get("direct_inv", True)),
        separate_vtrans=bool(metadata.get("separate_vtrans", False)),
        use_vcache_trans=bool(metadata.get("use_vcache_trans", True)),
        log_positive_diag=bool(metadata.get("log_positive_diag", False)),
        diag_init=str(metadata.get("diag_init", "sq_style")),
        diag_alpha=float(metadata.get("diag_alpha", 0.3)),
        lwc=bool(metadata.get("lwc", True)),
        lac=bool(metadata.get("lac", True)),
    )


def save_flatquant_transform_state(root: nn.Module, path: str | Path, metadata: dict[str, Any] | None = None) -> dict[str, Any]:
    metadata = dict(metadata or {})
    modules = list(iter_transform_state_modules(root))
    for key, value in _runtime_transform_metadata(modules).items():
        if key in metadata and metadata[key] != value:
            raise ValueError(
                f"FlatQuant metadata/runtime mismatch for {key}: "
                f"metadata={metadata[key]!r} runtime={value!r}"
            )
        metadata[key] = value
    lwc, lac = _metadata_lwc_lac(metadata)
    entries = {}
    for name, module in modules:
        entries[name] = {
            key: value.detach().cpu()
            for key, value in module.state_dict().items()
            if _is_transform_state_key(key, lwc=lwc, lac=lac)
        }
        bad = [
            key for key, value in entries[name].items()
            if value.dtype.is_floating_point and not torch.isfinite(value).all()
        ]
        if bad:
            raise FloatingPointError(
                f"refusing to save non-finite FlatQuant state for {name}: {bad[:3]}"
            )
    metadata.setdefault("num_modules", len(entries))
    state = {
        "format": "flatquant_vla_llm_transform_state_v2",
        "metadata": metadata,
        "entries": entries,
        "num_modules": len(entries),
    }
    path = Path(path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)
    return {"path": str(path), "num_modules": len(entries)}


def load_flatquant_transform_state(
    root: nn.Module,
    path: str | Path,
    strict: bool = True,
    expected_model: str | None = None,
) -> dict[str, Any]:
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"FlatQuant transform state does not exist: {path}")
    try:
        state = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        state = torch.load(path, map_location="cpu")
    if not isinstance(state, dict):
        raise RuntimeError(f"FlatQuant transform state must be a dict, got {type(state)!r}")
    metadata = state.get("metadata", {})
    if not isinstance(metadata, dict):
        metadata = {}
    if expected_model is not None:
        actual = metadata.get("target_model_kind", metadata.get("model"))
        aliases = {"pi05": "pi05_paligemma_language_model", "groot_n17": "groot_qwen3_language_model"}
        expected = aliases.get(expected_model, expected_model)
        if actual not in {expected_model, expected}:
            raise RuntimeError(f"FlatQuant transform state model mismatch: got {actual!r}, expected {expected!r}")

    entries = state.get("entries", state)
    if not isinstance(entries, dict):
        raise RuntimeError(f"FlatQuant transform entries must be a dict, got {type(entries)!r}")

    lwc, lac = _metadata_lwc_lac(metadata)
    modules = dict(iter_transform_state_modules(root))
    config_errors = _validate_transform_config_metadata(metadata, modules)
    unexpected = sorted(str(name) for name in entries.keys() if name not in modules)
    loaded = 0
    missing = []
    incompatible = _validate_transform_entry_shapes(entries, modules, lwc=lwc, lac=lac)
    nonfinite = [
        row for row in incompatible
        if row.get("error") == "non-finite transform tensor"
    ]
    if nonfinite:
        raise RuntimeError(
            f"refusing to load non-finite FlatQuant transform state, first={nonfinite[:1]}"
        )
    if strict and config_errors:
        raise RuntimeError(f"FlatQuant transform config metadata mismatch: {config_errors[:3]}")
    if strict and incompatible:
        raise RuntimeError(f"incompatible FlatQuant transform dimensions, first={incompatible[:1]}")
    for name, module in modules.items():
        if name not in entries:
            missing.append(name)
            continue
        result = module.load_state_dict(entries[name], strict=False)
        missing_transform_keys = [key for key in result.missing_keys if _is_transform_state_key(key, lwc=lwc, lac=lac)]
        unexpected_transform_keys = [key for key in result.unexpected_keys if _is_transform_state_key(key, lwc=True, lac=True)]
        if missing_transform_keys or unexpected_transform_keys:
            incompatible.append({"module": name, "missing_transform_keys": missing_transform_keys, "unexpected_keys": unexpected_transform_keys})
        loaded += 1
    if strict and missing:
        raise RuntimeError(f"missing FlatQuant transform state for {len(missing)} modules, first={missing[:3]}")
    if strict and unexpected:
        raise RuntimeError(f"unexpected FlatQuant transform state for {len(unexpected)} modules, first={unexpected[:3]}")
    if strict and incompatible:
        raise RuntimeError(f"incompatible FlatQuant transform state, first={incompatible[:1]}")
    return {
        "path": str(path),
        "loaded_modules": loaded,
        "missing_modules": missing,
        "unexpected_modules": unexpected,
        "incompatible_modules": incompatible,
        "config_errors": config_errors,
        "metadata": metadata,
    }
