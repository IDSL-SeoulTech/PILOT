"""Fused adaRMS-norm + CWE-d + per-token A4 quantize (ONE Triton kernel) for the
pi0.5 gemma expert's qkv / gate-up input paths.

Reference pipeline per denoise step (per layer, per norm):
    PiGemmaRMSNorm:  normed = x * rsqrt(mean(x^2, fp32) + eps)
                     out    = (normed * (1 + scale) + shift).to(bf16)   [adaRMS]
    PILOT A4:      qx     = rint(clamp(out.fp32 * d / s)),  s = amax(|out*d|)/7

i.e. 2+ kernels and an extra activation round-trip before every grouped GEMM.
This module fuses the normalization, modulation, diagonal and quantization into a
single row-program kernel that emits BOTH the bf16 norm output (kept for any
non-GEMM consumer and as the sideband key) and the (int8, scale) pair the grouped
W4A4 GEMM consumes directly. The bf16 ROUNDING POINT matches the reference
exactly (v is rounded to bf16 BEFORE the d-multiply), so qx/a_s are bit-identical
to the unfused path.

The tiny modulation GEMM (``dense(cond)`` -> scale/shift/gate) and the gate stay
in PyTorch — only the per-token normalize+quantize work is fused.

Wiring: ``install_fused_norm_quant(expert)`` wraps each layer's
input_layernorm / post_attention_layernorm with FusedNormQuant bound to the
layer's GroupedW4A4 (qkv / ug). The kernel's bf16 output is registered in a
WeakTensorKeyDictionary -> the _GroupMember proxies detect it and skip their own
quantize pass (GroupedW4A4.forward_prequant).
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.weak import WeakTensorKeyDictionary

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

# sideband: bf16 norm-output tensor -> (qx int8 [M,K], a_scale fp32 [M])
PREQUANT: "WeakTensorKeyDictionary" = WeakTensorKeyDictionary()


@triton.jit
def _norm_quant_kernel(x_ptr, scale_ptr, shift_ptr, d_ptr, y_ptr, qx_ptr, ascale_ptr,
                       K, stride_xm, stride_xk, stride_ym,
                       EPS, CLIP_MAX, CLIP_MIN,
                       HAS_MOD: tl.constexpr, HAS_D: tl.constexpr,
                       BLOCK_K: tl.constexpr):
    """One program per token row (row-major [M, K] in, K <= BLOCK_K):
    fp32 RMS -> adaRMS modulation -> bf16 round (reference-exact) -> *d ->
    symmetric per-row A4 -> stores bf16 y, int8 qx, fp32 a_scale."""
    row = tl.program_id(0)
    rk = tl.arange(0, BLOCK_K)
    km = rk < K
    x = tl.load(x_ptr + row * stride_xm + rk * stride_xk, mask=km, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / K
    normed = x * (1.0 / tl.sqrt(var + EPS))
    if HAS_MOD:
        sc = tl.load(scale_ptr + rk, mask=km, other=0.0).to(tl.float32)
        sh = tl.load(shift_ptr + rk, mask=km, other=0.0).to(tl.float32)
        v = normed * (1.0 + sc) + sh
    else:
        sc = tl.load(scale_ptr + rk, mask=km, other=0.0).to(tl.float32)  # (1+weight) path
        v = normed * (1.0 + sc)
    v16 = v.to(tl.bfloat16)                      # reference rounds to bf16 HERE
    tl.store(y_ptr + row * stride_ym + rk, v16, mask=km)
    v = v16.to(tl.float32)
    if HAS_D:
        dv = tl.load(d_ptr + rk, mask=km, other=1.0).to(tl.bfloat16)
        v = (v * dv.to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    rmax = tl.max(tl.where(km, tl.maximum(v, 0.0), 0.0)) * CLIP_MAX
    rmin = tl.min(tl.where(km, tl.minimum(v, 0.0), 0.0)) * CLIP_MIN
    s = tl.maximum(rmax, -rmin) / 7.0
    s = tl.where(s == 0.0, 1.0, s).to(tl.bfloat16).to(tl.float32)
    ratio = (v / s).to(tl.bfloat16).to(tl.float32)
    q = tl.clamp(tl.extra.cuda.libdevice.rint(ratio), -8.0, 7.0).to(tl.int8)
    # INTERLEAVED qx layout (even k -> [0,K/2), odd -> [K/2,K)); see
    # _a4_quantize_kernel — the GEMM consumes this layout.
    jj = (rk >> 1) + (rk & 1) * (K // 2)
    tl.store(qx_ptr + row * K + jj, q, mask=km)
    tl.store(ascale_ptr + row, s)


def norm_quant_a4(x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor | None,
                  d: torch.Tensor | None, eps: float,
                  clip_max: float = 1.0, clip_min: float = 1.0):
    """Returns (y bf16 like x, qx int8 [M,K], a_scale fp32 [M]).
    scale = adaRMS per-channel scale (or the plain-norm ``weight``); shift=None
    selects the non-adaptive ``normed*(1+weight)`` path."""
    lead = x.shape[:-1]
    k = x.shape[-1]
    x2 = x.reshape(-1, k)
    m = x2.shape[0]
    y = torch.empty((m, k), device=x.device, dtype=torch.bfloat16)
    qx = torch.empty((m, k), device=x.device, dtype=torch.int8)
    a_s = torch.empty((m,), device=x.device, dtype=torch.float32)
    _norm_quant_kernel[(m,)](
        x2, scale.reshape(-1), (shift.reshape(-1) if shift is not None else scale.reshape(-1)),
        d if d is not None else a_s, y, qx, a_s,
        k, x2.stride(0), x2.stride(1), y.stride(0),
        float(eps), float(clip_max), float(clip_min),
        HAS_MOD=shift is not None, HAS_D=d is not None,
        BLOCK_K=triton.next_power_of_2(k), num_warps=8,
    )
    return y.reshape(*lead, k), qx, a_s


class FusedNormQuant(nn.Module):
    """PiGemma RMSNorm plus PILOT dynamic A4 sideband producer."""

    def __init__(self, norm: nn.Module, group):
        super().__init__()
        self.norm = norm
        self._group = [group]
        self.eps = float(norm.eps)
        self._native_buffer_cache = {}

    def _native_buffers(self, x: torch.Tensor):
        m = x.numel() // x.shape[-1]
        k = x.shape[-1]
        key = (m, k, x.device.index)
        got = self._native_buffer_cache.get(key)
        if got is None:
            got = (
                torch.empty((m, k), device=x.device, dtype=torch.bfloat16),
                torch.empty((m, k // 2), device=x.device, dtype=torch.uint8),
                torch.empty((m,), device=x.device, dtype=torch.float32),
            )
            self._native_buffer_cache[key] = got
        return got

    def forward(self, x: torch.Tensor, cond: torch.Tensor | None = None):
        norm = self.norm
        group = self._group[0]
        native = bool(group.use_native_w4a4 and x.dtype == torch.bfloat16)
        if cond is not None and norm.dense is not None:
            modulation = norm.dense(cond)
            if x.dim() == 3:
                modulation = modulation.unsqueeze(1)
            scale, shift, gate = modulation.chunk(3, dim=-1)
            assert (scale.shape[0] == 1 or scale.numel() == scale.shape[-1]), (
                "fused norm+quant assumes batch-1 (per-batch modulation)"
            )
            if native:
                from .fused_norm_packed import norm_quant_a4_packed

                y, qx, a_s = norm_quant_a4_packed(
                    x, scale.reshape(-1), shift.reshape(-1), group.d_vec,
                    self.eps, *group._clip(), buffers=self._native_buffers(x),
                )
            else:
                y, qx, a_s = norm_quant_a4(
                    x, scale.reshape(-1), shift.reshape(-1), group.d_vec,
                    self.eps, *group._clip(),
                )
            gate = gate.to(x.dtype)
        else:
            if native:
                from .fused_norm_packed import norm_quant_a4_packed

                y, qx, a_s = norm_quant_a4_packed(
                    x, norm.weight, None, group.d_vec, self.eps, *group._clip(),
                    buffers=self._native_buffers(x),
                )
            else:
                y, qx, a_s = norm_quant_a4(
                    x, norm.weight, None, group.d_vec, self.eps, *group._clip(),
                )
            gate = None
        # Native buffers retain object identity. Reset once per norm call so the
        # first group member recomputes; the remaining members reuse that result.
        group._cache = None
        group._cache_in = None
        PREQUANT[y] = (qx, a_s, "packed_s4") if native else (qx, a_s)
        return y.type_as(x), gate


def install_fused_norm_quant(expert: nn.Module) -> int:
    """Wrap input/post-attention norms with FusedNormQuant bound to the layer's
    grouped qkv / ug executor. Requires install/group_installed_w4a4 to have run
    (the groups hold the shared d). Returns the number of fused norms."""
    from .grouped_w4a4 import GroupedW4A4  # noqa: F401 (type reference)
    fused = 0
    for layer in expert.layers:
        pairs = [("input_layernorm", getattr(layer.self_attn, "_grouped_qkv", None)),
                 ("post_attention_layernorm", getattr(layer.mlp, "_grouped_ug", None))]
        for attr, group in pairs:
            norm = getattr(layer, attr, None)
            if norm is None or group is None or isinstance(norm, FusedNormQuant):
                continue
            if group.asym:
                continue  # the fused producer emits symmetric A4
            setattr(layer, attr, FusedNormQuant(norm, group))
            fused += 1
    return fused
