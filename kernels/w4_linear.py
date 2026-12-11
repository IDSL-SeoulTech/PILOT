"""Signed-W4A4 execution for folded PILOT action-head linears.

Weights use per-output-channel INT4 and activations use dynamic per-token INT4.
The runtime channel diagonal is fused into activation quantization.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rint_rne(x):
    """PTX round-to-nearest-even, compatible with Triton 2.2+."""
    return tl.inline_asm_elementwise(
        "cvt.rni.s32.f32 $0, $1;",
        "=r,f",
        [x],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    ).to(tl.float32)


# ---------------------------------------------------------------------------
# packing
# ---------------------------------------------------------------------------
@torch.no_grad()
def pack_w4(
    weight: torch.Tensor,
    scale: torch.Tensor | None = None,
    *,
    return_q: bool = True,
):
    """Recover the INT4 grid from an RTN-folded weight and pack it.

    weight: [N, K] (bf16/fp32) lying on a per-row symmetric 4-bit grid.
    scale: [N] optional; when omitted, infer max-abs / 7 per row.
    Returns packed uint8 [N, K//2], fp32 scale [N], and optional int8 q_check.
    """
    assert weight.dim() == 2
    n, k = weight.shape
    assert k % 2 == 0, "K must be even for nibble packing"
    supplied_scale = (
        scale.detach().float().clamp_min(1e-12) if scale is not None else None
    )
    packed = torch.empty((n, k // 2), dtype=torch.uint8, device=weight.device)
    q_check = (
        torch.empty((n, k), dtype=torch.int8, device=weight.device)
        if return_q
        else None
    )
    scale_out = (
        supplied_scale
        if supplied_scale is not None
        else torch.empty(n, dtype=torch.float32, device=weight.device)
    )
    worst = 0.0
    for start in range(0, n, 32):
        w = weight[start : start + 32].detach().float()
        if supplied_scale is None:
            s = (w.abs().amax(dim=1) / 7.0).clamp_min(1e-12)
        else:
            s = supplied_scale[start : start + 32]
        q = torch.round(w / s[:, None]).clamp(-8, 7)
        recon = q * s[:, None]
        row_err = (recon - w).abs().amax(dim=1)
        row_ref = w.abs().amax(dim=1).clamp_min(1e-12)
        worst = max(worst, (row_err / row_ref).max().item())
        qu = (q.to(torch.int16) + 8).to(torch.uint8)
        end = start + w.shape[0]
        packed[start:end].copy_(
            (qu[:, 0::2] | (qu[:, 1::2] << 4)).contiguous()
        )
        if supplied_scale is None:
            scale_out[start:end].copy_(s)
        if q_check is not None:
            q_check[start:end].copy_(q.to(torch.int8))
    if worst > 1e-2:
        raise ValueError(
            f"weight is not on the expected INT4 grid (worst row rel err {worst:.3e})"
        )
    return packed, scale_out.contiguous(), q_check


@torch.no_grad()
def pack_w4_from_raw(weight: torch.Tensor, scale: torch.Tensor):
    """Quantize and pack raw weights with the source tensor's rounding dtype."""
    assert weight.dim() == 2
    n, k = weight.shape
    assert k % 2 == 0, "K must be even for nibble packing"
    scale_native = scale.detach().to(device=weight.device, dtype=weight.dtype)
    packed = torch.empty((n, k // 2), dtype=torch.uint8, device=weight.device)
    for start in range(0, n, 32):
        end = min(start + 32, n)
        q = torch.round(
            weight[start:end] / scale_native[start:end, None]
        ).clamp(-8, 7)
        qu = (q.to(torch.int16) + 8).to(torch.uint8)
        packed[start:end].copy_(qu[:, 0::2] | (qu[:, 1::2] << 4))
    return packed, scale_native.float().contiguous()


# ---------------------------------------------------------------------------
# kernel
# ---------------------------------------------------------------------------
# Fixed tiles for the two released action-token layouts.
_PRODUCTION_TRITON_TILES = {
    51: (128, 64),  # pi0.5
    17: (64, 64),   # GR00T N1.7
}


def _production_triton_tile(m: int) -> tuple[int, int]:
    try:
        return _PRODUCTION_TRITON_TILES[int(m)]
    except KeyError as exc:
        raise ValueError(f"unsupported action-token count {m}; expected 51 (pi0.5) or 17 (GR00T)") from exc


# REAL W4A4 path: per-token A4 activations (int8-carried) x INT4 weights, integer
# tensor-core accumulation. Numerically equivalent to the fake-quant accuracy path
# (same grids, integer accumulate is exact) — this is the deployed execution form.
# ---------------------------------------------------------------------------
@torch.no_grad()
def a4_row_scales(x: torch.Tensor, d: torch.Tensor | None,
                  clip_max: float = 1.0, clip_min: float = 1.0) -> torch.Tensor:
    """Per-token symmetric A4 scale, mirroring ActivationQuantizer.get_scale_zero:
    xmax/xmin over channels (of x*d), sigmoid-clip fractions applied, sym-merged, /7."""
    x2 = x.reshape(-1, x.shape[-1]).float()
    if d is not None:
        x2 = x2 * d.float()[None, :]
    xmax = x2.amax(1).clamp_min(0.0) * float(clip_max)
    xmin = x2.amin(1).clamp_max(0.0) * float(clip_min)
    s = torch.maximum(xmax, -xmin) / 7.0
    return torch.where(s == 0, torch.ones_like(s), s)



@triton.jit
def _a4_quantize_kernel(x_ptr, d_ptr, out_ptr, zero_ptr, qx_ptr, M, K, stride_xm, stride_xk,
                        CLIP_MAX, CLIP_MIN, HAS_D: tl.constexpr, ASYM: tl.constexpr,
                        MATCH_BF16: tl.constexpr, BLOCK_K: tl.constexpr):
    """One program per token row: compute the A4 scale AND write the int8-quantized row.
    Pre-quantizing x here means the GEMM reads int8 directly — without this, every
    N-block/split-K CTA would re-load and re-quantize the same x rows."""
    row = tl.program_id(0)
    rmax = -1e30
    rmin = 1e30
    for k0 in range(0, K, BLOCK_K):
        kk = k0 + tl.arange(0, BLOCK_K)
        km = kk < K
        v = tl.load(x_ptr + row * stride_xm + kk * stride_xk, mask=km, other=0.0).to(tl.float32)
        if HAS_D:
            dv = tl.load(d_ptr + kk, mask=km, other=1.0).to(tl.float32)
            if MATCH_BF16:
                dv = dv.to(tl.bfloat16).to(tl.float32)
                v = (v * dv).to(tl.bfloat16).to(tl.float32)
            else:
                v = v * dv
        rmax = tl.maximum(rmax, tl.max(v, axis=0))
        rmin = tl.minimum(rmin, tl.min(v, axis=0))
    rmax = tl.maximum(rmax, 0.0) * CLIP_MAX
    rmin = tl.minimum(rmin, 0.0) * CLIP_MIN
    if ASYM:
        # asymmetric ActivationQuantizer: scale=(xmax-xmin)/15, zero=round(-xmin/scale);
        # ints stored shifted by -8 so the int8 dot keeps the symmetric range.
        both0 = (rmin == 0.0) & (rmax == 0.0)
        rmin = tl.where(both0, -1.0, rmin)
        rmax = tl.where(both0, 1.0, rmax)
        s = (rmax - rmin) / 15.0
        if MATCH_BF16:
            s = s.to(tl.bfloat16).to(tl.float32)
            zarg = (-rmin / s).to(tl.bfloat16).to(tl.float32)
        else:
            zarg = -rmin / s
        z = _rint_rne(zarg)
        tl.store(out_ptr + row, s)
        tl.store(zero_ptr + row, z - 8.0)
    else:
        s = tl.maximum(rmax, -rmin) / 7.0
        s = tl.where(s == 0.0, 1.0, s)
        if MATCH_BF16:
            s = s.to(tl.bfloat16).to(tl.float32)
        tl.store(out_ptr + row, s)
        tl.store(zero_ptr + row, 0.0)
    inv = 1.0 / s
    zq8 = tl.load(zero_ptr + row) + 8.0
    for k0 in range(0, K, BLOCK_K):
        kk = k0 + tl.arange(0, BLOCK_K)
        km = kk < K
        v = tl.load(x_ptr + row * stride_xm + kk * stride_xk, mask=km, other=0.0).to(tl.float32)
        if HAS_D:
            dv = tl.load(d_ptr + kk, mask=km, other=1.0).to(tl.float32)
            if MATCH_BF16:
                dv = dv.to(tl.bfloat16).to(tl.float32)
                v = (v * dv).to(tl.bfloat16).to(tl.float32)
            else:
                v = v * dv
        ratio = v * inv
        if MATCH_BF16:
            ratio = ratio.to(tl.bfloat16).to(tl.float32)
        if ASYM:
            q = _rint_rne(ratio) + zq8
            q = (tl.maximum(tl.minimum(q, 15.0), 0.0) - 8.0).to(tl.int8)
        else:
            q = _rint_rne(ratio)
            q = tl.maximum(tl.minimum(q, 7.0), -8.0).to(tl.int8)
        # INTERLEAVED qx layout: even k -> [0, K/2), odd k -> [K/2, K). The GEMM's
        # dual (lo/hi-nibble) activation tiles then load CONTIGUOUS kp runs instead
        # of stride-2 bytes (contiguous packed loads).
        jj = (kk >> 1) + (kk & 1) * (K // 2)
        tl.store(qx_ptr + row * K + jj, q, mask=km)


@triton.jit
def _w4a4_kernel(
    x_ptr, qw_ptr, buf_ptr,
    M, N, K, SPLIT_K,
    stride_xm,                               # int8 x is wrapper-allocated CONTIGUOUS (k-stride 1)
    stride_qn, stride_qk,
    stride_bs, stride_bm, stride_bn,        # buf [SPLIT_K, M, N] int32 partials
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K2: tl.constexpr,
):
    """Deterministic split-K W4A4 GEMM: int8(A4-valued) x int8(W4) -> int32 partials,
    one slice per pid_k (no atomics, no buffer zeroing). Epilogue sums slices and
    applies (a_scale x w_scale) + bias.

    The weight tile is loaded PRE-TRANSPOSED ([BK2, BN] indexing) so tl.dot needs
    no tl.trans — the in-kernel transpose forced a shared-memory layout shuffle
    every iteration and cost ~1.5-2x kernel time at the deployed shapes."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_k = tl.program_id(2)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk2 = tl.arange(0, BLOCK_K2)
    K2 = K // 2

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
    for k0 in range(pid_k * BLOCK_K2, K2, BLOCK_K2 * SPLIT_K):
        kp = k0 + rk2
        kmask = kp < K2
        xm = (rm[:, None] < M) & kmask[None, :]
        # INTERLEAVED qx: even-k at [0,K2), odd-k at [K2,K) -> both tiles are
        # contiguous kp runs (vectorizable), not stride-2 byte gathers
        qe = tl.load(x_ptr + rm[:, None] * stride_xm + kp[None, :],
                     mask=xm, other=0)                       # pre-quantized int8
        qo = tl.load(x_ptr + rm[:, None] * stride_xm + (K2 + kp)[None, :],
                     mask=xm, other=0)
        wm = kmask[:, None] & (rn[None, :] < N)
        pb = tl.load(qw_ptr + rn[None, :] * stride_qn + kp[:, None] * stride_qk,
                     mask=wm, other=136)                     # [BK2, BN]
        lo = ((pb & 0xF).to(tl.int8) - 8).to(tl.int8)
        hi = ((pb >> 4).to(tl.int8) - 8).to(tl.int8)
        acc += tl.dot(qe, lo)
        acc += tl.dot(qo, hi)

    bm = (rm[:, None] < M) & (rn[None, :] < N)
    tl.store(buf_ptr + pid_k * stride_bs + rm[:, None] * stride_bm + rn[None, :] * stride_bn,
             acc, mask=bm)


@triton.jit
def _w4a4_epilogue(buf_ptr, ascale_ptr, azero_ptr, wscale_ptr, wsum_ptr, bias_ptr, y_ptr,
                   M, N, SPLIT_K,
                   stride_bs, stride_bm, stride_bn, stride_ym, stride_yn,
                   HAS_BIAS: tl.constexpr, ASYM: tl.constexpr, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    pn = tl.program_id(1)
    rn = pn * BLOCK_N + tl.arange(0, BLOCK_N)
    nm = rn < N
    acc = tl.zeros((BLOCK_N,), dtype=tl.int32)
    for sk in range(SPLIT_K):
        acc += tl.load(buf_ptr + sk * stride_bs + row * stride_bm + rn * stride_bn,
                       mask=nm, other=0)
    a_s = tl.load(ascale_ptr + row)
    w_s = tl.load(wscale_ptr + rn, mask=nm, other=1.0)
    out = acc.to(tl.float32)
    if ASYM:
        # remove the per-token zero-point via precomputed weight row sums:
        # sum_k (qx - z) qw = sum_k qx*qw - z * rowsum(qw)
        z = tl.load(azero_ptr + row)
        ws = tl.load(wsum_ptr + rn, mask=nm, other=0.0)
        out = out - z * ws
    out = out * a_s * w_s
    if HAS_BIAS:
        out += tl.load(bias_ptr + rn, mask=nm, other=0.0).to(tl.float32)
    tl.store(y_ptr + row * stride_ym + rn * stride_yn, out.to(y_ptr.dtype.element_ty), mask=nm)


def w4a4_gemm_prequant(qx: torch.Tensor, a_s: torch.Tensor, packed: torch.Tensor,
                       scale: torch.Tensor, bias: torch.Tensor | None = None,
                       a_z: torch.Tensor | None = None,
                       wrow_sum: torch.Tensor | None = None,
                       out_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """INT4-weight GEMM + epilogue on an ALREADY-quantized activation (int8 qx,
    per-row scale a_s) — the entry point for fused producer kernels (norm+quant) that emit int8 directly."""
    assert qx.is_contiguous() and qx.dtype == torch.int8
    m, k = qx.shape
    n = packed.shape[0]
    asym = a_z is not None
    block_m = 16 if m <= 16 else (32 if m <= 32 else 64)
    y = torch.empty((m, n), device=qx.device, dtype=out_dtype)

    # Fixed split-K schedule used by both released action heads.
    block_n, block_k2 = _production_triton_tile(m)
    split = max(1, min(8, k // 512))
    buf = torch.empty((split, m, n), device=qx.device, dtype=torch.int32)
    grid = (triton.cdiv(m, block_m), triton.cdiv(n, block_n), split)

    _w4a4_kernel[grid](
        qx, packed, buf, m, n, k, split,
        qx.stride(0),
        packed.stride(0), packed.stride(1),
        buf.stride(0), buf.stride(1), buf.stride(2),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K2=block_k2,
        num_warps=4,
        num_stages=3,
    )
    _w4a4_epilogue[(m, triton.cdiv(n, 512))](
        buf, a_s, a_z if a_z is not None else a_s, scale,
        wrow_sum if wrow_sum is not None else scale,
        bias if bias is not None else a_s, y,
        m, n, split,
        buf.stride(0), buf.stride(1), buf.stride(2), y.stride(0), y.stride(1),
        HAS_BIAS=bias is not None, ASYM=asym, BLOCK_N=512)
    return y


def w4a4_linear(x: torch.Tensor, packed: torch.Tensor, scale: torch.Tensor,
                d: torch.Tensor | None = None, bias: torch.Tensor | None = None,
                clip_max: float = 1.0, clip_min: float = 1.0,
                asym: bool = False, wrow_sum: torch.Tensor | None = None) -> torch.Tensor:
    """Real W4A4 GEMM. asym=True mirrors the asymmetric ActivationQuantizer exactly:
    per-token scale s=(xmax-xmin)/15, zero z=round(-xmin/s); the integer product with
    the zero-point removed via the precomputed weight row sums:
        y[m,n] = ( sum_k qx*qw  -  z[m] * wrow_sum[n] ) * s[m] * w_s[n]  (+ bias)
    """
    orig_shape = x.shape
    x2 = x.reshape(-1, orig_shape[-1]).contiguous()
    m, k = x2.shape

    a_s = torch.empty(m, device=x.device, dtype=torch.float32)
    a_z = torch.empty(m, device=x.device, dtype=torch.float32)
    qx = torch.empty((m, k), device=x.device, dtype=torch.int8)
    _a4_quantize_kernel[(m,)](x2, d if d is not None else a_s, a_s, a_z, qx, m, k,
                              x2.stride(0), x2.stride(1), float(clip_max), float(clip_min),
                              HAS_D=d is not None, ASYM=asym,
                              MATCH_BF16=x.dtype == torch.bfloat16, BLOCK_K=1024)
    y = w4a4_gemm_prequant(qx, a_s, packed, scale, bias,
                           a_z=a_z if asym else None, wrow_sum=wrow_sum,
                           out_dtype=x.dtype)
    return y.reshape(*orig_shape[:-1], packed.shape[0])


class W4A4Linear(nn.Module):
    """Real W4A4 execution of a folded PILOTLinear."""

    def __init__(self, folded_linear: nn.Linear, d: torch.Tensor | None,
                 clip_max: torch.Tensor | None = None,
                 clip_min: torch.Tensor | None = None,
                 asym_act: bool = False,
                 pre_hadamard: bool = False):
        super().__init__()
        packed, s, q = pack_w4(folded_linear.weight.data)
        from .native_w4a4 import pack_native_w4

        self.asym_act = bool(asym_act)
        self.pre_hadamard = bool(pre_hadamard)
        self.register_buffer("qweight", packed)
        self.register_buffer("qweight_native", pack_native_w4(q))
        self.register_buffer("scales", s)
        qf = q.float()
        wf = folded_linear.weight.detach().float()
        denom = qf.square().sum(dim=1)
        native_s = (qf * wf).sum(dim=1) / denom.clamp_min(1.0)
        native_s = torch.where(denom > 0, native_s, s)
        self.register_buffer("scales_native", native_s.contiguous())
        self.register_buffer(
            "_weight_dtype_sentinel",
            torch.empty((), dtype=folded_linear.weight.dtype, device=folded_linear.weight.device),
            persistent=False,
        )
        # weight row sums (shifted-domain q' in [-8,7]) for asym zero-point removal
        self.register_buffer("wrow_sum", q.float().sum(dim=1).contiguous() if asym_act else None)
        self.register_buffer("d_vec", d.detach().float().contiguous() if d is not None else None)
        self.register_buffer("bias", folded_linear.bias.detach().clone()
                             if folded_linear.bias is not None else None)
        self.register_buffer("bias_fp32", folded_linear.bias.detach().float().contiguous()
                             if folded_linear.bias is not None else None)
        self.register_buffer("native_empty_bias",
                             torch.empty(0, device=folded_linear.weight.device,
                                         dtype=torch.float32), persistent=False)
        # Fixed range fractions are host scalars, avoiding device synchronization.
        self.clip_max = float(clip_max.reshape(-1)[0]) if clip_max is not None else 1.0
        self.clip_min = float(clip_min.reshape(-1)[0]) if clip_min is not None else 1.0
        self.use_native_w4a4 = False
        self._native_buffer_cache = {}
        self.in_features = folded_linear.weight.shape[1]
        self.out_features = folded_linear.weight.shape[0]

    @property
    def weight(self) -> torch.Tensor:
        return self._weight_dtype_sentinel

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pre_hadamard:
            from pilot.hadamard import right_hadamard_transform

            x = right_hadamard_transform(x)
        cm, cn = self.clip_max, self.clip_min
        if self.use_native_w4a4:
            from .native_w4a4 import native_linear

            return native_linear(self, x, cm, cn)
        return w4a4_linear(x, self.qweight, self.scales, self.d_vec, self.bias, cm, cn,
                           asym=self.asym_act, wrow_sum=self.wrow_sum)


def install_w4a4_kernels(module: nn.Module) -> int:
    """Replace folded PILOTLinears with real packed-weight W4A4 modules."""
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from pilot.quant_linear import PILOTLinear

    replaced = 0
    for parent in list(module.modules()):
        for name, child in list(parent.named_children()):
            if isinstance(child, PILOTLinear):
                if not child._folded:
                    raise RuntimeError("install_w4a4_kernels requires a folded module")
                d = child.diag.d().detach()
                w4 = W4A4Linear(
                    child.linear, d, None, None,
                    asym_act=bool(child.config.a_asym),
                    pre_hadamard=bool(child.pre_hadamard),
                ).to(child.linear.weight.device)
                setattr(parent, name, w4)
                replaced += 1
    return replaced

