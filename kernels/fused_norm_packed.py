"""Native packed-s4 sideband for pi0.5's fused RMSNorm + PILOT A4 path."""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _norm_quant_packed_kernel(
    x_ptr, scale_ptr, shift_ptr, d_ptr, y_ptr, packed_ptr, ascale_ptr,
    K, stride_xm, stride_xk, stride_ym,
    EPS, CLIP_MAX, CLIP_MIN,
    HAS_MOD: tl.constexpr, HAS_D: tl.constexpr,
    BLOCK_K: tl.constexpr, BLOCK_K2: tl.constexpr,
):
    row = tl.program_id(0)
    full_k = tl.arange(0, BLOCK_K)
    full_mask = full_k < K
    full_x = tl.load(
        x_ptr + row * stride_xm + full_k * stride_xk,
        mask=full_mask, other=0.0,
    ).to(tl.float32)
    var = tl.sum(full_x * full_x, axis=0) / K
    inv_rms = 1.0 / tl.sqrt(var + EPS)
    rk = tl.arange(0, BLOCK_K2)
    ke = 2 * rk
    ko = ke + 1
    me = ke < K
    mo = ko < K
    xe = tl.load(x_ptr + row * stride_xm + ke * stride_xk,
                 mask=me, other=0.0).to(tl.float32)
    xo = tl.load(x_ptr + row * stride_xm + ko * stride_xk,
                 mask=mo, other=0.0).to(tl.float32)
    ne = xe * inv_rms
    no = xo * inv_rms
    se = tl.load(scale_ptr + ke, mask=me, other=0.0).to(tl.float32)
    so = tl.load(scale_ptr + ko, mask=mo, other=0.0).to(tl.float32)
    if HAS_MOD:
        she = tl.load(shift_ptr + ke, mask=me, other=0.0).to(tl.float32)
        sho = tl.load(shift_ptr + ko, mask=mo, other=0.0).to(tl.float32)
        ve = ne * (1.0 + se) + she
        vo = no * (1.0 + so) + sho
    else:
        ve = ne * (1.0 + se)
        vo = no * (1.0 + so)
    ve16 = ve.to(tl.bfloat16)
    vo16 = vo.to(tl.bfloat16)
    tl.store(y_ptr + row * stride_ym + ke, ve16, mask=me)
    tl.store(y_ptr + row * stride_ym + ko, vo16, mask=mo)
    ve = ve16.to(tl.float32)
    vo = vo16.to(tl.float32)
    if HAS_D:
        de = tl.load(d_ptr + ke, mask=me, other=1.0).to(tl.bfloat16)
        do = tl.load(d_ptr + ko, mask=mo, other=1.0).to(tl.bfloat16)
        ve = (ve * de.to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        vo = (vo * do.to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    rmax = tl.maximum(
        tl.max(tl.where(me, tl.maximum(ve, 0.0), 0.0)),
        tl.max(tl.where(mo, tl.maximum(vo, 0.0), 0.0)),
    ) * CLIP_MAX
    rmin = tl.minimum(
        tl.min(tl.where(me, tl.minimum(ve, 0.0), 0.0)),
        tl.min(tl.where(mo, tl.minimum(vo, 0.0), 0.0)),
    ) * CLIP_MIN
    s = tl.maximum(rmax, -rmin) / 7.0
    s = tl.where(s == 0.0, 1.0, s).to(tl.bfloat16).to(tl.float32)
    qe = tl.clamp(
        tl.extra.cuda.libdevice.rint((ve / s).to(tl.bfloat16).to(tl.float32)),
        -8.0, 7.0,
    ).to(tl.int16)
    qo = tl.clamp(
        tl.extra.cuda.libdevice.rint((vo / s).to(tl.bfloat16).to(tl.float32)),
        -8.0, 7.0,
    ).to(tl.int16)
    byte = ((qe & 0xF) | ((qo & 0xF) << 4)).to(tl.uint8)
    tl.store(packed_ptr + row * (K // 2) + rk, byte, mask=me)
    tl.store(ascale_ptr + row, s)


def norm_quant_a4_packed(
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor | None,
    d: torch.Tensor | None,
    eps: float,
    clip_max: float = 1.0,
    clip_min: float = 1.0,
    buffers: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
):
    """Return BF16 norm output, packed signed-A4 values and dynamic row scales."""
    if x.dtype != torch.bfloat16 or x.shape[-1] % 2:
        raise ValueError("packed fused norm requires BF16 and an even channel count")
    lead = x.shape[:-1]
    k = x.shape[-1]
    x2 = x.reshape(-1, k)
    m = x2.shape[0]
    if buffers is None:
        y = torch.empty((m, k), device=x.device, dtype=torch.bfloat16)
        packed = torch.empty((m, k // 2), device=x.device, dtype=torch.uint8)
        a_s = torch.empty((m,), device=x.device, dtype=torch.float32)
    else:
        y, packed, a_s = buffers
    _norm_quant_packed_kernel[(m,)](
        x2, scale.reshape(-1), (shift.reshape(-1) if shift is not None else scale.reshape(-1)),
        d if d is not None else a_s, y, packed, a_s,
        k, x2.stride(0), x2.stride(1), y.stride(0),
        float(eps), float(clip_max), float(clip_min),
        HAS_MOD=shift is not None, HAS_D=d is not None,
        BLOCK_K=triton.next_power_of_2(k),
        BLOCK_K2=triton.next_power_of_2(k // 2), num_warps=8,
    )
    return y.reshape(*lead, k), packed, a_s
