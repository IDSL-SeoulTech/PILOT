"""Native SM86 INT4 backend for PILOT's dynamic per-token W4A4 linears.

PILOT's existing Triton producer computes the correct PILOT activation grid,
but carries A4 codes in int8 and therefore reaches an int8 tensor-core dot.  This
module keeps the same grid while packing two signed A4 codes per byte and dispatching
the already-vendored CUTLASS s4xs4->s32 GEMM with a fused scale/bias epilogue.
"""
from __future__ import annotations

import os
import shutil
import sys
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import torch
import triton
import triton.language as tl


_PRODUCTION_EXT: Any | None = None


def _local_cutlass_root() -> Path:
    root = Path(__file__).resolve().parent / "third_party" / "cutlass"
    marker = root / "include" / "cutlass" / "cutlass.h"
    if not marker.is_file():
        raise FileNotFoundError(
            f"PILOT-local CUTLASS headers are missing: expected {marker}"
        )
    return root


def _prepare_extension_build(build_dir: Path) -> None:
    build_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MAX_JOBS", "4")
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.6")
    if shutil.which("ninja") is None:
        raise RuntimeError("Ninja is required to compile the RTX 3090 extension. "
                           "Install Ninja and make sure ninja is on PATH.")



def production_gemm_extension() -> Any:
    """Fixed SM86 signed-INT4 kernels for the released pi0.5/GR00T paths."""
    global _PRODUCTION_EXT
    if _PRODUCTION_EXT is None:
        from torch.utils.cpp_extension import get_default_build_root, load

        ext_dir = Path(__file__).resolve().parent / "native_gemm_ext"
        cutlass = _local_cutlass_root()
        torch_tag = torch.__version__.split("+")[0].replace(".", "_")
        py_tag = f"py{sys.version_info.major}{sys.version_info.minor}"
        cache_root = Path(os.environ.get("TORCH_EXTENSIONS_DIR") or get_default_build_root()).expanduser()
        build_dir = (cache_root /
                     f"pilot_w4a4_gemm_{py_tag}_torch{torch_tag}")
        _prepare_extension_build(build_dir)
        _PRODUCTION_EXT = load(
            name="pilot_w4a4_gemm_ext",
            sources=[str(ext_dir / "w4a4_gemm.cpp"),
                     str(ext_dir / "w4a4_gemm_kernel.cu")],
            build_directory=str(build_dir),
            extra_include_paths=[str(cutlass / "include"),
                                 str(cutlass / "tools" / "util" / "include")],
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3", "-DCUTLASS_ENABLE_TENSOR_CORE_MMA=1",
                                "--expt-relaxed-constexpr"],
            verbose=False,
        )
    return _PRODUCTION_EXT



def pack_native_w4(q: torch.Tensor) -> torch.Tensor:
    """Pack signed [-8, 7] codes as two's-complement s4 for CUTLASS."""
    if q.dim() != 2 or q.shape[1] % 2:
        raise ValueError(f"native W4 packing requires even [N,K], got {tuple(q.shape)}")
    qu = torch.bitwise_and(q.to(torch.int16), 0xF).to(torch.uint8)
    return (qu[:, 0::2] | (qu[:, 1::2] << 4)).contiguous()


@triton.jit
def _a4_quantize_packed_kernel(
    x_ptr,
    d_ptr,
    scale_ptr,
    packed_ptr,
    M,
    K,
    stride_xm,
    stride_xk,
    CLIP_MAX,
    CLIP_MIN,
    HAS_D: tl.constexpr,
    MATCH_BF16: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_K2: tl.constexpr,
):
    row = tl.program_id(0)
    rmax = -1.0e30
    rmin = 1.0e30
    for k0 in range(0, K, BLOCK_K):
        kk = k0 + tl.arange(0, BLOCK_K)
        mask = kk < K
        value = tl.load(
            x_ptr + row * stride_xm + kk * stride_xk,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        if HAS_D:
            d = tl.load(d_ptr + kk, mask=mask, other=1.0).to(tl.float32)
            if MATCH_BF16:
                d = d.to(tl.bfloat16).to(tl.float32)
                value = (value * d).to(tl.bfloat16).to(tl.float32)
            else:
                value *= d
        rmax = tl.maximum(rmax, tl.max(value, axis=0))
        rmin = tl.minimum(rmin, tl.min(value, axis=0))

    rmax = tl.maximum(rmax, 0.0) * CLIP_MAX
    rmin = tl.minimum(rmin, 0.0) * CLIP_MIN
    scale = tl.maximum(rmax, -rmin) / 7.0
    scale = tl.where(scale == 0.0, 1.0, scale)
    if MATCH_BF16:
        scale = scale.to(tl.bfloat16).to(tl.float32)
    tl.store(scale_ptr + row, scale)

    inv_scale = 1.0 / scale
    for p0 in range(0, K // 2, BLOCK_K2):
        pk = p0 + tl.arange(0, BLOCK_K2)
        mask = pk < K // 2
        k_even = 2 * pk
        k_odd = k_even + 1
        even = tl.load(
            x_ptr + row * stride_xm + k_even * stride_xk,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        odd = tl.load(
            x_ptr + row * stride_xm + k_odd * stride_xk,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        if HAS_D:
            de = tl.load(d_ptr + k_even, mask=mask, other=1.0).to(tl.float32)
            do = tl.load(d_ptr + k_odd, mask=mask, other=1.0).to(tl.float32)
            if MATCH_BF16:
                de = de.to(tl.bfloat16).to(tl.float32)
                do = do.to(tl.bfloat16).to(tl.float32)
                even = (even * de).to(tl.bfloat16).to(tl.float32)
                odd = (odd * do).to(tl.bfloat16).to(tl.float32)
            else:
                even *= de
                odd *= do
        qe = even * inv_scale
        qo = odd * inv_scale
        if MATCH_BF16:
            qe = qe.to(tl.bfloat16).to(tl.float32)
            qo = qo.to(tl.bfloat16).to(tl.float32)
        qe_i = qe.to(tl.int32)
        qo_i = qo.to(tl.int32)
        qe_frac = tl.abs(qe - qe_i.to(tl.float32))
        qo_frac = tl.abs(qo - qo_i.to(tl.float32))
        qe_step = tl.where(qe >= 0.0, 1, -1)
        qo_step = tl.where(qo >= 0.0, 1, -1)
        qe_round = (qe_frac > 0.5) | ((qe_frac == 0.5) & ((qe_i & 1) != 0))
        qo_round = (qo_frac > 0.5) | ((qo_frac == 0.5) & ((qo_i & 1) != 0))
        qe_i = tl.where(qe_round, qe_i + qe_step, qe_i)
        qo_i = tl.where(qo_round, qo_i + qo_step, qo_i)
        qe = tl.maximum(tl.minimum(qe_i, 7), -8).to(tl.int16)
        qo = tl.maximum(tl.minimum(qo_i, 7), -8).to(tl.int16)
        byte = ((qe & 0xF) | ((qo & 0xF) << 4)).to(tl.uint8)
        tl.store(packed_ptr + row * (K // 2) + pk, byte, mask=mask)


@triton.jit
def _pack_interleaved_a4_kernel(qx_ptr, packed_ptr, M, K, BLOCK_K2: tl.constexpr):
    row = tl.program_id(0)
    block = tl.program_id(1)
    pk = block * BLOCK_K2 + tl.arange(0, BLOCK_K2)
    k2 = K // 2
    mask = pk < k2
    qe = tl.load(qx_ptr + row * K + pk, mask=mask, other=0).to(tl.int16)
    qo = tl.load(qx_ptr + row * K + k2 + pk, mask=mask, other=0).to(tl.int16)
    byte = ((qe & 0xF) | ((qo & 0xF) << 4)).to(tl.uint8)
    tl.store(packed_ptr + row * k2 + pk, byte, mask=mask)



def _buffers(owner: Any, m: int, k: int, n: int, dtype: torch.dtype, device: torch.device):
    cache = getattr(owner, "_native_buffer_cache", None)
    if cache is None:
        cache = {}
        owner._native_buffer_cache = cache
    key = (m, k, n, dtype, device.index)
    got = cache.get(key)
    if got is None:
        got = (
            torch.empty((m, k // 2), device=device, dtype=torch.uint8),
            torch.empty((m,), device=device, dtype=torch.float32),
            torch.empty((m, n), device=device, dtype=dtype),
        )
        cache[key] = got
    return got


class ProductionGemm(str, Enum):
    """Named W4A4 kernels shipped for the two supported action heads."""

    PI05_ATTN_QKV = "pi05_attn_qkv"
    PI05_MLP_GATE_UP = "pi05_mlp_gate_up"
    PI05_ATTN_OUT = "pi05_attn_out"
    PI05_MLP_DOWN = "pi05_mlp_down"
    GROOT_ATTN_Q_OR_OUT = "groot_attn_q_or_out"
    GROOT_SELF_ATTN_KV = "groot_self_attn_kv"
    GROOT_CROSS_ATTN_KV = "groot_cross_attn_kv"
    GROOT_MLP_GATE_UP = "groot_mlp_gate_up"
    GROOT_MLP_DOWN = "groot_mlp_down"


@dataclass(frozen=True)
class ProductionKernel:
    gemm: ProductionGemm
    a4_warps: int = 4


_PRODUCTION_KERNELS = {
    # pi0.5 action expert: 50 action tokens plus the timestep token.
    (51, 2560, 1024): ProductionKernel(ProductionGemm.PI05_ATTN_QKV, 2),
    (51, 8192, 1024): ProductionKernel(ProductionGemm.PI05_MLP_GATE_UP, 8),
    (51, 1024, 2048): ProductionKernel(ProductionGemm.PI05_ATTN_OUT, 8),
    (51, 1024, 4096): ProductionKernel(ProductionGemm.PI05_MLP_DOWN),
    # GR00T N1.7 DiT: 16 action tokens plus the state token.
    (17, 1536, 1536): ProductionKernel(ProductionGemm.GROOT_ATTN_Q_OR_OUT),
    (17, 3072, 1536): ProductionKernel(ProductionGemm.GROOT_SELF_ATTN_KV),
    (17, 3072, 2048): ProductionKernel(ProductionGemm.GROOT_CROSS_ATTN_KV),
    (17, 6144, 1536): ProductionKernel(ProductionGemm.GROOT_MLP_GATE_UP),
    (17, 1536, 6144): ProductionKernel(ProductionGemm.GROOT_MLP_DOWN),
}


def production_kernel(m: int, n: int, k: int) -> ProductionKernel | None:
    return _PRODUCTION_KERNELS.get((m, n, k))


_PRODUCTION_NK = frozenset((n, k) for _m, n, k in _PRODUCTION_KERNELS)


def supports_production_linear(module: torch.nn.Module) -> bool:
    """Return whether a packed linear belongs to a released action shape."""
    qweight = getattr(module, "qweight_native", None)
    if not torch.is_tensor(qweight) or qweight.ndim != 2:
        return False
    return (int(qweight.shape[0]), int(qweight.shape[1]) * 2) in _PRODUCTION_NK


def production_a4_warps(m: int, n: int, k: int) -> int:
    spec = production_kernel(m, n, k)
    if spec is None:
        raise ValueError(f"unsupported production W4A4 shape: M={m}, N={n}, K={k}")
    return spec.a4_warps


def native_gemm_prequant(
    owner: Any,
    packed_activation: torch.Tensor,
    activation_scale: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    m = int(packed_activation.shape[0])
    k = int(packed_activation.shape[1]) * 2
    n = int(owner.qweight_native.shape[0])
    _, _, out = _buffers(owner, m, k, n, out_dtype, packed_activation.device)
    bias = owner.bias_fp32 if owner.bias_fp32 is not None else owner.native_empty_bias
    spec = production_kernel(m, n, k)
    if spec is not None and out_dtype == torch.bfloat16:
        kernel = getattr(production_gemm_extension(), spec.gemm.value)
        return kernel(
            packed_activation, owner.qweight_native, owner.scales_native,
            activation_scale, bias, out, k
        )
    raise ValueError(f"unsupported production W4A4 dispatch: M={m}, N={n}, K={k}, dtype={out_dtype}")


def _linear_output_dtype(x: torch.Tensor) -> torch.dtype:
    """Match ``F.linear`` output dtype under CUDA autocast.

    Dynamic A4 statistics must still be computed from the incoming tensor.  Only
    the GEMM epilogue dtype follows autocast, as a regular PyTorch linear does.
    """
    if x.is_cuda and torch.is_autocast_enabled():
        get_dtype = getattr(torch, "get_autocast_dtype", None)
        return get_dtype("cuda") if get_dtype is not None else torch.get_autocast_gpu_dtype()
    return x.dtype


def native_linear(owner: Any, x: torch.Tensor, clip_max: float, clip_min: float) -> torch.Tensor:
    lead = x.shape[:-1]
    x2 = x.reshape(-1, x.shape[-1]).contiguous()
    m, k = x2.shape
    n = int(owner.qweight_native.shape[0])
    out_dtype = _linear_output_dtype(x)
    packed, scale, _ = _buffers(owner, m, k, n, out_dtype, x.device)
    _a4_quantize_packed_kernel[(m,)](
        x2,
        owner.d_vec if owner.d_vec is not None else scale,
        scale,
        packed,
        m,
        k,
        x2.stride(0),
        x2.stride(1),
        float(clip_max),
        float(clip_min),
        HAS_D=owner.d_vec is not None,
        MATCH_BF16=x.dtype == torch.bfloat16,
        BLOCK_K=1024,
        BLOCK_K2=512,
        num_warps=production_a4_warps(m, n, k),
    )
    out = native_gemm_prequant(owner, packed, scale, out_dtype)
    return out.reshape(*lead, n)



def native_from_interleaved(
    owner: Any,
    qx: torch.Tensor,
    activation_scale: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    if qx.dtype != torch.int8 or not qx.is_contiguous():
        raise ValueError("interleaved A4 sideband must be contiguous int8")
    m, k = qx.shape
    n = int(owner.qweight_native.shape[0])
    packed, _, _ = _buffers(owner, m, k, n, out_dtype, qx.device)
    _pack_interleaved_a4_kernel[(m, triton.cdiv(k // 2, 512))](
        qx, packed, m, k, BLOCK_K2=512, num_warps=4
    )
    return native_gemm_prequant(owner, packed, activation_scale, out_dtype)


def set_native_w4a4(
    module: torch.nn.Module,
    enabled: bool = True,
    *,
    strict: bool = False,
) -> int:
    """Enable native execution only for released symmetric action-head shapes."""
    candidates = []
    unsupported = []
    for name, child in module.named_modules():
        if not hasattr(child, "qweight_native"):
            continue
        symmetric = not bool(getattr(child, "asym_act", getattr(child, "asym", False)))
        supported = symmetric and supports_production_linear(child)
        candidates.append((child, supported))
        if enabled and not supported:
            qweight = child.qweight_native
            unsupported.append(
                (name, int(qweight.shape[0]), int(qweight.shape[1]) * 2)
            )
    if strict and unsupported:
        preview = ", ".join(
            f"{name or '<root>'}[N={n},K={k}]" for name, n, k in unsupported[:5]
        )
        raise RuntimeError(f"unsupported production action shape(s): {preview}")

    count = 0
    for child, supported in candidates:
        child.use_native_w4a4 = bool(enabled and supported)
        count += int(child.use_native_w4a4)
    if count:
        production_gemm_extension()  # compile before graph capture
    return count
