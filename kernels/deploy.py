"""Install the complete optimized W4A4 action-head deployment stacks."""
from __future__ import annotations

import gc

import torch
import torch.nn as nn


def _empty_like(tensor: torch.Tensor | None) -> torch.Tensor | None:
    if tensor is None:
        return None
    return torch.empty(0, dtype=tensor.dtype, device=tensor.device)


def prune_w4a4_backend_buffers(module: nn.Module) -> dict[str, int]:
    """Drop the unused packed-weight backend after executor selection.

    W4A4Linear and GroupedW4A4 initially retain both Triton's offset-binary
    W4 representation and CUTLASS' two's-complement W4 representation so one
    object can select its deployment backend. Deployment sets
    use_native_w4a4 before graph capture, so the inactive representation can be
    released without changing the selected forward path.

    Empty tensors are kept for packed weights because pi0.5 reads
    qweight.device through its Linear compatibility shim.
    """
    before = cuda_module_storage_bytes(module)
    native_modules = 0
    triton_modules = 0

    for child in module.modules():
        if not hasattr(child, "qweight") or not hasattr(child, "qweight_native"):
            continue
        if bool(getattr(child, "use_native_w4a4", False)):
            native_modules += 1
            child.qweight = _empty_like(child.qweight)
            if hasattr(child, "scales"):
                child.scales = None
            if hasattr(child, "bias"):
                child.bias = None
        else:
            triton_modules += 1
            child.qweight_native = _empty_like(child.qweight_native)
            if hasattr(child, "scales_native"):
                child.scales_native = None
            if hasattr(child, "bias_fp32"):
                child.bias_fp32 = None

    after = cuda_module_storage_bytes(module)
    return {
        "native_modules": native_modules,
        "triton_modules": triton_modules,
        "storage_before_bytes": before,
        "storage_after_bytes": after,
        "storage_released_bytes": before - after,
    }


def install_pi05_fast_w4a4(expert: nn.Module) -> dict[str, object]:
    """Install PILOT W4A4, shared-input groups, fused producers and native s4."""
    from .fused_norm_quant import install_fused_norm_quant
    from .grouped_w4a4 import group_installed_w4a4
    from .native_w4a4 import set_native_w4a4
    from .w4_linear import install_w4a4_kernels

    linears = install_w4a4_kernels(expert)
    groups = group_installed_w4a4(expert)
    fused_norms = install_fused_norm_quant(expert)
    native = set_native_w4a4(expert, True, strict=True)
    pruning = prune_w4a4_backend_buffers(expert)
    return {
        "linears": linears,
        "groups": groups,
        "fused_norms": fused_norms,
        "native_executors": native,
        "backend_pruning": pruning,
    }


def install_groot_fast_w4a4(dit: nn.Module) -> dict[str, object]:
    """Install PILOT W4A4, KV grouping, and DiT memoization."""
    from .grouped_w4a4 import group_installed_w4a4
    from .native_w4a4 import set_native_w4a4
    from .opt import clear_dit_memo, install_dit_memo
    from .w4_linear import install_w4a4_kernels

    linears = install_w4a4_kernels(dit)
    groups = group_installed_w4a4(dit)
    native = set_native_w4a4(dit, True, strict=True)
    pruning = prune_w4a4_backend_buffers(dit)
    memo = install_dit_memo(dit)
    clear_dit_memo(dit)
    return {
        "linears": linears,
        "groups": groups,
        "native_executors": native,
        "backend_pruning": pruning,
        "memo_kv": int(memo.get("memo_kv", 0)),
        "memo_adaln": int(memo.get("memo_adaln", 0)),
    }



def cuda_module_storage_bytes(module: nn.Module) -> int:
    """Bytes of unique CUDA storages owned by registered parameters and buffers."""
    seen: set[tuple[str, int]] = set()
    total = 0
    tensors = list(module.parameters(recurse=True)) + list(module.buffers(recurse=True))
    for tensor in tensors:
        if tensor is None or not tensor.is_cuda:
            continue
        storage = tensor.untyped_storage()
        key = (str(tensor.device), int(storage.data_ptr()))
        if key in seen:
            continue
        seen.add(key)
        total += int(storage.nbytes())
    return total


def cuda_memory_snapshot(module: nn.Module) -> dict[str, int]:
    """Persistent module storage plus process allocator state after cache cleanup."""
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "module_storage_bytes": cuda_module_storage_bytes(module),
        "process_allocated_bytes": int(torch.cuda.memory_allocated()),
        "process_reserved_bytes": int(torch.cuda.memory_reserved()),
    }
