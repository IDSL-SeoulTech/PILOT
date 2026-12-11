"""Self-contained normalized Hadamard transforms used by released PILOT roles.

The implementation supports power-of-two widths and the order-12 Kronecker
family required by GR00T N1.7's 6144-wide FF2 input. No external repository is
consulted at calibration or inference time.
"""
from __future__ import annotations

from functools import lru_cache
import math

import torch

_HAD12_ROWS = (
    (+1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1),
    (+1, +1, -1, +1, -1, -1, -1, +1, +1, +1, -1, +1),
    (+1, +1, +1, -1, +1, -1, -1, -1, +1, +1, +1, -1),
    (+1, -1, +1, +1, -1, +1, -1, -1, -1, +1, +1, +1),
    (+1, +1, -1, +1, +1, -1, +1, -1, -1, -1, +1, +1),
    (+1, +1, +1, -1, +1, +1, -1, +1, -1, -1, -1, +1),
    (+1, +1, +1, +1, -1, +1, +1, -1, +1, -1, -1, -1),
    (+1, -1, +1, +1, +1, -1, +1, +1, -1, +1, -1, -1),
    (+1, -1, -1, +1, +1, +1, -1, +1, +1, -1, +1, -1),
    (+1, -1, -1, -1, +1, +1, +1, -1, +1, +1, -1, +1),
    (+1, +1, -1, -1, -1, +1, +1, +1, -1, +1, +1, -1),
    (+1, -1, +1, -1, -1, -1, +1, +1, +1, -1, +1, +1),
)


def _is_pow2(n: int) -> bool:
    return int(n) > 0 and (int(n) & (int(n) - 1)) == 0


@lru_cache(maxsize=None)
def _had12(device_type: str, device_index: int | None, dtype: torch.dtype) -> torch.Tensor:
    device = torch.device(device_type) if device_index is None else torch.device(device_type, device_index)
    return torch.tensor(_HAD12_ROWS, device=device, dtype=dtype)


def _fwht_last(x: torch.Tensor) -> torch.Tensor:
    n = int(x.shape[-1])
    if not _is_pow2(n):
        raise ValueError(f"FWHT axis must be a power of two, got {n}")
    out = x.contiguous()
    width = 1
    while width < n:
        pair = out.reshape(*out.shape[:-1], -1, 2, width)
        left, right = pair[..., 0, :], pair[..., 1, :]
        out = torch.cat((left + right, left - right), dim=-1).reshape_as(out)
        width *= 2
    return out


def right_hadamard_transform(
    x: torch.Tensor,
    *,
    compute_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Return ``x @ H`` for the normalized deterministic basis used by PILOT."""
    if x.ndim < 1:
        raise ValueError("Hadamard input must have at least one dimension")
    n = int(x.shape[-1])
    original_dtype = x.dtype
    if compute_dtype is None:
        compute_dtype = torch.float32 if x.dtype in (torch.float16, torch.bfloat16) else x.dtype

    odd = n
    while odd % 2 == 0:
        odd //= 2
    if odd == 1:
        base_size, base = 1, None
    elif odd == 3 and n % 12 == 0 and _is_pow2(n // 12):
        base_size = 12
        base = _had12(x.device.type, x.device.index, compute_dtype)
    else:
        raise ValueError(f"unsupported PILOT Hadamard order {n} (odd factor {odd})")

    work = x.to(dtype=compute_dtype).reshape(-1, n // base_size, base_size)
    if base is not None:
        work = torch.matmul(work, base)
    work = work.transpose(1, 2).contiguous()
    work = _fwht_last(work)
    work = work.transpose(1, 2).reshape(x.shape)
    return (work / math.sqrt(float(n))).to(dtype=original_dtype)
