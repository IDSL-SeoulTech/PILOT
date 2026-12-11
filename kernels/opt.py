"""Deployment-path structural optimizations for the GR00T DiT chunk (quant-agnostic).

Two redundancies in the official sampling loop:
  1. cross-attn K/V: encoder_hidden_states is CONSTANT across the 4 denoising steps,
     yet to_k/to_v recompute it every step (~23% of head FLOPs).
  2. adaLN: the 4 inference timesteps are fixed, yet timestep_encoder + every block's
     norm1.linear recompute per call.

``MemoModule`` wraps a module with an (id, version)-keyed output cache:
  - eager: a new observation produces NEW tensors -> cache miss -> recompute (safe);
    within one chunk the same tensors hit the cache (per-chunk amortization).
  - CUDA graph: clear caches right before capture; the first call inside the capture
    records the real kernels writing a graph-internal buffer, subsequent calls record
    reads of that buffer -> the replayed graph structurally computes K/V ONCE per chunk
    and reuses it across steps, staying correct when the static input buffer is
    refilled per chunk.

Both optimizations are independent of weight precision.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class MemoModule(nn.Module):
    """Wrap a callable module; cache outputs keyed on input tensor identity+version."""

    def __init__(self, inner: nn.Module, max_entries: int = 8):
        super().__init__()
        self.inner = inner
        self.max_entries = int(max_entries)
        self._cache: dict = {}

    @staticmethod
    def _key(x: torch.Tensor):
        # inference-mode tensors have no version counter; identity+shape suffices for
        # them (they are immutable by construction)
        v = 0 if x.is_inference() else x._version
        return (x.data_ptr(), v, tuple(x.shape))

    def clear(self):
        self._cache.clear()

    def forward(self, x: torch.Tensor):
        # data_ptr alone is UNSAFE across chunks: the caching allocator reuses addresses,
        # so a NEW conditioning tensor can alias a stale entry -> silent wrong K/V. The
        # stored input reference + object-identity check makes a hit exact; a new tensor
        # (new observation) at a recycled address is a miss and recomputes.
        k = self._key(x)
        hit = self._cache.get(k)
        if hit is not None and hit[0] is x:
            return hit[1]
        out = self.inner(x)
        if len(self._cache) >= self.max_entries:
            self._cache.pop(next(iter(self._cache)))   # evict OLDEST only — a full
            # clear() would wipe the hot cross-K/V entries whenever a per-step-miss
            # module (self-attn) churns the cache
        self._cache[k] = (x, out)
        return out

    # passthroughs some callers rely on
    @property
    def weight(self):
        return getattr(self.inner, "weight", None)

    @property
    def in_features(self):
        return getattr(self.inner, "in_features", None)

    @property
    def out_features(self):
        return getattr(self.inner, "out_features", None)


def install_dit_memo(dit: nn.Module) -> dict:
    """Memoize cross/self K/V projections + adaLN modulation + timestep encoder.

    K/V memo pays off on cross blocks (constant conditioning); on self blocks the
    hidden changes per step so it degenerates to a passthrough (miss each call).
    """
    n_kv = n_ada = 0
    for block in dit.transformer_blocks:
        attn = block.attn1
        # cross-attn only: the conditioning is step-constant there. Self-attn K/V inputs
        # change every step, so wrapping them is pure overhead (and cache churn).
        is_cross = getattr(attn.to_k, "in_features", None) != getattr(attn.to_q, "in_features", None)
        if is_cross and not isinstance(attn.to_k, MemoModule):
            attn.to_k = MemoModule(attn.to_k)
            attn.to_v = MemoModule(attn.to_v)
            n_kv += 2
        norm1 = block.norm1
        if hasattr(norm1, "linear") and not isinstance(norm1.linear, MemoModule):
            norm1.linear = MemoModule(norm1.linear)
            n_ada += 1
    if hasattr(dit, "timestep_encoder") and not isinstance(dit.timestep_encoder, MemoModule):
        dit.timestep_encoder = MemoModule(dit.timestep_encoder)
        n_ada += 1
    return {"memo_kv": n_kv, "memo_adaln": n_ada}


def clear_dit_memo(dit: nn.Module) -> int:
    n = 0
    for m in dit.modules():
        if isinstance(m, MemoModule):
            m.clear()
            n += 1
    return n


def uninstall_dit_memo(dit: nn.Module) -> int:
    n = 0
    for block in dit.transformer_blocks:
        attn = block.attn1
        if isinstance(attn.to_k, MemoModule):
            attn.to_k = attn.to_k.inner
            attn.to_v = attn.to_v.inner
            n += 2
        norm1 = block.norm1
        if hasattr(norm1, "linear") and isinstance(norm1.linear, MemoModule):
            norm1.linear = norm1.linear.inner
            n += 1
    if hasattr(dit, "timestep_encoder") and isinstance(dit.timestep_encoder, MemoModule):
        dit.timestep_encoder = dit.timestep_encoder.inner
        n += 1
    return n
