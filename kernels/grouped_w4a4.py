"""Shared-input grouped W4A4 execution.

Attention q/k/v and MLP gate/up projections read the same activation and share one
channel diagonal. Their activation quantization can therefore be computed once and reused
by all group members.

GroupedW4A4 stacks the members' folded INT4 weights along the OUTPUT axis into one
``[sum(N_i), K]`` weight and calls ``w4a4_linear`` ONCE: the activation is
quantized a single time and a single wider-N GEMM runs, then the output is split
back per member. Numerically identical to per-member execution (same grids,
integer accumulation is exact).

pi0.5 gemma expert (GQA): q=2048, k=256, v=256 (in=1024) -> one N=2560 GEMM;
gate=up=4096 (in=1024) -> one N=8192 GEMM. Down and ff2 remain on the plain
W4A4Linear path.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from .w4_linear import w4a4_linear


def _member_weight(m: nn.Module) -> torch.Tensor:
    return m.linear.weight.data if hasattr(m, "linear") else m.weight.data


def _member_bias(m: nn.Module):
    lin = getattr(m, "linear", m)
    return lin.bias.data if getattr(lin, "bias", None) is not None else None


class GroupedW4A4(nn.Module):
    """One quantize + one stacked-N INT4 GEMM for a shared-input group of folded
    PILOTLinears. ``forward(h)`` returns a tuple of per-member outputs (in the
    order the members were given)."""

    @classmethod
    def from_w4a4(cls, mods: list[nn.Module]) -> "GroupedW4A4":
        """Group already-installed W4A4Linear modules by concatenating their PACKED
        buffers (no repack); members must share the quantization configuration."""
        self = cls.__new__(cls)
        nn.Module.__init__(self)
        m0 = mods[0]
        assert all(m.in_features == m0.in_features for m in mods)
        assert all(bool(m.asym_act) == bool(m0.asym_act) for m in mods)
        assert all(bool(m.pre_hadamard) == bool(m0.pre_hadamard) for m in mods)
        for m in mods[1:]:
            if (m0.d_vec is None) != (m.d_vec is None) or (
                    m0.d_vec is not None and not torch.equal(m0.d_vec, m.d_vec)):
                raise ValueError("from_w4a4: group members must share d_vec")
            if m.clip_max != m0.clip_max or m.clip_min != m0.clip_min:
                raise ValueError("from_w4a4: group members must share activation clips")
        self.register_buffer("qweight", torch.cat([m.qweight for m in mods], 0).contiguous())
        self.register_buffer("qweight_native",
                             torch.cat([m.qweight_native for m in mods], 0).contiguous())
        self.register_buffer("scales", torch.cat([m.scales for m in mods], 0).contiguous())
        self.register_buffer("scales_native",
                             torch.cat([m.scales_native for m in mods], 0).contiguous())
        self.register_buffer("wrow_sum",
                             torch.cat([m.wrow_sum for m in mods], 0).contiguous()
                             if m0.asym_act else None)
        has_bias = any(m.bias is not None for m in mods)
        self.register_buffer("bias", torch.cat(
            [m.bias.float() if m.bias is not None
             else torch.zeros(m.out_features, device=m.qweight.device)
             for m in mods], 0).contiguous() if has_bias else None)
        self.register_buffer("bias_fp32", self.bias.float().contiguous()
                             if self.bias is not None else None)
        self.register_buffer("native_empty_bias",
                             torch.empty(0, device=m0.qweight.device, dtype=torch.float32),
                             persistent=False)
        self.register_buffer("d_vec", m0.d_vec)
        self.split_sizes = tuple(int(m.out_features) for m in mods)
        self.asym = bool(m0.asym_act)
        self.pre_hadamard = bool(m0.pre_hadamard)
        self.in_features = int(m0.in_features)
        self.out_features = sum(self.split_sizes)
        self.clip_max = m0.clip_max
        self.clip_min = m0.clip_min
        self.use_native_w4a4 = False
        self._native_buffer_cache = {}
        self._cache = None
        self._cache_in = None
        return self

    def _clip(self):
        return self.clip_max, self.clip_min

    def compute(self, h: torch.Tensor) -> tuple[torch.Tensor, ...]:
        if self.pre_hadamard:
            from pilot.hadamard import right_hadamard_transform

            h = right_hadamard_transform(h)
        # fused-producer sideband: a FusedNormQuant already emitted this
        # activation's (int8, scale) — skip the quantize pass entirely.
        from .fused_norm_quant import PREQUANT

        pre = PREQUANT.get(h)
        if pre is not None:
            qx, a_s = pre[:2]
            packed_native = len(pre) == 3 and pre[2] == "packed_s4"
            if packed_native:
                if not self.use_native_w4a4:
                    raise RuntimeError("packed-s4 norm sideband requires native W4A4")
                from .native_w4a4 import native_gemm_prequant

                y = native_gemm_prequant(self, qx, a_s, h.dtype)
            elif self.use_native_w4a4:
                from .native_w4a4 import native_from_interleaved

                y = native_from_interleaved(self, qx, a_s, h.dtype)
            else:
                from .w4_linear import w4a4_gemm_prequant

                y = w4a4_gemm_prequant(qx, a_s, self.qweight, self.scales, self.bias,
                                       out_dtype=h.dtype)
            y = y.reshape(*h.shape[:-1], self.out_features)
            return tuple(y.split(self.split_sizes, dim=-1))
        cm, cn = self._clip()
        if self.use_native_w4a4:
            from .native_w4a4 import native_linear

            y = native_linear(self, h, cm, cn)
        else:
            y = w4a4_linear(h, self.qweight, self.scales, self.d_vec, self.bias, cm, cn,
                            asym=self.asym, wrow_sum=self.wrow_sum)
        return tuple(y.split(self.split_sizes, dim=-1))

    def forward(self, h: torch.Tensor, member: int | None = None):
        if self._cache is None or h is not self._cache_in:
            self._cache = self.compute(h)
            self._cache_in = h
        return self._cache if member is None else self._cache[member]


class _GroupMember(nn.Module):
    """Drop-in stand-in for one linear of a group: forwards its input to the shared
    GroupedW4A4 (computed once per unique activation) and returns its own slice."""

    def __init__(self, group: GroupedW4A4, idx: int):
        super().__init__()
        self._group = [group]            # plain list: not a registered submodule
        self.idx = int(idx)
        self.in_features = group.in_features
        self.out_features = group.split_sizes[idx]

    @property
    def group(self) -> GroupedW4A4:
        return self._group[0]

    @property
    def weight(self) -> torch.Tensor:
        # lerobot pi_gemma.forward reads `q_proj.weight.dtype` to select its bf16
        # path; expose an empty bf16 view (same shim as the real-kernel classes).
        return torch.empty(0, dtype=torch.bfloat16, device=self.group.qweight.device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.group(x, member=self.idx)


# ---------------------------------------------------------------------------
# installer: replace shared-input groups under a wrapped expert with grouped exec
# ---------------------------------------------------------------------------
# (container, [member attrs], role) — members must share input tensor AND SharedDiag.
# pi0.5 gemma expert: q/k/v share D_qkv, gate/up share D_ug.
_PI05_GROUPS = [
    ("self_attn", ["q_proj", "k_proj", "v_proj"], "qkv"),
    ("mlp", ["gate_proj", "up_proj"], "ug"),
]
# GR00T DiT: ONLY to_k/to_v share D_kv (to_q has its own D_q — in cross blocks q reads
# the 1536 hidden while k/v read the 2048 conditioning, and even in self blocks the
# differing diagonal makes the quantized activation differ, so q is not groupable).
# The MLP proj (ff.net[0].proj) is a single linear by architecture — nothing to group.
_GROOT_GROUPS = [
    ("attn1", ["to_k", "to_v"], "kv"),
]


def _blocks_of(root: nn.Module):
    if hasattr(root, "transformer_blocks"):
        return root.transformer_blocks, _GROOT_GROUPS
    if hasattr(root, "layers"):
        return root.layers, _PI05_GROUPS
    raise AttributeError(
        "group_installed_w4a4: unsupported root; expected transformer_blocks or layers"
    )



def group_installed_w4a4(root: nn.Module, groups=None) -> int:
    """Group ALREADY-INSTALLED W4A4Linear members in place (packed-buffer concat,
    with no weight repacking."""
    from .w4_linear import W4A4Linear
    blocks, auto_groups = _blocks_of(root)
    groups = groups or auto_groups
    fused = 0
    for layer in blocks:
        for cont_attr, member_attrs, role in groups:
            cont = getattr(layer, cont_attr, None)
            if cont is None:
                continue
            members = [getattr(cont, a, None) for a in member_attrs]
            if any(not isinstance(m, W4A4Linear) for m in members):
                continue
            grp = GroupedW4A4.from_w4a4(members)
            for idx, a in enumerate(member_attrs):
                setattr(cont, a, _GroupMember(grp, idx))
            setattr(cont, f"_grouped_{role}", grp)
            fused += 1
    return fused
