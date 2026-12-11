"""Exercise one real action-head shape per model on an SM86 device."""

import pytest
import torch

from kernels.native_w4a4 import pack_native_w4, production_gemm_extension, production_kernel


def test_signed_int4_packing():
    q = torch.tensor([[-8, -1, 0, 7, 1, -2]], dtype=torch.int8)
    assert pack_native_w4(q).tolist() == [[0xF8, 0x70, 0xE1]]


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 6),
                    reason="requires an SM86 CUDA device")
@pytest.mark.parametrize("m,n,k", [(17, 1536, 1536), (51, 1024, 4096)])
def test_packed_s4_gemm(m, n, k):
    gen = torch.Generator(device="cpu").manual_seed(142)
    a = torch.randint(-8, 8, (m, k), generator=gen, dtype=torch.int8)
    w = torch.randint(-8, 8, (n, k), generator=gen, dtype=torch.int8)
    # Integer products and these power-of-two scales are exact in float32.
    a_scale = torch.linspace(1, 2, m).round() / 2
    w_scale = torch.arange(n).remainder(4).float().add_(1).div_(8)
    bias = torch.arange(n).remainder(5).float()
    expected = ((a.float() @ w.float().T) * a_scale[:, None] * w_scale + bias).bfloat16()
    spec = production_kernel(m, n, k)
    assert spec is not None
    op = getattr(production_gemm_extension(), spec.gemm.value)
    out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
    op(pack_native_w4(a).cuda(), pack_native_w4(w).cuda(), w_scale.cuda(),
       a_scale.cuda(), bias.cuda(), out, k)
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
