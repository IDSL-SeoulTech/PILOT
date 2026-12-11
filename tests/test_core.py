import math

import pytest
import torch
from torch import nn

from pilot.calibrate import V1Group, calibrate_v1
from pilot.finalize import finalize, load_state, save_state
from pilot.hadamard import right_hadamard_transform
from pilot.loss import v1_linear_loss
from pilot.quant_linear import PILOTConfig, PILOTLinear, SharedDiag


@pytest.mark.parametrize("steps", [1, 3])
def test_transition_objective(steps):
    g = torch.Generator().manual_seed(142)
    y = torch.randn((2, steps, 3, 4), generator=g)
    yh = torch.randn(y.shape, generator=g, requires_grad=True)
    def term(a, b):
        return (a - b).square().sum() / (b.square().mean() + 1e-8)
    expected = sum(term(yh[i, t], y[i, t]) for i in range(2) for t in range(steps))
    for i in range(2):
        for t in range(1, steps):
            expected += term(yh[i, t] - yh[i, t-1], y[i, t] - y[i, t-1])
    loss = v1_linear_loss(yh, y)
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert torch.isfinite(yh.grad).all()


@pytest.mark.parametrize("width", [4096, 6144])
def test_down_projection_basis_preserves_linear_output(width):
    g = torch.Generator().manual_seed(142)
    x = torch.randn((3, width), generator=g, dtype=torch.float64)
    w = torch.randn((7, width), generator=g, dtype=torch.float64)
    torch.testing.assert_close(right_hadamard_transform(x) @ right_hadamard_transform(w).T,
                               x @ w.T, rtol=1e-10, atol=1e-10)


def test_calibrate_fold_and_reload(tmp_path):
    g = torch.Generator().manual_seed(142)
    cfg = PILOTConfig()
    def head():
        model = nn.Module()
        model.diag = SharedDiag(8)
        model.proj = PILOTLinear(nn.Linear(8, 4), cfg, model.diag)
        return model
    m = head()
    with torch.no_grad():
        m.proj.linear.weight.copy_(torch.randn(4, 8, generator=g))
        m.proj.linear.bias.zero_()
    samples = [torch.randn((3, 2, 8), generator=g) for _ in range(2)]
    student = [x * 1.1 for x in samples]
    group = V1Group("proj", m.diag, (m.proj,))
    stats = calibrate_v1(m, groups=[group], teacher_inputs=[{"proj": x} for x in samples],
                         student_inputs=[{"proj": x} for x in student],
                         teacher_weights={"proj": [m.proj.linear.weight.detach().clone()]},
                         student_sample_amax={"proj": [x.abs().amax((0, 1)) for x in student]},
                         output_path=tmp_path / "calibration.pt", iterations=2, sample_chunk=1,
                         device="cpu")
    assert stats["num_groups"] == 1 and stats["iterations"] == 2
    assert math.isfinite(stats["groups"][0]["final_loss"])
    expected = m.proj(samples[0]).detach()
    finalize(m)
    save_state(m, tmp_path / "head.pt", config=cfg)
    restored = head()
    report = load_state(restored, tmp_path / "head.pt", strict=True)
    assert report["folded"]
    torch.testing.assert_close(restored.proj(samples[0]), expected)
