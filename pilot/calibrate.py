"""PILOT v1 per-linear calibration with a full-BF16 teacher.

The calibration structure is intentionally fixed:

* capture one local input trajectory for each shared-diagonal linear group;
* reconstruct every member linear independently with value + raw-transition loss;
* optimize only that group's log diagonal ``u`` with Adam;
* process groups sequentially and keep the last fixed-iteration state.

Teacher inputs come from the full-BF16 teacher. Student inputs come from the
FlatQuant LLM with the action head in exact FP bypass, and PILOT W4A4 is
evaluated locally during optimization. Model adapters select the documented
BF16 target basis for each released linear group.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch
import torch.nn as nn

from .loss import PILOT_V1_EPS, PILOT_V1_LOSS_NAME, v1_linear_loss
from .quant_linear import PILOTLinear, SharedDiag

@dataclass(frozen=True)
class V1Group:
    """One shared input diagonal and every linear that consumes that input."""

    name: str
    diag: SharedDiag
    members: tuple[PILOTLinear, ...]

@dataclass
class CaptureResult:
    """Per-sample local inputs and full-input activation maxima."""

    samples: list[dict[str, torch.Tensor]]
    sample_amax: dict[str, list[torch.Tensor]]

def capture_group_inputs(
    representatives: Mapping[str, nn.Module],
    *,
    run_forward: Callable[[int], None],
    num_samples: int,
    select_input: Callable[[str, torch.Tensor], torch.Tensor],
    log_prefix: str,
) -> CaptureResult:
    """Capture representative linear inputs for all denoising steps.

    Hooks are placed on the modules supplied by the adapter. For the BF16 teacher
    these are pristine linears. For the student they are the base linears inside
    bypassed ``PILOTLinear`` wrappers, so any released pre-Hadamard transform has
    already been applied while quantization and the learned diagonal are bypassed.
    """
    if int(num_samples) <= 0:
        raise ValueError("num_samples must be positive")
    if not representatives:
        raise ValueError("at least one linear group is required")

    current: dict[str, list[torch.Tensor]] = {name: [] for name in representatives}
    current_amax: dict[str, torch.Tensor | None] = {name: None for name in representatives}
    samples: list[dict[str, torch.Tensor]] = []
    sample_amax: dict[str, list[torch.Tensor]] = {name: [] for name in representatives}
    handles = []

    def make_hook(name: str):
        def hook(_module, args):
            if not args or not torch.is_tensor(args[0]):
                raise RuntimeError(f"{name}: expected tensor linear input")
            x = args[0].detach()
            rows = x.reshape(-1, x.shape[-1]).float()
            amax = rows.abs().amax(0)
            prev = current_amax[name]
            current_amax[name] = amax if prev is None else torch.maximum(prev, amax)
            selected = select_input(name, x)
            if selected.ndim != 2:
                raise ValueError(f"{name}: selected input must be [tokens,H], got {tuple(selected.shape)}")
            current[name].append(selected.detach().to(dtype=torch.float16, device="cpu"))
        return hook

    for name, module in representatives.items():
        handles.append(module.register_forward_pre_hook(make_hook(name)))
    try:
        for sample_idx in range(int(num_samples)):
            for name in representatives:
                current[name] = []
                current_amax[name] = None
            run_forward(sample_idx)
            row: dict[str, torch.Tensor] = {}
            for name in representatives:
                if not current[name] or current_amax[name] is None:
                    raise RuntimeError(f"{name}: calibration forward did not exercise this group")
                row[name] = torch.stack(current[name], dim=0)
                sample_amax[name].append(current_amax[name].to(dtype=torch.float32, device="cpu"))
            samples.append(row)
            print(f"[{log_prefix}] captured {sample_idx + 1}/{num_samples}", flush=True)
    finally:
        for handle in handles:
            handle.remove()
    return CaptureResult(samples=samples, sample_amax=sample_amax)


@torch.no_grad()
def initialize_v1_diags(
    groups: Sequence[V1Group],
    student_sample_amax: Mapping[str, Sequence[torch.Tensor]],
    *,
    alpha: float = 0.6,
    n_stat: int = 2,
) -> None:
    """PILOT v1 SmoothQuant warm start using the first ``n_stat`` samples."""
    for group in groups:
        rows = list(student_sample_amax[group.name])[: int(n_stat)]
        if not rows:
            raise RuntimeError(f"{group.name}: no student activation statistics")
        xmax = torch.stack(rows, dim=0).amax(0).clamp(min=1e-8)
        wmax = None
        for member in group.members:
            cur = member.linear.weight.detach().abs().amax(0).float().cpu()
            wmax = cur if wmax is None else torch.maximum(wmax, cur)
        assert wmax is not None
        d = (wmax.clamp(min=1e-8).pow(1.0 - float(alpha))
             / xmax.pow(float(alpha))).clamp(min=1e-5)
        group.diag.u.data.copy_(torch.log(d).to(group.diag.u))

def _optimize_group(
    group: V1Group,
    teacher: torch.Tensor,
    student: torch.Tensor,
    teacher_weights: Sequence[torch.Tensor],
    *,
    iterations: int,
    lr: float,
    sample_chunk: int,
    device: str,
    clamp: float,
) -> float:
    """PILOT v1 fixed-iteration Adam optimization for one shared diagonal."""
    if teacher.shape != student.shape:
        raise ValueError(
            f"{group.name}: teacher/student local input mismatch "
            f"{tuple(teacher.shape)} vs {tuple(student.shape)}"
        )
    u = group.diag.u
    u.requires_grad_(True)
    optimizer = torch.optim.Adam([u], lr=float(lr))
    if len(teacher_weights) != len(group.members):
        raise ValueError(f"{group.name}: teacher weight/member count mismatch")
    teacher_weights_device = [
        weight.to(device=device, dtype=torch.float32) for weight in teacher_weights
    ]
    activation_quantizer = group.members[0].act_quantizer
    batch = int(student.shape[0])
    last_loss = 0.0

    for _iteration in range(int(iterations)):
        optimizer.zero_grad()
        d = torch.exp(u)
        quantized_weights = []
        for member in group.members:
            wd = member.linear.weight.detach().float() / d
            member.weight_quantizer.find_params(wd)
            quantized_weights.append(member.weight_quantizer(wd))

        starts = list(range(0, batch, int(sample_chunk)))
        total = 0.0
        for chunk_idx, start in enumerate(starts):
            xs = student[start:start + int(sample_chunk)].to(device).float()
            xt = teacher[start:start + int(sample_chunk)].to(device).float()
            xq = activation_quantizer(xs * d)
            loss = u.new_zeros(())
            for wq, teacher_weight in zip(quantized_weights, teacher_weights_device):
                loss = loss + v1_linear_loss(
                    xq @ wq.t(), xt @ teacher_weight.t()
                )
            loss.backward(retain_graph=(chunk_idx < len(starts) - 1))
            total += float(loss.detach())
        optimizer.step()
        with torch.no_grad():
            u.clamp_(-float(clamp), float(clamp))
        last_loss = total
    u.requires_grad_(False)
    return last_loss

def calibrate_v1(
    module: nn.Module,
    *,
    groups: Sequence[V1Group],
    teacher_inputs: Sequence[Mapping[str, torch.Tensor]],
    student_inputs: Sequence[Mapping[str, torch.Tensor]],
    teacher_weights: Mapping[str, Sequence[torch.Tensor]],
    student_sample_amax: Mapping[str, Sequence[torch.Tensor]],
    output_path: str | Path,
    iterations: int,
    lr: float = 0.02,
    sample_chunk: int = 16,
    diag_alpha: float = 0.6,
    stat_samples: int = 2,
    clamp: float = 6.0,
    device: str = "cuda:0",
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Calibrate all groups sequentially with the PILOT v1 structure."""
    if len(teacher_inputs) != len(student_inputs) or not teacher_inputs:
        raise ValueError("teacher and student captures must have the same non-zero sample count")
    names = [group.name for group in groups]
    if len(names) != len(set(names)):
        raise ValueError("duplicate v1 group names")
    missing_teacher_weights = [name for name in names if name not in teacher_weights]
    if missing_teacher_weights:
        raise ValueError(
            f"missing BF16 teacher weights for {missing_teacher_weights[:5]}"
        )

    for parameter in module.parameters():
        parameter.requires_grad = False
    initialize_v1_diags(
        groups, student_sample_amax, alpha=float(diag_alpha), n_stat=int(stat_samples)
    )

    reports = []
    for index, group in enumerate(groups):
        teacher_stack = torch.stack([sample[group.name] for sample in teacher_inputs], dim=0)
        student_stack = torch.stack([sample[group.name] for sample in student_inputs], dim=0)
        loss = _optimize_group(
            group,
            teacher_stack,
            student_stack,
            teacher_weights[group.name],
            iterations=int(iterations),
            lr=float(lr),
            sample_chunk=int(sample_chunk),
            device=device,
            clamp=float(clamp),
        )
        reports.append({"group": group.name, "final_loss": float(loss)})
        print(
            f"[pilot-v1] group {index + 1}/{len(groups)} {group.name} loss={loss:.6f}",
            flush=True,
        )

    summary = {
        "format": "pilot_calibration_summary_v1",
        "loss": PILOT_V1_LOSS_NAME,
        "loss_epsilon": PILOT_V1_EPS,
        "structure": "pilot_v1_per_linear_groupwise_u_only",
        "teacher_target_basis": "bf16",
        "teacher_weights": "bf16_target_basis",
        "num_samples": len(teacher_inputs),
        "num_groups": len(groups),
        "iterations": int(iterations),
        "lr": float(lr),
        "sample_chunk": int(sample_chunk),
        "diag_alpha": float(diag_alpha),
        "stat_samples": int(stat_samples),
        "clamp": float(clamp),
        "optimizer": "adam_groupwise",
        "selection": "last_iteration",
        "groups": reports,
        "metadata": dict(metadata or {}),
    }
    out = Path(output_path).expanduser().resolve().with_suffix(".summary.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    summary["summary_path"] = str(out)
    return summary

def theta_named_parameters(module: nn.Module) -> list[tuple[str, nn.Parameter]]:
    """The v1 calibration parameter set: shared log diagonals only."""
    return [(name, parameter) for name, parameter in module.named_parameters()
            if name.endswith(".u")]
