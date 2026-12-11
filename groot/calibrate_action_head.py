#!/usr/bin/env python3
"""Calibrate the GR00T N1.7 action head with the released PILOT v1 structure.

The fixed per-linear, groupwise, fixed-iteration ``u`` optimization uses local
teacher inputs from the full-BF16 policy and local student inputs from a free run of
the FlatQuant LLM with the DiT action head in exact BF16 bypass.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

_PILOT_ROOT = Path(__file__).resolve().parents[1]
_FLATQUANT_ROOT = _PILOT_ROOT / "FlatQuant"
for path in (str(_PILOT_ROOT), str(_FLATQUANT_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

from pilot.calibrate import (  # noqa: E402
    V1Group,
    calibrate_v1,
    capture_group_inputs,
    theta_named_parameters,
)
from pilot.finalize import finalize, save_state  # noqa: E402
from pilot.provenance import checkpoint_manifest, file_provenance  # noqa: E402
from pilot.quant_linear import PILOTConfig, set_fp_bypass  # noqa: E402
from groot.wrap import (  # noqa: E402
    groot_linear_groups,
    resolve_action_horizon,
    resolve_groot_dit,
    wrap_groot_dit,
)
from grootn17.model_source import (  # noqa: E402
    build_groot_observation,
    load_groot_policy,
)
from vla_source_utils import load_jsonl_rows, resolve_calib_jsonl_path  # noqa: E402

CALIBRATION_CONTRACT = "pilot_v1_bf16_teacher_flatquant_student"
DIAG_ALPHA = 0.6

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default="")
    parser.add_argument(
        "--libero-variant",
        "--task-suite-name",
        dest="libero_variant",
        default="libero_spatial",
    )
    parser.add_argument("--calib-jsonl", default="")
    parser.add_argument("--calib-root", default="")
    parser.add_argument("--max-samples", type=int, default=128)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--lr", type=float, default=0.02)
    parser.add_argument("--tok-sub", type=int, default=0)
    parser.add_argument("--sample-chunk", type=int, default=16)
    parser.add_argument(
        "--backbone-transforms",
        required=True,
        help="Calibrated FlatQuant LLM state installed only after BF16 teacher capture.",
    )
    parser.add_argument(
        "--capture-cache",
        default="",
        help="Optional local-input cache path (default: <out>.capture.pt).",
    )
    parser.add_argument(
        "--no-capture-cache",
        action="store_true",
        help="Always repeat both local-input capture passes.",
    )
    return parser.parse_args()

def _seed(seed: int) -> None:
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))

def main() -> None:
    args = parse_args()
    backbone_path = Path(args.backbone_transforms).expanduser().resolve()
    if not backbone_path.is_file():
        raise SystemExit(f"FlatQuant backbone checkpoint not found: {backbone_path}")
    args.backbone_transforms = str(backbone_path)
    _seed(args.seed)
    device = str(args.device)

    policy, policy_checkpoint = load_groot_policy(
        args.model_path or None,
        libero_variant=args.libero_variant,
        device=device,
        strict=True,
    )
    model_provenance = checkpoint_manifest(policy_checkpoint)
    dit = resolve_groot_dit(policy)
    action_horizon = resolve_action_horizon(policy)

    from grootn17.llm_w4a4 import resolve_groot_n17_language_model

    teacher_language_model, _ = resolve_groot_n17_language_model(policy)
    teacher_llm_dtype = teacher_language_model.layers[0].self_attn.q_proj.weight.dtype
    teacher_action_dtype = dit.transformer_blocks[0].attn1.to_q.weight.dtype
    if teacher_llm_dtype != torch.bfloat16 or teacher_action_dtype != torch.bfloat16:
        raise RuntimeError(
            "teacher must be full BF16 before either quantizer is installed; "
            f"llm={teacher_llm_dtype}, action={teacher_action_dtype}"
        )

    calib_jsonl = resolve_calib_jsonl_path(
        args.calib_jsonl or None, args.calib_root or None, model="groot_n17"
    )
    rows = load_jsonl_rows(calib_jsonl, max_samples=int(args.max_samples))
    if not rows:
        raise RuntimeError("the calibration set is empty")
    calibration_provenance = file_provenance(calib_jsonl)
    print(
        "[pilot-groot] PILOT v1 structure; "
        "teacher=BF16(LLM+action), student=FlatQuant(LLM)+PILOT(action)",
        flush=True,
    )

    backbone_provenance = file_provenance(args.backbone_transforms, method="flatquant")
    capture_path = None
    captured = None
    fingerprint = {
        "contract": CALIBRATION_CONTRACT,
        "seed": int(args.seed),
        "num_samples": len(rows),
        "tok_sub": int(args.tok_sub),
        "calibration_data": calibration_provenance,
        "model_checkpoint": model_provenance,
        "backbone": backbone_provenance,
        "ff2_hadamard": True,
        "teacher_input_basis": "pristine_bf16_raw",
    }
    if not args.no_capture_cache:
        capture_path = Path(args.capture_cache or (str(args.out) + ".capture.pt"))
        if capture_path.exists():
            candidate = torch.load(capture_path, map_location="cpu", weights_only=False)
            if candidate.get("fingerprint") == fingerprint:
                captured = candidate
                print(f"[pilot-groot] capture cache hit: {capture_path}", flush=True)

    def select_groot(_name: str, x: torch.Tensor) -> torch.Tensor:
        selected = x
        keep = min(max(0, int(args.tok_sub)), int(x.shape[1]))
        if keep and keep < x.shape[1]:
            indices = torch.linspace(
                0, x.shape[1] - 1, keep, device=x.device
            ).long()
            selected = selected[:, indices, :]
        return selected.reshape(-1, selected.shape[-1])

    teacher_specs = groot_linear_groups(dit)
    if captured is None:
        teacher_representatives = {
            name: members[0] for name, _role, members in teacher_specs
        }

        def run_teacher(sample_index: int) -> None:
            _seed(int(args.seed) + sample_index)
            observation = build_groot_observation(policy, rows[sample_index])
            with torch.no_grad():
                policy.get_action(observation)

        teacher_capture = capture_group_inputs(
            teacher_representatives,
            run_forward=run_teacher,
            num_samples=len(rows),
            select_input=select_groot,
            log_prefix="pilot-groot teacher-bf16",
        )
    else:
        teacher_capture = None

    teacher_weights = {
        name: tuple(member.weight.detach().to("cpu").clone() for member in members)
        for name, _role, members in teacher_specs
    }

    from grootn17.llm_w4a4 import apply_flatquant_groot_n17_llm_transform_w4a4

    backbone_report = apply_flatquant_groot_n17_llm_transform_w4a4(
        policy, matrix_path=args.backbone_transforms, strict=True
    )
    language_model, _ = resolve_groot_n17_language_model(policy)
    language_model.to(device)
    print(
        "[pilot-groot] FlatQuant LLM installed: "
        f"wrapped={backbone_report.get('matched_count')}",
        flush=True,
    )

    base_config = PILOTConfig(a_asym=False, diag_alpha=DIAG_ALPHA)
    wrap_report = wrap_groot_dit(
        dit, base_config, ff2_hadamard=True
    )
    dit.to(device).to(dtype=torch.bfloat16)
    for _name, parameter in theta_named_parameters(dit):
        parameter.data = parameter.data.float()

    wrapped_specs = groot_linear_groups(dit)
    groups = [
        V1Group(name, members[0].diag, tuple(members))
        for name, _role, members in wrapped_specs
    ]
    if captured is None:
        student_representatives = {
            name: members[0].linear for name, _role, members in wrapped_specs
        }

        def run_student(sample_index: int) -> None:
            _seed(int(args.seed) + sample_index)
            observation = build_groot_observation(policy, rows[sample_index])
            with torch.no_grad():
                policy.get_action(observation)

        set_fp_bypass(dit, True)
        try:
            student_capture = capture_group_inputs(
                student_representatives,
                run_forward=run_student,
                num_samples=len(rows),
                select_input=select_groot,
                log_prefix="pilot-groot student-flatquant",
            )
        finally:
            set_fp_bypass(dit, False)
        if capture_path is not None:
            capture_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = capture_path.with_suffix(capture_path.suffix + ".tmp")
            torch.save(
                {
                    "fingerprint": fingerprint,
                    "teacher_inputs": teacher_capture.samples,
                    "student_inputs": student_capture.samples,
                    "student_sample_amax": student_capture.sample_amax,
                },
                temporary,
            )
            temporary.replace(capture_path)
            print(f"[pilot-groot] capture cache saved: {capture_path}", flush=True)
        teacher_inputs = teacher_capture.samples
        student_inputs = student_capture.samples
        student_sample_amax = student_capture.sample_amax
    else:
        teacher_inputs = captured["teacher_inputs"]
        student_inputs = captured["student_inputs"]
        student_sample_amax = captured["student_sample_amax"]

    # Full free runs are complete; the backbone is no longer needed for local v1 loss.
    if hasattr(policy.model, "backbone"):
        policy.model.backbone.to("cpu")
    language_model.to("cpu")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    metadata = {
        "model": "groot_n17",
        "target": "dit_action_head",
        "calibration_contract": CALIBRATION_CONTRACT,
        "objective": "pilot_v1_per_linear_raw_transition",
        "teacher_stack": {"llm": "bf16", "action": "bf16"},
        "teacher_weight_source": "pristine_bf16",
        "model_checkpoint": model_provenance,
        "calibration_data": calibration_provenance,
        "student_stack": {
            "llm": "flatquant",
            "action": "pilot",
            "w_bits": 4,
            "a_bits": 4,
        },
        "student_mode": "local_inputs_from_flatquant_free_run",
        "action_horizon": action_horizon,
        **wrap_report,
    }
    summary = calibrate_v1(
        dit,
        groups=groups,
        teacher_inputs=teacher_inputs,
        student_inputs=student_inputs,
        teacher_weights=teacher_weights,
        student_sample_amax=student_sample_amax,
        output_path=args.out,
        iterations=int(args.iters),
        lr=float(args.lr),
        sample_chunk=int(args.sample_chunk),
        diag_alpha=DIAG_ALPHA,
        stat_samples=2,
        device=device,
        metadata=metadata,
    )
    print(
        f"[pilot-groot] calibrated {summary['num_groups']} groups; "
        "selection=last fixed iteration",
        flush=True,
    )

    finalize(dit, mode="fakequant")
    save_report = save_state(
        dit,
        args.out,
        config=base_config,
        metadata={
            **metadata,
            "calibration_structure": "pilot_v1_per_linear_groupwise_u_only",
            "libero_variant": str(args.libero_variant),
            "backbone_method": "flatquant",
            "backbone_provenance": backbone_provenance,
            "finalize": "rtn",
            "wrap_args": {"ff2_hadamard": True},
        },
        folded=True,
    )
    print(
        f"[pilot-groot] saved {save_report['num_quant_linears']} linears -> "
        f"{save_report['path']}",
        flush=True,
    )

if __name__ == "__main__":
    main()
