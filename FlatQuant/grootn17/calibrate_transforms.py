#!/usr/bin/env python3
"""Calibrate the fixed FlatQuant W4A4 LLM recipe for GR00T N1.7."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import torch

_FLATQUANT_ROOT = Path(__file__).resolve().parents[1]
_PILOT_ROOT = _FLATQUANT_ROOT.parent
for path in (str(_FLATQUANT_ROOT), str(_PILOT_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

from grootn17.llm_w4a4 import (  # noqa: E402
    inspect_groot_n17_llm_backbone,
    resolve_groot_n17_language_model,
)
from grootn17.model_source import build_groot_observation, load_groot_policy  # noqa: E402
from pilot.provenance import checkpoint_manifest, file_provenance  # noqa: E402
from vla_flatquant_calibration import (  # noqa: E402
    calibrate_language_model_transforms,
    capture_or_load_first_layer_inputs,
    load_resume_checkpoint,
)
from vla_flatquant_transforms import (  # noqa: E402
    wrap_qwen3vl_text_language_model_with_flatquant,
)
from vla_llm_fake_quant import FlatQuantW4A4Args  # noqa: E402
from vla_source_utils import load_jsonl_rows, resolve_calib_jsonl_path  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default="")
    parser.add_argument(
        "--libero-variant", "--task-suite-name",
        dest="libero_variant", default="libero_spatial",
    )
    parser.add_argument("--calib-jsonl", default="")
    parser.add_argument("--calib-root", default="")
    parser.add_argument("--max-samples", type=int, default=128)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--lr", type=float, default=5e-3)
    parser.add_argument("--seed", type=int, default=142)
    parser.add_argument("--cali-bsz", type=int, default=1)
    parser.add_argument("--resume-from", default="")
    parser.add_argument("--capture-cache", default="")
    parser.add_argument("--capture-tolerance", type=float, default=1e-4)
    return parser.parse_args()


def _seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main() -> None:
    args = parse_args()
    _seed(int(args.seed))
    policy, checkpoint = load_groot_policy(
        args.model_path or None,
        libero_variant=args.libero_variant,
        device=str(args.device),
        strict=True,
    )
    inspect_groot_n17_llm_backbone(policy, strict=True)
    language_model, _ = resolve_groot_n17_language_model(policy)
    recipe = FlatQuantW4A4Args()
    wrap_qwen3vl_text_language_model_with_flatquant(language_model, args=recipe)

    calib_jsonl = resolve_calib_jsonl_path(
        args.calib_jsonl or None, args.calib_root or None, model="groot_n17"
    )
    rows = load_jsonl_rows(calib_jsonl, max_samples=int(args.max_samples))
    if not rows:
        raise RuntimeError("the calibration set is empty")
    source = {
        "model_checkpoint": checkpoint_manifest(checkpoint),
        "calibration_data": file_provenance(calib_jsonl),
        "num_samples": len(rows),
        "seed": int(args.seed),
    }

    start_layer = 0
    warm_start = False
    if args.resume_from:
        resume = load_resume_checkpoint(
            language_model, args.resume_from, expected_model="groot_n17", strict=True
        )
        start_layer = int(resume["start_layer"])
        warm_start = bool(resume["warm_start"])
        print(
            f"[flatquant-groot] resume {resume['done_layers']}/{resume['num_layers']} "
            f"start_layer={start_layer} warm_start={warm_start}",
            flush=True,
        )

    def sample_fn(row: dict[str, Any], index: int):
        def run() -> Any:
            _seed(int(args.seed) + index)
            return policy.get_action(build_groot_observation(policy, row))
        return run

    captured, capture_report = capture_or_load_first_layer_inputs(
        language_model,
        [sample_fn(row, index) for index, row in enumerate(rows)],
        max_samples=len(rows),
        cache_path=args.capture_cache or None,
        cache_metadata=source,
    )
    print(f"[flatquant-groot] capture={capture_report}", flush=True)
    policy_model = getattr(policy, "model", None)
    if policy_model is not None:
        policy_model.cpu()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    summary = calibrate_language_model_transforms(
        language_model,
        captured,
        output_path=args.out,
        epochs=int(args.epochs),
        lr=float(args.lr),
        device=str(args.device),
        dtype=None,
        flatquant_args=recipe,
        start_layer=start_layer,
        capture_tolerance=float(args.capture_tolerance),
        warm_start=warm_start,
        cali_bsz=int(args.cali_bsz),
        metadata={
            "model": "groot_n17",
            "target_model_kind": "groot_qwen3_language_model",
            "calibration_source": source,
            "target_linear_count": int(len(language_model.layers) * 7),
        },
    )
    print(f"[flatquant-groot] state={summary['state']['path']}", flush=True)
    print(f"[flatquant-groot] summary={Path(args.out).with_suffix('.summary.json').name}", flush=True)


if __name__ == "__main__":
    main()
