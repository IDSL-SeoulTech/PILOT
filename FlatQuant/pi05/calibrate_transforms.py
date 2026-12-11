#!/usr/bin/env python3
"""Calibrate the fixed FlatQuant W4A4 LLM recipe for pi0.5."""
from __future__ import annotations

import argparse
import random
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

_FLATQUANT_ROOT = Path(__file__).resolve().parents[1]
_PILOT_ROOT = _FLATQUANT_ROOT.parent
for path in (str(_FLATQUANT_ROOT), str(_PILOT_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

from pi05.llm_w4a4 import (  # noqa: E402
    PI05_VCACHE_MODE_CONSUMER_CLOSED,
    PI05_VCACHE_MODE_KEY,
    inspect_pi05_llm_backbone,
    resolve_pi05_language_model,
)
from pi05.model_source import (  # noqa: E402
    build_pi05_processed_observation,
    load_pi05_policy,
    load_pi05_preprocessor,
)
from pilot.provenance import checkpoint_manifest, file_provenance  # noqa: E402
from vla_flatquant_calibration import (  # noqa: E402
    calibrate_language_model_transforms,
    capture_or_load_first_layer_inputs,
    load_resume_checkpoint,
)
from vla_flatquant_transforms import wrap_gemma_language_model_with_flatquant  # noqa: E402
from vla_llm_fake_quant import FlatQuantW4A4Args  # noqa: E402
from vla_source_utils import load_jsonl_rows, resolve_calib_jsonl_path  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-path", default="")
    parser.add_argument("--calib-jsonl", default="")
    parser.add_argument("--calib-root", default="")
    parser.add_argument("--max-samples", type=int, default=128)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=5e-3)
    parser.add_argument("--seed", type=int, default=142)
    parser.add_argument("--cali-bsz", type=int, default=1)
    parser.add_argument("--resume-from", default="")
    parser.add_argument("--capture-cache", default="")
    parser.add_argument("--capture-tolerance", type=float, default=1e-4)
    return parser.parse_args()


def _seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main() -> None:
    args = parse_args()
    _seed(int(args.seed))
    policy, checkpoint = load_pi05_policy(
        args.checkpoint_path or None, device=str(args.device), strict=True
    )
    inspect_pi05_llm_backbone(policy, strict=True)
    language_model, _ = resolve_pi05_language_model(policy)
    recipe = replace(FlatQuantW4A4Args(), log_positive_diag=True)
    wrap_gemma_language_model_with_flatquant(language_model, args=recipe)
    preprocessor = load_pi05_preprocessor(policy, checkpoint, device=str(args.device))

    calib_jsonl = resolve_calib_jsonl_path(
        args.calib_jsonl or None, args.calib_root or None, model="pi05"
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
            language_model, args.resume_from, expected_model="pi05", strict=True
        )
        start_layer = int(resume["start_layer"])
        warm_start = bool(resume["warm_start"])
        print(
            f"[flatquant-pi05] resume {resume['done_layers']}/{resume['num_layers']} "
            f"start_layer={start_layer} warm_start={warm_start}",
            flush=True,
        )

    def sample_fn(row: dict[str, Any], index: int):
        def run() -> Any:
            _seed(int(args.seed) + index)
            policy.reset()
            batch = build_pi05_processed_observation(policy, preprocessor, row)
            return policy.predict_action_chunk(batch)
        return run

    captured, capture_report = capture_or_load_first_layer_inputs(
        language_model,
        [sample_fn(row, index) for index, row in enumerate(rows)],
        max_samples=len(rows),
        cache_path=args.capture_cache or None,
        cache_metadata=source,
    )
    print(f"[flatquant-pi05] capture={capture_report}", flush=True)
    summary = calibrate_language_model_transforms(
        language_model,
        captured,
        output_path=args.out,
        epochs=int(args.epochs),
        lr=float(args.lr),
        device=str(args.device),
        dtype=torch.float32,
        flatquant_args=recipe,
        start_layer=start_layer,
        capture_tolerance=float(args.capture_tolerance),
        warm_start=warm_start,
        cali_bsz=int(args.cali_bsz),
        metadata={
            "model": "pi05",
            "target_model_kind": "pi05_paligemma_language_model",
            PI05_VCACHE_MODE_KEY: PI05_VCACHE_MODE_CONSUMER_CLOSED,
            "pi05_vcache_consumer": "gemma_action_expert_vproj_oproj_fold_v1",
            "calibration_dtype": "float32",
            "calibration_source": source,
            "target_linear_count": int(len(language_model.layers) * 7),
        },
    )
    print(f"[flatquant-pi05] state={summary['state']['path']}", flush=True)
    print(f"[flatquant-pi05] summary={Path(args.out).with_suffix('.summary.json').name}", flush=True)


if __name__ == "__main__":
    main()
