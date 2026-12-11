#!/usr/bin/env python
"""LIBERO evaluation of pi0.5 with the full PILOT stack.

Backbone: bundled consumer-closed FlatQuant W4A4 for pi0.5. Action expert: PILOT folded checkpoint
(see pi05/apply.py).
Uses the lerobot_eval driver via a make_policy patch + passthrough args.

Example:
  python pi05/run_eval_pilot.py --task_suite_name libero_spatial --num_trials_per_task 10 \
    --backbone-transforms <flatquant_backbone.pt> \
    --pilot-checkpoint <pi05_pilot.pt>
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

_THIS_DIR = Path(__file__).resolve().parent
_PILOT_ROOT = _THIS_DIR.parent
_FLATQUANT_ROOT = _PILOT_ROOT / "FlatQuant"
for p in (str(_THIS_DIR), str(_PILOT_ROOT), str(_FLATQUANT_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from apply import apply_pilot_pi05_action_head  # noqa: E402  (local pi05/apply.py)
from pi05.model_source import add_lerobot_source_to_path, resolve_pi05_checkpoint  # noqa: E402  (bundled FlatQuant)


def _has_arg(args: list[str], name: str) -> bool:
    return any(item == name or item.startswith(name + "=") for item in args)


def _split_args(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone-transforms", required=True)
    parser.add_argument("--pilot-checkpoint", required=True)
    parser.add_argument(
        "--real-kernels",
        action="store_true",
        help="Deploy the action expert with native packed-s4 W4A4 kernels.",
    )
    parser.add_argument("--checkpoint-path", default="")
    parser.add_argument("--task_suite_name", "--task-suite-name", "--libero-variant", dest="libero_variant", default="libero_spatial")
    parser.add_argument("--num_trials_per_task", "--num-trials-per-task", dest="num_trials_per_task", type=int, default=1)
    parser.add_argument("--local_log_dir", "--out", dest="local_log_dir", default="")
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", "--eval.batch_size", dest="batch_size", type=int, default=1)
    parser.add_argument("--episode_length", "--episode-length", dest="episode_length", type=int, default=0)
    parser.add_argument("--libero_task_ids", "--task-ids", dest="task_ids", default="")
    return parser.parse_known_args(argv)


def _build_lerobot_args(args: argparse.Namespace, passthrough: list[str]) -> list[str]:
    out = list(passthrough)
    checkpoint = resolve_pi05_checkpoint(args.checkpoint_path or None)
    if not _has_arg(out, "--policy.path"):
        out.append(f"--policy.path={checkpoint}")
    if not _has_arg(out, "--env.type"):
        out.append("--env.type=libero")
    if not _has_arg(out, "--env.task"):
        out.append(f"--env.task={args.libero_variant}")
    if args.task_ids and not _has_arg(out, "--env.task_ids"):
        out.append(f"--env.task_ids=[{args.task_ids}]")
    if args.episode_length and not _has_arg(out, "--env.episode_length"):
        out.append(f"--env.episode_length={int(args.episode_length)}")
    if not _has_arg(out, "--eval.n_episodes"):
        out.append(f"--eval.n_episodes={int(args.num_trials_per_task)}")
    if not _has_arg(out, "--eval.batch_size"):
        out.append(f"--eval.batch_size={int(args.batch_size)}")
    if not _has_arg(out, "--policy.device"):
        out.append(f"--policy.device={args.device}")
    if not _has_arg(out, "--policy.compile_model"):
        out.append("--policy.compile_model=false")
    if not _has_arg(out, "--seed"):
        out.append(f"--seed={int(args.seed)}")
    if not _has_arg(out, "--output_dir"):
        log_dir = (Path(args.local_log_dir).expanduser() if args.local_log_dir else
                   _PILOT_ROOT / "outputs" / f"pi05_{args.libero_variant}")
        out.append(f"--output_dir={log_dir.resolve()}")
    return out



def main(argv: list[str] | None = None) -> None:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    pilot_args, passthrough = _split_args(raw_argv)
    lerobot_args = _build_lerobot_args(pilot_args, passthrough)
    if pilot_args.real_kernels and int(pilot_args.batch_size) != 1:
        raise ValueError("--real-kernels requires --batch-size=1 for the released pi0.5 shapes")

    add_lerobot_source_to_path()
    from lerobot.scripts import lerobot_eval as eval_mod

    original_make_policy = eval_mod.make_policy

    def make_policy_with_pilot(*a: Any, **kw: Any):
        policy = original_make_policy(*a, **kw)
        device = next((a.split("=", 1)[1] for a in lerobot_args
                       if a.startswith("--policy.device=")), str(pilot_args.device))
        from pi05.backbone_install import install_backbone

        backbone_report = install_backbone(policy, pilot_args.backbone_transforms, device)
        print(f"[pilot-pi05-eval] backbone installed: {backbone_report}", flush=True)
        report = apply_pilot_pi05_action_head(
            policy, pilot_args.pilot_checkpoint,
            backbone_transforms_path=pilot_args.backbone_transforms,
            backbone_method=str(backbone_report["method"]),
        )
        print(f"[pilot-pi05-eval] action expert installed: {report}", flush=True)
        if pilot_args.real_kernels:
            from kernels.deploy import install_pi05_fast_w4a4
            from wrap import resolve_pi05_expert

            fast = install_pi05_fast_w4a4(resolve_pi05_expert(policy))
            print(f"[pilot-pi05-eval] native W4A4 stack installed: {fast}", flush=True)

        # Long suites repeatedly create short-lived Python, CUDA, and allocator objects.
        # Periodic reclamation bounds host/device memory without changing policy outputs.
        import ctypes as _ctypes
        import gc as _gc
        import torch as _torch
        try:
            _libc = _ctypes.CDLL("libc.so.6")
        except OSError:
            _libc = None
        _orig_select = policy.select_action
        _sel_calls = [0]

        def _select_with_reclaim(*sa: Any, **sk: Any):
            out = _orig_select(*sa, **sk)
            _sel_calls[0] += 1
            if _sel_calls[0] % 50 == 0:
                _gc.collect()
                if _torch.cuda.is_available():
                    _torch.cuda.empty_cache()
                if _libc is not None:
                    _libc.malloc_trim(0)
            return out

        policy.select_action = _select_with_reclaim
        return policy

    eval_mod.make_policy = make_policy_with_pilot

    # never render/save videos: numbers live in eval_info.json; lerobot main hardcodes
    # max_episodes_rendered=10, so force 0 here without changing the evaluation package.
    original_eval_policy_all = eval_mod.eval_policy_all

    def eval_policy_all_novideo(*a: Any, **kw: Any):
        kw["max_episodes_rendered"] = 0
        return original_eval_policy_all(*a, **kw)

    eval_mod.eval_policy_all = eval_policy_all_novideo

    old_argv = sys.argv
    try:
        sys.argv = ["lerobot_eval.py", *lerobot_args]
        eval_mod.main()
    finally:
        sys.argv = old_argv
        eval_mod.make_policy = original_make_policy
        eval_mod.eval_policy_all = original_eval_policy_all


if __name__ == "__main__":
    main()
