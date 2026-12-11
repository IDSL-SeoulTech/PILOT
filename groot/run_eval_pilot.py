#!/usr/bin/env python3
"""LIBERO evaluation of GR00T N1.7 with the full PILOT stack.

Backbone: FlatQuant W4A4 (transform checkpoint, wrap -> device -> load -> reparameterize).
Action head: PILOT folded checkpoint (see groot/apply.py).

Example:
  python groot/run_eval_pilot.py --task-suite-name libero_spatial \
    --env-name 'libero_sim/pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate' --n-episodes 10 \
    --backbone-transforms <flatquant_backbone.pt> --pilot-checkpoint <groot_pilot.pt>
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

_PILOT_ROOT = Path(__file__).resolve().parents[1]
_FLATQUANT_ROOT = _PILOT_ROOT / "FlatQuant"
for p in (str(_PILOT_ROOT), str(_FLATQUANT_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from groot.apply import apply_pilot_action_head  # noqa: E402
from grootn17.model_source import (  # noqa: E402  (bundled FlatQuant)
    add_groot_libero_source_to_path,
    add_groot_source_to_path,
    resolve_groot_checkpoint,
)



def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-path", default="")
    p.add_argument("--task-suite-name", "--task_suite_name", "--libero-variant",
                   dest="task_suite_name", default="libero_spatial")
    p.add_argument("--env-name", default="libero_sim/pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate")
    p.add_argument("--n-episodes", "--num_trials_per_task", dest="n_episodes", type=int, default=1)
    p.add_argument("--max-episode-steps", type=int, default=720)  # gr00t official default
    p.add_argument("--n-envs", type=int, default=1)
    p.add_argument("--n-action-steps", type=int, default=8)
    p.add_argument("--video-dir", default="")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--backbone-transforms", required=True, help="FlatQuant backbone transform checkpoint.")
    p.add_argument("--pilot-checkpoint", required=True, help="PILOT action-head checkpoint.")
    p.add_argument("--real-kernels", action="store_true",
                   help="Deploy the action head with grouped native packed-s4 W4A4 kernels.")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.real_kernels and int(args.n_envs) != 1:
        raise ValueError("--real-kernels requires --n-envs=1 for the released GR00T shapes")
    model_path = resolve_groot_checkpoint(args.task_suite_name, args.model_path or None)

    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    add_groot_source_to_path()
    add_groot_libero_source_to_path()
    from gr00t.eval import rollout_policy as rollout_mod

    original_create = rollout_mod.create_gr00t_sim_policy

    def create_with_pilot(
        create_model_path: str,
        embodiment_tag: Any,
        policy_client_host: str = "",
        policy_client_port: int | None = None,
        trt_engine_path: str = "",
        trt_mode: Any = None,
    ):
        if policy_client_host or policy_client_port:
            raise RuntimeError("PILOT eval must construct a local GR00T policy")
        from gr00t.policy.gr00t_policy import Gr00tPolicy, Gr00tSimPolicyWrapper
        from grootn17.llm_w4a4 import (
            apply_flatquant_groot_n17_llm_transform_w4a4,
        )

        target = Gr00tPolicy(embodiment_tag=embodiment_tag, model_path=str(create_model_path),
                             device=str(args.device))
        apply_flatquant_groot_n17_llm_transform_w4a4(
            target, matrix_path=args.backbone_transforms, strict=True
        )
        print("[pilot-eval] backbone FlatQuant installed", flush=True)

        report = apply_pilot_action_head(
            target, args.pilot_checkpoint, backbone_transforms_path=args.backbone_transforms
        )
        print(f"[pilot-eval] action head installed: {report}", flush=True)

        if args.real_kernels:
            from groot.wrap import resolve_groot_dit
            from kernels.deploy import install_groot_fast_w4a4

            fast = install_groot_fast_w4a4(resolve_groot_dit(target))
            print(
                f"[pilot-eval] native action-head W4A4 installed: {fast}",
                flush=True,
            )

        return Gr00tSimPolicyWrapper(target)

    rollout_mod.create_gr00t_sim_policy = create_with_pilot
    try:
        results = rollout_mod.run_gr00t_sim_policy(
            env_name=args.env_name,
            n_episodes=int(args.n_episodes),
            max_episode_steps=int(args.max_episode_steps),
            model_path=str(model_path),
            n_envs=int(args.n_envs),
            n_action_steps=int(args.n_action_steps),
            video_dir=str(args.video_dir) or None,
        )
        print(results)
    finally:
        rollout_mod.create_gr00t_sim_policy = original_create

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
