# Calibrate and evaluate PILOT

Run these commands from the repository root in the environment for the selected model. Replace the example source, checkpoint, and LIBERO-90 paths with local paths. The project includes [example rows](../examples/manifests/) for checking the schema. They contain no observations.

```bash
export PILOT_VLA_MODELS_ROOT=/path/to/upstream/sources
export PILOT_MODEL_CHECKPOINT_ROOT=/path/to/checkpoints
mkdir -p outputs
python tools/prepare_libero90.py --libero90 /path/to/libero_90 --out data/calibration
```

The preparation script reads the [seed-142 selection](../configs/libero90_seed142.jsonl), extracts one observation from each of the 128 recorded trajectories, and writes the model-specific manifests. Reuse the corresponding manifest for both calibration stages. The commands explicitly set seed 142, 30 backbone epochs at an initial learning rate of 0.005, and 30 full-batch action-head Adam updates at 0.02. Passing `--tok-sub 0` retains all selected action tokens. The action checkpoint records the hash of its backbone transform. Keep that pair together.

## GR00T N1.7

Set the checkpoint to the suite-specific model. This example uses Spatial.

```bash
export GROOT_MODEL="$PILOT_MODEL_CHECKPOINT_ROOT/GR00T-N1.7-LIBERO/libero_spatial"
export GROOT_CALIB="$PWD/data/calibration/groot.jsonl"

python FlatQuant/grootn17/calibrate_transforms.py \
  --model-path "$GROOT_MODEL" --libero-variant libero_spatial \
  --calib-jsonl "$GROOT_CALIB" --max-samples 128 --seed 142 \
  --epochs 30 --lr 0.005 --out outputs/groot_spatial_backbone.pt

python groot/calibrate_action_head.py \
  --model-path "$GROOT_MODEL" --libero-variant libero_spatial \
  --calib-jsonl "$GROOT_CALIB" --max-samples 128 --seed 142 \
  --iters 30 --lr 0.02 --tok-sub 0 \
  --backbone-transforms outputs/groot_spatial_backbone.pt \
  --out outputs/groot_spatial_head.pt

python groot/run_eval_pilot.py \
  --model-path "$GROOT_MODEL" --task-suite-name libero_spatial \
  --env-name libero_sim/pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate \
  --n-episodes 30 --n-envs 1 --real-kernels \
  --backbone-transforms outputs/groot_spatial_backbone.pt \
  --pilot-checkpoint outputs/groot_spatial_head.pt
```

The GR00T command runs 30 episodes of one named task. For the 300-episode suite protocol, run each of the ten task environments with its corresponding name and aggregate their successes. This wrapper delegates resets to Isaac-GR00T and does not expose an evaluation seed. The calibration seed above does not set simulator seeds.

## pi0.5

```bash
export PI05_MODEL="$PILOT_MODEL_CHECKPOINT_ROOT/pi05_libero_finetuned"
export PI05_CALIB="$PWD/data/calibration/pi05.jsonl"

python FlatQuant/pi05/calibrate_transforms.py \
  --checkpoint-path "$PI05_MODEL" --calib-jsonl "$PI05_CALIB" \
  --max-samples 128 --seed 142 --epochs 30 --lr 0.005 \
  --out outputs/pi05_backbone.pt

python pi05/calibrate_action_head.py \
  --checkpoint-path "$PI05_MODEL" --calib-jsonl "$PI05_CALIB" \
  --max-samples 128 --seed 142 --iters 30 --lr 0.02 --tok-sub 0 \
  --backbone-transforms outputs/pi05_backbone.pt --out outputs/pi05_head.pt

python pi05/run_eval_pilot.py \
  --checkpoint-path "$PI05_MODEL" --task-suite-name libero_spatial \
  --num-trials-per-task 30 --seed 142 --batch-size 1 --real-kernels \
  --backbone-transforms outputs/pi05_backbone.pt \
  --pilot-checkpoint outputs/pi05_head.pt
```

LeRobot evaluates the suite one task at a time. Use `libero_object`, `libero_goal`, or `libero_10` for the other suites.

## Native inference

The first call to the native kernel builds the CUDA extension. To choose a writable build cache, set `TORCH_EXTENSIONS_DIR` before evaluation. The optimized paths target the batch-one action-head shapes listed in [native_w4a4.py](../kernels/native_w4a4.py). This release includes the deployment kernels. It does not include the paper's separate speed measurement harness.
