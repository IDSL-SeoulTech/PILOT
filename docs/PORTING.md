# Porting PILOT

This release provides complete adapters for pi0.5 and GR00T N1.7. A new model
port must preserve the calibration and deployment contracts below.

## Upstream revisions

The released adapters were developed against:

- FlatQuant: `ruikangliu/FlatQuant@9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1`;
- LeRobot/pi0.5: `huggingface/lerobot@2d6259156bd8702c328bd9d91bfb324ade293c85`;
- Isaac-GR00T: `NVIDIA/Isaac-GR00T@95907b265b107e19c9e65d803e4bd32644ce0b5e`;
- LIBERO: `Lifelong-Robot-Learning/LIBERO@8f1084e3132a39270c3a13ebe37270a43ece2a01`.

Later upstream revisions may change module names or evaluation entry points.

## Sequential calibration contract

PILOT must observe both the pristine teacher and the inputs induced by the
quantized language backbone. Preserve this order:

1. load the native VLA policy in BF16;
2. capture local action-head inputs from the pristine BF16 policy;
3. install the calibrated FlatQuant W4A4 language backbone;
4. wrap the target action projections;
5. capture student inputs with action-head quantization in bypass mode;
6. optimize only PILOT's shared diagonal parameters;
7. fold and save the action-head state with backbone provenance.

Do not install the low-bit backbone before the teacher capture. Do not
calibrate the action head independently of the backbone transform used at
evaluation.

## Native trajectory contract

Each calibration row must execute one observation through the upstream
policy's complete native sampling path:

- pi0.5: `policy.predict_action_chunk(...)`;
- GR00T N1.7: `policy.get_action(...)`.

Keep the native denoising schedule and all action tokens. Hook invocation order
represents adjacent denoising steps. Independent observations must not be
combined into one policy call.

## Model geometry

### pi0.5

`pi05/wrap.py` resolves the action expert and groups projections that consume a
shared input. Q/K/V, attention output, gated MLP inputs, and down projections
are wrapped with the released geometry. The MLP down path uses the fixed
Hadamard reparameterization.

The corresponding language backbone is resolved and installed by
`FlatQuant/pi05/`. Its value-cache transform is consumer-closed; deployment
validates that every backbone layer satisfies this contract.

### GR00T N1.7

For every DiT transformer block, the adapter wraps `attn1.to_q`,
`attn1.to_k`, `attn1.to_v`, `attn1.to_out[0]`, `ff.net[0].proj`, and
`ff.net[2]`. K/V share an input diagonal. Only `ff.net[2]` uses the fixed
Hadamard transform.

The language backbone integration is under `FlatQuant/grootn17/`.

## Source and checkpoint layout

`FlatQuant/vla_source_utils.py` restricts dynamically imported upstream code
to the bundled FlatQuant directory and these configurable roots:

```bash
export PILOT_VLA_MODELS_ROOT=/path/to/model/sources
export PILOT_MODEL_CHECKPOINT_ROOT=/path/to/checkpoints
```

Expected source subdirectories are:

```text
$PILOT_VLA_MODELS_ROOT/lerobot/src
$PILOT_VLA_MODELS_ROOT/Isaac-GR00T
$PILOT_VLA_MODELS_ROOT/Isaac-GR00T/external_dependencies/LIBERO
```

Prefer explicit checkpoint CLI arguments so evaluation does not depend on the
default local cache layout.

## Deployment contract

Deployment must install the same FlatQuant transform before rebuilding and
loading the PILOT action head. `pi05/apply.py` and `groot/apply.py` verify the
checkpoint format, model identifier, wrapper geometry, folded-linear count,
and backbone hash.

Both evaluation scripts use the upstream LIBERO loops. The π0.5 wrapper also disables video recording and periodically reclaims unused memory.

## Porting another model

A new adapter should provide:

1. a resolver for the action expert/head;
2. stable projection groups sharing each input diagonal;
3. a native one-observation calibration forward;
4. a FlatQuant backbone resolver and installer;
5. action-checkpoint metadata containing a unique model identifier, wrap
   arguments, and backbone provenance;
6. an apply function that reconstructs the exact wrapper geometry and rejects
   mismatches;
7. an evaluation integration that keeps the upstream environment loop.

Validate fake-quant output parity first. Add a native-kernel shape only after
the exact `(M, N, K)` geometry and output tolerance have been checked on the
target GPU.
