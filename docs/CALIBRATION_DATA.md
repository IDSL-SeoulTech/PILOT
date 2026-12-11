# Calibration data

PILOT reads newline-delimited JSON objects. Paths may be absolute or relative
to the process working directory. Calibration observations and upstream
LIBERO datasets are not included in this artifact.

Use `--calib-jsonl FILE` directly, or `--calib-root DIR`. For pi0.5 the latter
resolves `DIR/calib.jsonl`. For GR00T it first tries
`DIR/gr00t_observations/calib_gr00t.jsonl`, then `DIR/calib.jsonl`.

## pi0.5 rows

A self-contained row contains:

- `text`, `task`, or `task_name`: language instruction;
- `image`: base-camera RGB image path;
- `image2` or `wrist_image`: wrist-camera RGB image path; defaults to `image`;
- `state_vec`: inline eight-dimensional `[x, y, z, roll, pitch, yaw, gripper...]`
  state.

Instead of `state_vec`, a row may reference the source LIBERO demonstration:

- `source_hdf5`: HDF5 path;
- `demo_key`: demonstration key below `data/`;
- `frame_index`: frame index.

The loader reads `ee_pos`, `ee_ori`, and `gripper_states` from that frame.

Example:

```json
{"text":"put the black bowl on the plate","image":"/data/base.png","image2":"/data/wrist.png","state_vec":[0.1,0.2,0.3,0.0,0.0,0.0,0.04,-0.04]}
```

## GR00T N1.7 rows

The preferred self-contained form contains:

- `text`, `task`, or `task_name`: language instruction;
- `gr00t_observation_npz`: NPZ path.

The NPZ contains:

- `image`: base-camera `uint8` RGB array;
- optional `wrist_image`: wrist-camera array, otherwise `image` is reused;
- scalar state arrays named `x`, `y`, `z`, `roll`, `pitch`, `yaw`, and
  `gripper`.

Example:

```json
{"text":"put the black bowl on the plate","gr00t_observation_npz":"/data/groot_obs_000.npz"}
```

Alternatively, provide `image`, optional `image2`/`wrist_image`,
`source_hdf5`, `demo_key`, and `frame_index`. The scalar state is reconstructed
from the LIBERO HDF5 fields.

## Sampling rules

- Use model-native observations and preprocessing.
- Use one observation per policy call.
- Keep the complete native denoising trajectory.
- Keep calibration ordering fixed and record the random seed.
- The released scripts default to at most 128 rows.

The manifest examples in `examples/manifests/` contain placeholders only.
