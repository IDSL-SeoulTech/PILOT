from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from vla_source_utils import MODEL_CHECKPOINT_ROOT, VLA_MODELS_ROOT, add_allowed_code_path

GROOT_SRC = VLA_MODELS_ROOT / 'Isaac-GR00T'
GROOT_LIBERO_SRC = GROOT_SRC / 'external_dependencies' / 'LIBERO'
GROOT_CACHE_ROOT = MODEL_CHECKPOINT_ROOT / 'huggingface_hub_models' / 'models--nvidia--GR00T-N1.7-LIBERO'


def add_groot_source_to_path() -> None:
    add_allowed_code_path(GROOT_SRC)


def add_groot_libero_source_to_path() -> None:
    add_allowed_code_path(GROOT_LIBERO_SRC)


def resolve_groot_checkpoint(libero_variant: str = 'libero_spatial', model_path: str | Path | None = None) -> Path:
    if model_path:
        return Path(model_path).expanduser().resolve()
    path = (GROOT_CACHE_ROOT / str(libero_variant)).resolve()
    if not path.exists():
        raise FileNotFoundError(f'GR00T checkpoint not found: {path}')
    return path


def load_groot_policy(
    model_path: str | Path | None = None,
    *,
    libero_variant: str = 'libero_spatial',
    device: str = 'cuda:0',
    strict: bool = True,
):
    add_groot_source_to_path()
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.policy.gr00t_policy import Gr00tPolicy

    ckpt = resolve_groot_checkpoint(libero_variant=libero_variant, model_path=model_path)
    policy = Gr00tPolicy(
        embodiment_tag=EmbodimentTag.LIBERO_PANDA,
        model_path=str(ckpt),
        device=device,
        strict=bool(strict),
    )
    return policy, ckpt


def image_to_uint8_hwt(path: str | Path) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(Path(path).expanduser()).convert('RGB'), dtype=np.uint8)


def _state_value_to_bt(value: np.ndarray) -> np.ndarray:
    array = np.asarray(value, dtype=np.float32)
    return array.reshape(1, 1, -1)


def libero_observation_from_npz(row: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    npz_path = Path(row['gr00t_observation_npz']).expanduser().resolve()
    with np.load(str(npz_path), allow_pickle=True) as data:
        image = np.asarray(data['image'], dtype=np.uint8)
        wrist = np.asarray(data['wrist_image'] if 'wrist_image' in data.files else data['image'], dtype=np.uint8)
        state = {
            key: _state_value_to_bt(data[key])
            for key in ('x', 'y', 'z', 'roll', 'pitch', 'yaw', 'gripper')
            if key in data.files
        }
    return image, wrist, state


def libero_scalar_state_from_hdf5(row: dict[str, Any]) -> dict[str, np.ndarray]:
    required = ('source_hdf5', 'demo_key', 'frame_index')
    missing = [key for key in required if key not in row]
    if missing:
        raise ValueError(
            'cannot build GR00T LIBERO state without ' + ', '.join(missing) +
            '; standalone calibration rows must provide source_hdf5, demo_key, and frame_index'
        )

    import h5py

    if not str(row.get('source_hdf5') or '').strip():
        raise ValueError(
            'cannot build GR00T LIBERO state from HDF5 because source_hdf5 is empty; '
            'provide gr00t_observation_npz or a non-empty source_hdf5'
        )
    frame_idx = int(row['frame_index'])
    with h5py.File(str(Path(row['source_hdf5']).expanduser().resolve()), 'r') as handle:
        obs = handle['data'][str(row['demo_key'])]['obs']
        ee_pos = np.asarray(obs['ee_pos'][frame_idx], dtype=np.float32)
        ee_ori = np.asarray(obs['ee_ori'][frame_idx], dtype=np.float32)
        gripper = np.asarray(obs['gripper_states'][frame_idx], dtype=np.float32)
    return {
        'x': ee_pos[0:1].reshape(1, 1, 1),
        'y': ee_pos[1:2].reshape(1, 1, 1),
        'z': ee_pos[2:3].reshape(1, 1, 1),
        'roll': ee_ori[0:1].reshape(1, 1, 1),
        'pitch': ee_ori[1:2].reshape(1, 1, 1),
        'yaw': ee_ori[2:3].reshape(1, 1, 1),
        'gripper': gripper.reshape(1, 1, -1),
    }


def build_groot_observation(policy: Any, row: dict[str, Any]) -> dict[str, Any]:
    text = str(row.get('text') or row.get('task') or row.get('task_name') or '').replace('_', ' ')
    if not text:
        raise ValueError('calibration row has no text/task field')
    if row.get('gr00t_observation_npz'):
        image, wrist, scalar_state = libero_observation_from_npz(row)
    else:
        image = image_to_uint8_hwt(row['image'])
        wrist = image_to_uint8_hwt(row.get('image2') or row.get('wrist_image') or row['image'])
        scalar_state = libero_scalar_state_from_hdf5(row)

    video = {}
    for key in policy.modality_configs['video'].modality_keys:
        src = wrist if 'wrist' in key or 'eye' in key else image
        video[key] = src[None, None, ...]

    state = {}
    for key in policy.modality_configs['state'].modality_keys:
        state[key] = scalar_state.get(key, np.zeros((1, 1, 1), dtype=np.float32))

    language = {}
    for key in policy.modality_configs['language'].modality_keys:
        language[key] = [[text]]

    return {'video': video, 'state': state, 'language': language}
