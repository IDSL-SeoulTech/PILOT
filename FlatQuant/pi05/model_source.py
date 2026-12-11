from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from vla_source_utils import MODEL_CHECKPOINT_ROOT, VLA_MODELS_ROOT, add_allowed_code_path, resolve_hf_cache_snapshot

LEROBOT_SRC = VLA_MODELS_ROOT / 'lerobot' / 'src'
PI05_CACHE_REPO = MODEL_CHECKPOINT_ROOT / 'huggingface_hub_models' / 'models--lerobot--pi05_libero_finetuned'


def add_lerobot_source_to_path() -> None:
    add_allowed_code_path(LEROBOT_SRC)


def resolve_pi05_checkpoint(checkpoint_path: str | Path | None = None) -> Path:
    if checkpoint_path:
        return Path(checkpoint_path).expanduser().resolve()
    return resolve_hf_cache_snapshot(PI05_CACHE_REPO)


def load_pi05_policy(
    checkpoint_path: str | Path | None = None,
    *,
    device: str = 'cuda',
    strict: bool = True,
    compile_model: bool = False,
):
    add_lerobot_source_to_path()
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy

    ckpt = resolve_pi05_checkpoint(checkpoint_path)
    config = PreTrainedConfig.from_pretrained(str(ckpt), local_files_only=True)
    config.device = str(device)
    if hasattr(config, 'compile_model'):
        config.compile_model = bool(compile_model)
    policy = PI05Policy.from_pretrained(str(ckpt), config=config, strict=bool(strict), local_files_only=True)
    policy.to(device)
    policy.eval()
    return policy, ckpt


def load_pi05_preprocessor(policy: Any, checkpoint_path: str | Path, *, device: str):
    add_lerobot_source_to_path()
    from lerobot.policies.factory import make_pre_post_processors

    preprocessor, _postprocessor = make_pre_post_processors(
        policy.config,
        pretrained_path=str(checkpoint_path),
        preprocessor_overrides={'device_processor': {'device': str(device)}},
    )
    return preprocessor


def image_to_chw_float(path: str | Path) -> torch.Tensor:
    from PIL import Image
    import numpy as np

    image = Image.open(Path(path).expanduser()).convert('RGB')
    array = np.asarray(image, dtype='float32') / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).contiguous()


def libero_state_from_hdf5(row: dict[str, Any]) -> torch.Tensor:
    # Self-contained rows inline the 8-D state as `state_vec` (bit-exact extraction of the
    # HDF5 read below); prefer it so the source LIBERO demo tree is not required at load.
    if row.get('state_vec') is not None:
        return torch.as_tensor(row['state_vec'], dtype=torch.float32)
    required = ('source_hdf5', 'demo_key', 'frame_index')
    missing = [key for key in required if key not in row]
    if missing:
        raise ValueError(
            'cannot build pi0.5 LIBERO state without ' + ', '.join(missing) +
            '; standalone calibration rows must provide source_hdf5, demo_key, and frame_index'
        )

    import h5py

    hdf5_path = Path(row['source_hdf5']).expanduser()
    with h5py.File(hdf5_path, 'r') as handle:
        obs = handle['data'][str(row['demo_key'])]['obs']
        frame_index = int(row['frame_index'])
        ee_pos = torch.as_tensor(obs['ee_pos'][frame_index], dtype=torch.float32)
        ee_ori = torch.as_tensor(obs['ee_ori'][frame_index], dtype=torch.float32)
        gripper = torch.as_tensor(obs['gripper_states'][frame_index], dtype=torch.float32)
    return torch.cat((ee_pos, ee_ori, gripper), dim=0)


def build_pi05_raw_observation(row: dict[str, Any]) -> dict[str, Any]:
    text = str(row.get('text') or row.get('task') or row.get('task_name') or '').replace('_', ' ')
    if not text:
        raise ValueError('calibration row has no text/task field')
    image1 = image_to_chw_float(row['image'])
    image2_path = row.get('image2') or row.get('wrist_image') or row['image']
    image2 = image_to_chw_float(image2_path)
    return {
        'observation.images.image': image1,
        'observation.images.image2': image2,
        'observation.state': libero_state_from_hdf5(row),
        'task': text,
    }


def build_pi05_processed_observation(policy: Any, preprocessor: Any, row: dict[str, Any]) -> dict[str, torch.Tensor]:
    raw = build_pi05_raw_observation(row)
    return preprocessor(raw)
