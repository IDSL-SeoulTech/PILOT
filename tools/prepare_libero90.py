"""Build the two calibration manifests from the local LIBERO-90 HDF5 demos."""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np
from PIL import Image


def prepare(root: Path, output: Path, selection: Path) -> None:
    samples = [json.loads(s) for s in selection.read_text().splitlines() if s.strip()]
    if len({(r['source_file'], r['demo_key']) for r in samples}) != len(samples):
        raise ValueError('A trajectory occurs more than once in the selection.')
    missing = sorted({r['source_file'] for r in samples if not (root / r['source_file']).is_file()})
    if missing:
        raise FileNotFoundError(f'{len(missing)} required HDF5 files missing from {root}. First missing file: {missing[0]}')
    output = output.resolve()
    assets = output / 'observations'
    assets.mkdir(parents=True, exist_ok=True)
    manifests = {'groot': [], 'pi05': []}
    for i, row in enumerate(samples):
        j = row['frame_index']
        with h5py.File(root / row['source_file'], 'r') as file:
            obs = file['data'][row['demo_key']]['obs']
            images = [Image.fromarray(np.ascontiguousarray(obs[key][j][::-1, ::-1])) for key in
                      ('agentview_rgb', 'eye_in_hand_rgb')]
            xyz, rpy, gripper = [np.asarray(obs[key][j], dtype=np.float32).reshape(-1) for key in
                                 ('ee_pos', 'ee_ori', 'gripper_states')]
        paths = [assets / f'{i:03d}_{camera}.png' for camera in ('base', 'wrist')]
        for path, img in zip(paths, images):
            img.save(path)
        state = np.concatenate([xyz, rpy, gripper])
        manifests['pi05'].append(dict(text=row['text'], image=str(paths[0]), image2=str(paths[1]),
                                      state_vec=state.tolist()))
        npz = assets / f'{i:03d}_groot.npz'
        views = [np.asarray(img.resize((256, 256), Image.Resampling.BILINEAR)) for img in images]
        scalars = dict(zip(('x', 'y', 'z', 'roll', 'pitch', 'yaw'), state[:6]))
        np.savez_compressed(npz, image=views[0], wrist_image=views[1], gripper=gripper, **scalars)
        manifests['groot'].append(dict(text=row['text'], gr00t_observation_npz=str(npz)))
    for model, rows in manifests.items():
        path = output / f'{model}.jsonl'
        path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
        print(f'{path} ({len(rows)} observations)')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--libero90', type=Path, required=True, help='Directory containing the LIBERO-90 *_demo.hdf5 files')
    parser.add_argument('--out', type=Path, required=True, help='Directory for generated manifests and observations')
    args = parser.parse_args()
    prepare(args.libero90, args.out, Path(__file__).resolve().parents[1] / 'configs/libero90_seed142.jsonl')
