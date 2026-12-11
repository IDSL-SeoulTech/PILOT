from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

FLATQUANT_ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = FLATQUANT_ROOT.parent.parent
MODEL_CHECKPOINT_ROOT = Path(os.environ.get("PILOT_MODEL_CHECKPOINT_ROOT", WORKSPACE_ROOT / "Model_checkpoint")).expanduser().resolve()
VLA_MODELS_ROOT = Path(os.environ.get("PILOT_VLA_MODELS_ROOT", WORKSPACE_ROOT / "VLA_models")).expanduser().resolve()


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root)
        return True
    except ValueError:
        return False


def require_allowed_code_path(path: str | Path) -> Path:
    resolved = Path(path).expanduser().resolve()
    if not (_is_relative_to(resolved, FLATQUANT_ROOT) or _is_relative_to(resolved, VLA_MODELS_ROOT) or _is_relative_to(resolved, MODEL_CHECKPOINT_ROOT)):
        raise RuntimeError(
            f'code import path {resolved} is outside allowed roots: '
            f'{FLATQUANT_ROOT}, {VLA_MODELS_ROOT}, {MODEL_CHECKPOINT_ROOT}'
        )
    return resolved


def add_allowed_code_path(path: str | Path) -> Path:
    resolved = require_allowed_code_path(path)
    text = str(resolved)
    if text in sys.path:
        sys.path.remove(text)
    sys.path.insert(0, text)
    return resolved


def resolve_hf_cache_snapshot(repo_cache_dir: str | Path) -> Path:
    repo_dir = Path(repo_cache_dir).expanduser().resolve()
    require_allowed_code_path(repo_dir)
    if (repo_dir / 'config.json').exists():
        return repo_dir
    ref = repo_dir / 'refs' / 'main'
    if ref.exists():
        commit = ref.read_text(encoding='utf-8').strip()
        snapshot = repo_dir / 'snapshots' / commit
        if snapshot.exists():
            return snapshot.resolve()
    snapshots_dir = repo_dir / 'snapshots'
    if snapshots_dir.exists():
        snapshots = sorted(p for p in snapshots_dir.iterdir() if p.is_dir())
        if len(snapshots) == 1:
            return snapshots[0].resolve()
    raise FileNotFoundError(f'could not resolve Hugging Face cache snapshot under {repo_dir}')


def load_jsonl_rows(path: str | Path, max_samples: int | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).expanduser().resolve().open('r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if max_samples is not None and len(rows) >= int(max_samples):
                break
    if not rows:
        raise RuntimeError(f'no calibration rows loaded from {path}')
    return rows


def resolve_calib_jsonl_path(calib_jsonl: str | Path | None = None, calib_root: str | Path | None = None, *, model: str = "pi05") -> Path:
    if calib_jsonl:
        return Path(calib_jsonl).expanduser().resolve()
    if not calib_root:
        raise ValueError("provide --calib-jsonl or --calib-root")
    root = Path(calib_root).expanduser().resolve()
    candidates = []
    if str(model).lower().startswith("groot"):
        candidates.append(root / "gr00t_observations" / "calib_gr00t.jsonl")
    candidates.append(root / "calib.jsonl")
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"no calibration jsonl found under {root}; tried {[str(p) for p in candidates]}")
