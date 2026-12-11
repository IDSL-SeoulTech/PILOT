"""Install the bundled FlatQuant W4A4 LLM backbone for pi0.5."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

_PILOT_ROOT = Path(__file__).resolve().parents[2]
_FLATQUANT_ROOT = Path(__file__).resolve().parents[1]


def _load_module(name: str, path: Path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _required_state_path(state_path: str) -> Path:
    if not str(state_path).strip():
        raise ValueError(f"FlatQuant requires a calibrated --backbone/--backbone-transforms state")
    path = Path(state_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"FlatQuant backbone state does not exist: {path}")
    return path


def install_backbone(policy: Any, state_path: str, device: str) -> dict:
    """Restore and reparameterize a consumer-closed FlatQuant LLM state."""
    state_file = _required_state_path(state_path)
    if str(_FLATQUANT_ROOT) not in sys.path:
        # llm_w4a4.py imports the repository-unique top-level transform helpers.
        # The entry module itself is still loaded by file, never as pi05.llm_w4a4.
        sys.path.insert(0, str(_FLATQUANT_ROOT))
    fq = _load_module(
        "_pilot_flatquant_pi05_llm",
        _FLATQUANT_ROOT / "pi05" / "llm_w4a4.py",
    )
    report = fq.apply_flatquant_pi05_llm_transform_w4a4(
        policy,
        matrix_path=state_file,
        strict=True,
    )
    closure = dict(report.get("consumer_closure") or {})
    mode = str(report.get("vcache_mode", ""))
    expected_mode = str(fq.PI05_VCACHE_MODE_CONSUMER_CLOSED)
    num_layers = int(report.get("num_layers", 0))
    closed_layers = int(closure.get("closed_layers", 0))
    if mode != expected_mode:
        raise RuntimeError(
            f"FlatQuant pi0.5 state has an unsupported V-cache contract: "
            f"mode={mode!r}, closure={closure}"
        )
    if not bool(closure.get("closed", False)):
        raise RuntimeError(
            "FlatQuant pi0.5 state is not consumer-closed: "
            f"mode={mode!r}, closure={closure}"
        )
    if num_layers <= 0 or closed_layers != num_layers:
        raise RuntimeError(
            "FlatQuant pi0.5 consumer closure is incomplete: "
            f"closed_layers={closed_layers}, backbone_layers={num_layers}"
        )
    load_report = dict(report.get("transform_state") or {})
    eval_report = dict(report.get("eval_state") or {})
    if not bool(eval_report.get("eval_state_valid", False)):
        raise RuntimeError(f"FlatQuant pi0.5 eval state was not validated: {eval_report}")
    return {
        "method": "flatquant",
        "state_path": str(state_file),
        "num_layers": num_layers,
        "matched_linears": int(report.get("matched_count", 0)),
        "loaded_modules": int(
            load_report.get("loaded_modules", load_report.get("num_modules", 0))
        ),
        "vcache_mode": mode,
        "consumer_closed_layers": closed_layers,
        "vcache_condition_max": closure.get("vcache_condition_max"),
    }

