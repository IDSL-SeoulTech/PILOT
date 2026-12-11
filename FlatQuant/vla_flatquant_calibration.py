from __future__ import annotations

import gc
import json
import math
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch
from torch import nn

from vla_flatquant_transforms import init_diag_scales, save_flatquant_transform_state, set_transform_ori_mode
from vla_llm_fake_quant import FlatQuantW4A4Args


class _StopForward(RuntimeError):
    pass


def _tensor_to_device(value: Any, device: torch.device) -> Any:
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, tuple):
        return tuple(_tensor_to_device(v, device) for v in value)
    if isinstance(value, list):
        return [_tensor_to_device(v, device) for v in value]
    if isinstance(value, dict):
        return {k: _tensor_to_device(v, device) for k, v in value.items()}
    return value


def _detach_to_cpu(value: Any) -> Any:
    if torch.is_tensor(value):
        return value.detach().cpu()
    if isinstance(value, tuple):
        return tuple(_detach_to_cpu(v) for v in value)
    if isinstance(value, list):
        return [_detach_to_cpu(v) for v in value]
    if isinstance(value, dict):
        return {k: _detach_to_cpu(v) for k, v in value.items()}
    return value


def _detach_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
    out = {}
    has_past_key_value = "past_key_value" in kwargs
    has_past_key_values = "past_key_values" in kwargs
    has_use_cache = "use_cache" in kwargs
    for key, value in kwargs.items():
        if key in {"past_key_value", "past_key_values", "use_cache"}:
            continue
        out[key] = _detach_to_cpu(value)
    if has_past_key_value:
        out["past_key_value"] = None
    if has_past_key_values:
        out["past_key_values"] = None
    if has_use_cache:
        out["use_cache"] = False
    return out


def _first_tensor_output(output: Any) -> torch.Tensor:
    if torch.is_tensor(output):
        return output
    if isinstance(output, (tuple, list)) and output and torch.is_tensor(output[0]):
        return output[0]
    raise TypeError(f"decoder layer returned unsupported output type: {type(output)!r}")


def _sample_call_args_kwargs(
    sample: dict[str, Any],
    hidden_states: torch.Tensor,
    device: torch.device,
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    args = tuple(_tensor_to_device(sample.get("args", ()), device))
    kwargs = dict(_tensor_to_device(sample.get("kwargs", {}), device))
    location = sample.get("hidden_state_location")
    if location is None:
        location = "args0" if args else "kwargs" if "hidden_states" in kwargs else "legacy"
    if location == "args0":
        args = (hidden_states, *args[1:]) if args else (hidden_states,)
    elif location == "kwargs":
        kwargs["hidden_states"] = hidden_states
    elif location == "legacy":
        args = (hidden_states,)
    else:
        raise ValueError(f"unsupported hidden_state_location={location!r}")
    return args, kwargs


def _next_layer_sample(sample: dict[str, Any], hidden_states: torch.Tensor) -> dict[str, Any]:
    return {
        "hidden_states": hidden_states,
        "args": sample.get("args", ()),
        "kwargs": sample.get("kwargs", {}),
        "hidden_state_location": sample.get("hidden_state_location"),
    }


def _batch_context_signature(value: Any) -> Any:
    """Signature for the per-sample context (everything but the batch data).

    A tensor with a leading singleton (``shape[0] == 1``) is *batchable*: it is
    concatenated per-sample at forward time, so only its shape needs to match.
    Any other tensor is *shared* across the batch, so its full value must match
    for two samples to be batched together (e.g. ``cache_position``). Non-tensors
    must compare equal. Samples only batch when these signatures are identical,
    which keeps a batched forward numerically identical to per-sample forwards.
    """
    if torch.is_tensor(value):
        if value.dim() >= 1 and value.shape[0] == 1:
            return ("batch", tuple(value.shape), str(value.dtype))
        return ("shared", tuple(value.shape), str(value.dtype),
                value.detach().to(torch.float64).cpu().contiguous().numpy().tobytes())
    if isinstance(value, (tuple, list)):
        return (type(value).__name__, tuple(_batch_context_signature(v) for v in value))
    if isinstance(value, dict):
        return ("dict", tuple((k, _batch_context_signature(value[k])) for k in sorted(value)))
    return ("scalar", repr(value))


def _sample_batch_key(sample: dict[str, Any]) -> Any:
    hs = sample["hidden_states"]
    seq_len = int(hs.shape[1]) if hs.dim() >= 2 else -1
    location = sample.get("hidden_state_location")
    args = list(sample.get("args", ()) or ())
    if location == "args0" and args:
        args = args[1:]
    kwargs = {k: v for k, v in dict(sample.get("kwargs", {}) or {}).items() if k != "hidden_states"}
    return (seq_len, location, _batch_context_signature(args), _batch_context_signature(kwargs))


def _group_batches(samples: list[dict[str, Any]], cali_bsz: int) -> list[list[int]]:
    """Length/context-bucketed batches of sample indices (order-preserving).

    Samples sharing an identical batch key are grouped, then split into chunks of
    at most ``cali_bsz``. ``cali_bsz <= 1`` yields one index per batch, exactly
    reproducing the per-sample path.
    """
    step = max(1, int(cali_bsz))
    if step == 1:
        return [[i] for i in range(len(samples))]
    buckets: dict[Any, list[int]] = {}
    order: list[Any] = []
    for i, sample in enumerate(samples):
        key = _sample_batch_key(sample)
        if key not in buckets:
            buckets[key] = []
            order.append(key)
        buckets[key].append(i)
    batches: list[list[int]] = []
    for key in order:
        idxs = buckets[key]
        for j in range(0, len(idxs), step):
            batches.append(idxs[j:j + step])
    return batches


def _merge_batch_value(vals: list[Any]) -> Any:
    v0 = vals[0]
    if torch.is_tensor(v0):
        if (v0.dim() >= 1 and v0.shape[0] == 1
                and all(torch.is_tensor(v) and v.shape == v0.shape for v in vals)):
            return torch.cat(vals, dim=0)
        return v0
    if isinstance(v0, tuple):
        return tuple(_merge_batch_value([v[i] for v in vals]) for i in range(len(v0)))
    if isinstance(v0, list):
        return [_merge_batch_value([v[i] for v in vals]) for i in range(len(v0))]
    return v0


def _stack_batch_call(
    samples: list[dict[str, Any]],
    idxs: list[int],
    device: torch.device,
    dtype: torch.dtype | None,
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """Build a single batched (args, kwargs) call for the sample indices in ``idxs``.

    Batchable tensors (leading singleton) are concatenated along dim 0 so each row
    keeps its own context; shared tensors are taken from the first sample (the batch
    key guarantees they are identical). A single-index batch is identical to the
    per-sample call path.
    """
    per_calls = []
    for i in idxs:
        sample = samples[i]
        hidden = _maybe_cast_floating(sample["hidden_states"].to(device), dtype)
        call_args, call_kwargs = _sample_call_args_kwargs(sample, hidden, device)
        per_calls.append(
            (
                _cast_floating_tree(call_args, dtype),
                _cast_floating_tree(call_kwargs, dtype),
            )
        )
    args0, kwargs0 = per_calls[0]
    merged_args = tuple(_merge_batch_value([pc[0][j] for pc in per_calls]) for j in range(len(args0)))
    merged_kwargs = {k: _merge_batch_value([pc[1][k] for pc in per_calls]) for k in kwargs0}
    return merged_args, merged_kwargs


def capture_first_layer_inputs(
    language_model: nn.Module,
    sample_fns: Sequence[Callable[[], Any]],
    *,
    max_samples: int,
) -> list[dict[str, Any]]:
    layers = language_model.layers
    original = layers[0]
    captured: list[dict[str, Any]] = []

    class Catcher(nn.Module):
        def __init__(self, module: nn.Module) -> None:
            super().__init__()
            self.module = module

        def __getattr__(self, name: str) -> Any:
            try:
                return super().__getattr__(name)
            except AttributeError as exc:
                module = self._modules.get("module")
                if module is not None and hasattr(module, name):
                    return getattr(module, name)
                raise exc

        def forward(self, *args: Any, **kwargs: Any) -> torch.Tensor:
            hidden_states = args[0] if args else kwargs.get("hidden_states")
            if not torch.is_tensor(hidden_states):
                raise TypeError("could not capture hidden_states from first decoder layer call")
            clean_args = _detach_to_cpu(tuple(args))
            clean_kwargs = _detach_kwargs(kwargs)
            output = self.module(*args, **kwargs)
            captured.append({
                "hidden_states": hidden_states.detach().cpu(),
                "args": clean_args,
                "kwargs": clean_kwargs,
                "hidden_state_location": "args0" if args else "kwargs",
                "output": _first_tensor_output(output).detach().cpu(),
            })
            raise _StopForward()

    layers[0] = Catcher(original)
    set_transform_ori_mode(original, True)
    try:
        with torch.no_grad():
            for fn in sample_fns[: int(max_samples)]:
                try:
                    fn()
                except _StopForward:
                    pass
                if len(captured) >= int(max_samples):
                    break
    finally:
        set_transform_ori_mode(original, False)
        layers[0] = original
    if not captured:
        raise RuntimeError("FlatQuant calibration captured no first-layer inputs")
    return captured


def capture_or_load_first_layer_inputs(
    language_model: nn.Module,
    sample_fns: Sequence[Callable[[], Any]],
    *,
    max_samples: int,
    cache_path: str | Path | None = None,
    cache_metadata: Mapping[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Capture first-layer inputs, or reuse a cached capture if ``cache_path`` exists.

    The capture (running the full VLM up to layer 0 for every sample) is the slow
    part of pi0.5 startup, so caching lets a resume/rerun skip it. The cache is tied
    to the exact model + calibration rows + max_samples + seed; use a fresh path when
    any of those change.
    """
    expected_samples = min(int(max_samples), len(sample_fns))
    expected_metadata = (
        json.loads(json.dumps(dict(cache_metadata), sort_keys=True))
        if cache_metadata is not None
        else None
    )
    if cache_path is not None and expected_metadata is None:
        raise ValueError(
            "FlatQuant capture cache requires fingerprint metadata"
        )
    if cache_path is not None and Path(cache_path).exists():
        path = Path(cache_path)
        try:
            payload = torch.load(path, map_location="cpu", weights_only=False)
        except TypeError:
            payload = torch.load(path, map_location="cpu")
        if not isinstance(payload, dict) or payload.get("format") != "flatquant_first_layer_capture_v2":
            raise RuntimeError(f"capture cache {path} is unversioned; use a fresh cache path")
        captured = payload.get("captured")
        stored_metadata = payload.get("metadata")
        if stored_metadata != expected_metadata:
            raise RuntimeError(
                f"capture cache {path} provenance mismatch: "
                f"stored={stored_metadata!r} expected={expected_metadata!r}"
            )
        if not isinstance(captured, list) or not captured:
            raise RuntimeError(f"capture cache {path} is empty or malformed")
        if len(captured) != expected_samples:
            raise RuntimeError(
                f"capture cache {path} contains {len(captured)} samples, "
                f"expected exactly {expected_samples}"
            )
        return captured, {
            "capture_cache": "hit",
            "path": str(path),
            "num_samples": len(captured),
            "format": "flatquant_first_layer_capture_v2",
            "metadata": stored_metadata,
        }
    captured = capture_first_layer_inputs(language_model, sample_fns, max_samples=int(max_samples))
    if cache_path is not None:
        path = Path(cache_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        clean_captured = [_detach_to_cpu(sample) for sample in captured]
        payload = {
            "format": "flatquant_first_layer_capture_v2",
            "metadata": expected_metadata,
            "captured": clean_captured,
        }
        torch.save(payload, path)
        return captured, {
            "capture_cache": "saved",
            "path": str(path),
            "num_samples": len(captured),
            "format": "flatquant_first_layer_capture_v2",
            "metadata": expected_metadata,
        }
    return captured, {"capture_cache": "off", "num_samples": len(captured)}


def load_resume_checkpoint(
    language_model: nn.Module,
    resume_from: str | Path,
    *,
    expected_model: str | None = None,
    strict: bool = True,
) -> dict[str, Any]:
    """Load a transform checkpoint to continue calibration and decide where to resume.

    Loads the saved (unfolded, still-trainable) transforms into the freshly wrapped
    ``language_model`` and inspects the checkpoint's progress metadata:

    - incomplete checkpoint (crashed/partial) -> resume the remaining layers fresh
      (``warm_start=False``); the already-done layers are preserved and only
      forward-propagated to reconstruct the next layer's input.
    - complete checkpoint -> warm-start every layer from its loaded best-epoch state
      (``warm_start=True``) so extra epochs refine rather than restart from random.

    Returns a dict with ``start_layer`` and ``warm_start`` plus the load report.
    """
    from vla_flatquant_transforms import load_flatquant_transform_state, read_flatquant_transform_metadata

    load_report = load_flatquant_transform_state(language_model, resume_from, strict=strict, expected_model=expected_model)
    metadata = read_flatquant_transform_metadata(resume_from)
    num_layers = len(language_model.layers)
    done = int(metadata.get("end_layer", metadata.get("calibrated_layers", 0)))
    done = max(0, min(done, num_layers))
    if done >= num_layers:
        start_layer, warm_start = 0, True
    else:
        start_layer, warm_start = done, False
    return {
        "start_layer": int(start_layer),
        "warm_start": bool(warm_start),
        "done_layers": int(done),
        "num_layers": int(num_layers),
        "load_report": load_report,
    }




def validate_first_layer_replay(
    language_model: nn.Module,
    captured: list[dict[str, Any]],
    *,
    device: str,
    tolerance: float = 1e-4,
) -> dict[str, Any]:
    if not captured:
        raise RuntimeError("cannot validate empty first-layer capture")
    device_obj = torch.device(device if str(device).startswith("cuda") and torch.cuda.is_available() else "cpu")
    layer = language_model.layers[0].to(device_obj)
    set_transform_ori_mode(layer, True)
    max_abs = 0.0
    max_mse = 0.0
    try:
        with torch.no_grad():
            for sample in captured:
                x = sample["hidden_states"].to(device_obj)
                call_args, call_kwargs = _sample_call_args_kwargs(sample, x, device_obj)
                expected = sample["output"].to(device_obj)
                actual = _first_tensor_output(layer(*call_args, **call_kwargs))
                diff = (actual.float() - expected.float()).abs()
                max_abs = max(max_abs, float(diff.max().detach().cpu()))
                max_mse = max(max_mse, float(torch.mean(diff.pow(2)).detach().cpu()))
    finally:
        set_transform_ori_mode(layer, False)
        language_model.layers[0] = layer.cpu()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if max_abs > float(tolerance):
        raise RuntimeError(f"first LLM layer replay mismatch: max_abs={max_abs:.6g} tolerance={float(tolerance):.6g}")
    return {"max_abs": max_abs, "max_mse": max_mse, "tolerance": float(tolerance), "samples": len(captured)}

def _collect_named_parameters(layer: nn.Module, needles: tuple[str, ...]) -> list[nn.Parameter]:
    params: list[nn.Parameter] = []
    for name, param in layer.named_parameters():
        if any(needle in name for needle in needles):
            param.requires_grad = True
            params.append(param)
    return params


def build_flatquant_optimizer_groups(layer: nn.Module, args: FlatQuantW4A4Args, *, lr: float) -> tuple[list[dict[str, Any]], list[str]]:
    for _name, param in layer.named_parameters():
        param.requires_grad = False
    groups: list[dict[str, Any]] = []
    names: list[str] = []
    # Match the upstream FlatQuant labelling: the Kronecker/orthogonal matrices
    # ("trans.linear") and the SmoothQuant-style per-channel scale ("trans.diag_scale")
    # are reported as separate groups, both trained at `lr` (clips use lr*10).
    linear_params = _collect_named_parameters(layer, ("trans.linear",))
    if linear_params:
        groups.append({"params": linear_params, "lr": float(lr)})
        names.append("trans.linear")
    diag_params = _collect_named_parameters(layer, ("diag_scale",))
    if diag_params:
        groups.append({"params": diag_params, "lr": float(lr)})
        names.append("trans.diag_scale")
    if bool(args.lwc):
        params = _collect_named_parameters(layer, ("clip_factor_w",))
        if params:
            groups.append({"params": params, "lr": float(lr) * 10.0})
            names.append("clip_factor_w")
    elif any("clip_factor_w" in name for name, _p in layer.named_parameters()):
        raise RuntimeError("clip_factor_w parameters exist while lwc=False")
    if bool(args.lac):
        params = _collect_named_parameters(layer, ("clip_factor_a",))
        if params:
            groups.append({"params": params, "lr": float(lr) * 10.0})
            names.append("clip_factor_a")
    elif any("clip_factor_a" in name for name, _p in layer.named_parameters()):
        raise RuntimeError("clip_factor_a parameters exist while lac=False")
    bad = [name for name, param in layer.named_parameters() if param.requires_grad and not ("trans" in name or "clip_factor_w" in name or "clip_factor_a" in name)]
    if bad:
        raise RuntimeError(f"base parameters unexpectedly trainable: {bad[:3]}")
    missed = [name for name, param in layer.named_parameters()
              if "trans" in name and param.numel() > 0 and not param.requires_grad]
    if missed:
        raise RuntimeError(f"transform parameters left out of every optimizer group: {missed[:3]}")
    return groups, names


def _trainable_transform_params(layer: nn.Module) -> list[nn.Parameter]:
    # Preserve the wrapper's versioned parameterization and clipping configuration.
    # Constructing default args here misclassifies log-positive checkpoints and can
    # request clip parameters that the actual wrapper intentionally does not have.
    args = getattr(getattr(layer, "self_attn", None), "args", None)
    if args is None:
        args = getattr(getattr(layer, "mlp", None), "args", None)
    groups, _names = build_flatquant_optimizer_groups(
        layer, args or FlatQuantW4A4Args(), lr=1e-5
    )
    return [param for group in groups for param in group["params"]]


def _is_transform_calib_key(key: str) -> bool:
    return "trans" in key or "clip_factor_w" in key or "clip_factor_a" in key


def _assert_finite_transform_state(layer: nn.Module, *, context: str) -> None:
    bad: list[str] = []
    for name, value in layer.state_dict().items():
        if (
            _is_transform_calib_key(name)
            and value.dtype.is_floating_point
            and not torch.isfinite(value).all()
        ):
            bad.append(name)
    if bad:
        raise FloatingPointError(
            f"non-finite FlatQuant transform state at {context}: {bad[:3]}"
        )


def _snapshot_transform_state(layer: nn.Module) -> dict[str, torch.Tensor]:
    _assert_finite_transform_state(layer, context="snapshot")
    return {
        key: value.detach().cpu().clone()
        for key, value in layer.state_dict().items()
        if _is_transform_calib_key(key)
    }


def _restore_transform_state(layer: nn.Module, state: dict[str, torch.Tensor]) -> None:
    result = layer.load_state_dict(state, strict=False)
    missing_transform_keys = [key for key in result.missing_keys if _is_transform_calib_key(key)]
    if missing_transform_keys or result.unexpected_keys:
        raise RuntimeError(
            "failed to restore best FlatQuant transform state: "
            f"missing={missing_transform_keys[:3]} unexpected={list(result.unexpected_keys)[:3]}"
        )


def _save_param_dtypes(layer: nn.Module) -> dict[str, torch.dtype]:
    return {name: param.dtype for name, param in layer.named_parameters()}


def _restore_param_dtypes(layer: nn.Module, dtype_dict: dict[str, torch.dtype]) -> None:
    for name, param in layer.named_parameters():
        if name in dtype_dict:
            param.data = param.data.to(dtype=dtype_dict[name])


def _maybe_cast_floating(value: torch.Tensor, dtype: torch.dtype | None) -> torch.Tensor:
    if dtype is not None and torch.is_floating_point(value):
        return value.to(dtype=dtype)
    return value


def _cast_floating_tree(value: Any, dtype: torch.dtype | None) -> Any:
    """Cast floating decoder inputs together; keep bool/integer masks unchanged."""
    if torch.is_tensor(value):
        return _maybe_cast_floating(value, dtype)
    if isinstance(value, tuple):
        return tuple(_cast_floating_tree(v, dtype) for v in value)
    if isinstance(value, list):
        return [_cast_floating_tree(v, dtype) for v in value]
    if isinstance(value, dict):
        return {k: _cast_floating_tree(v, dtype) for k, v in value.items()}
    return value


def calibrate_language_model_transforms(
    language_model: nn.Module,
    captured: list[dict[str, Any]],
    *,
    output_path: str | Path,
    epochs: int = 1,
    lr: float = 1e-5,
    device: str = "cuda",
    dtype: torch.dtype | None = None,
    log_every: int = 1,
    metadata: dict[str, Any] | None = None,
    flatquant_args: FlatQuantW4A4Args | None = None,
    start_layer: int = 0,
    capture_tolerance: float = 1e-4,
    warm_start: bool = False,
    cali_bsz: int = 1,
) -> dict[str, Any]:
    args = flatquant_args or FlatQuantW4A4Args()
    cali_bsz = max(1, int(cali_bsz))
    device_obj = torch.device(device if str(device).startswith("cuda") and torch.cuda.is_available() else "cpu")
    replay_report = validate_first_layer_replay(language_model, captured, device=str(device_obj), tolerance=float(capture_tolerance))
    loss_fn = nn.MSELoss()
    samples = captured
    layer_reports = []
    num_layers = len(language_model.layers)
    start_layer = max(0, int(start_layer or 0))
    if start_layer >= num_layers:
        raise ValueError(f"start_layer={start_layer} is outside language_model.layers length {num_layers}")
    train_layers = num_layers - start_layer
    end_layer = min(num_layers, start_layer + train_layers)

    def save_progress(completed_end_layer: int) -> dict[str, Any]:
        completed_layers = len(layer_reports)
        checkpoint_metadata = {
            **dict(metadata or {}),
            "epochs": int(epochs),
            "lr": float(lr),
            "num_samples": int(len(captured)),
            "calibrated_layers": int(completed_layers),
            "requested_calibrated_layers": int(train_layers),
            "start_layer": int(start_layer),
            "end_layer": int(completed_end_layer),
            "requested_end_layer": int(end_layer),
            "num_layers": int(num_layers),
            "warm_start": bool(warm_start),
            "cali_bsz": int(cali_bsz),
            "epoch_selection": "best_per_layer_mse",
            "capture_replay": replay_report,
            "w_bits": int(args.w_bits),
            "a_bits": int(args.a_bits),
            "q_bits": int(args.q_bits),
            "k_bits": int(args.k_bits),
            "v_bits": int(args.v_bits),
            "w_asym": bool(args.w_asym),
            "a_asym": bool(args.a_asym),
            "q_asym": bool(args.q_asym),
            "k_asym": bool(args.k_asym),
            "v_asym": bool(args.v_asym),
            "w_groupsize": int(args.w_groupsize),
            "a_groupsize": int(args.a_groupsize),
            "q_groupsize": int(args.q_groupsize),
            "k_groupsize": int(args.k_groupsize),
            "v_groupsize": int(args.v_groupsize),
            "add_diag": bool(args.add_diag),
            "direct_inv": bool(args.direct_inv),
            "separate_vtrans": bool(args.separate_vtrans),
            "use_vcache_trans": bool(getattr(args, "use_vcache_trans", True)),
            "log_positive_diag": bool(getattr(args, "log_positive_diag", False)),
            "diag_init": str(args.diag_init),
            "diag_alpha": float(args.diag_alpha),
            "lwc": bool(args.lwc),
            "lac": bool(args.lac),
            "per_layer_mse": [
                {"layer": row["layer"], "mse": row["mse"], "final_mse": row["final_mse"], "best_mse": row["best_mse"]}
                for row in layer_reports
            ],
        }
        state_report = save_flatquant_transform_state(
            language_model, output_path, metadata=checkpoint_metadata
        )
        state_artifact = {**state_report, "path": Path(output_path).name}
        summary = {
            "format": "flatquant_vla_llm_calibration_summary_v2",
            "capture": "first_layer_sequential_replay",
            "num_layers": int(num_layers),
            "calibrated_layers": int(completed_layers),
            "requested_calibrated_layers": int(train_layers),
            "start_layer": int(start_layer),
            "end_layer": int(completed_end_layer),
            "requested_end_layer": int(end_layer),
            "num_samples": int(len(captured)),
            "epochs": int(epochs),
            "lr": float(lr),
            "epoch_selection": "best_per_layer_mse",
            "capture_replay": replay_report,
            "state": state_artifact,
            "layers": layer_reports,
        }
        summary_path = Path(output_path).expanduser().resolve().with_suffix(".summary.json")
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        summary["summary_path"] = str(summary_path)
        return summary

    # Official-style sequential calibration only needs the active decoder layer
    # on GPU. GR00T loads the full policy on the target device, so explicitly
    # offload all LLM layers first to avoid keeping future layers resident.
    for offload_idx in range(num_layers):
        language_model.layers[offload_idx] = language_model.layers[offload_idx].cpu()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    last_summary: dict[str, Any] | None = None
    for layer_idx in range(end_layer):
        layer = language_model.layers[layer_idx].to(device_obj)
        dtype_dict = _save_param_dtypes(layer)
        if dtype is not None:
            layer.to(dtype=dtype)
        batches = _group_batches(samples, cali_bsz)
        fp_outputs: list[Any] = [None] * len(samples)
        set_transform_ori_mode(layer, True)
        with torch.no_grad():
            for idxs in batches:
                call_args, call_kwargs = _stack_batch_call(samples, idxs, device_obj, dtype)
                y = _first_tensor_output(layer(*call_args, **call_kwargs))
                off = 0
                for si in idxs:
                    b = int(samples[si]["hidden_states"].shape[0])
                    fp_outputs[si] = y[off:off + b].detach().cpu()
                    off += b
        if layer_idx < start_layer:
            _restore_param_dtypes(layer, dtype_dict)
            samples = [_next_layer_sample(sample, fp_y_cpu) for sample, fp_y_cpu in zip(samples, fp_outputs)]
            language_model.layers[layer_idx] = layer.cpu()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            continue

        set_transform_ori_mode(layer, False)
        if not bool(warm_start):
            # Fresh layer: initialize the per-channel diag scale (SmoothQuant-style).
            # On a warm-start resume the diag is already loaded, so keep it.
            init_diag_scales(layer, alpha=float(args.diag_alpha))

        groups, trained_names = build_flatquant_optimizer_groups(layer, args, lr=float(lr))
        if not groups:
            raise RuntimeError(f"layer {layer_idx} has no FlatQuant calibration parameters")
        optimizer = torch.optim.AdamW(groups)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, int(epochs) * max(1, len(batches))),
            eta_min=float(lr) * 1e-3,
        )

        def _batched_fp_target(idxs: list[int]) -> torch.Tensor:
            return _maybe_cast_floating(
                torch.cat([fp_outputs[i] for i in idxs], dim=0).to(device_obj), dtype)

        def _per_sample_mse_sum(q_y: torch.Tensor, fp_y: torch.Tensor, idxs: list[int]) -> float:
            # Sum over the batch of each sample's full-tensor MSE, so the reported MSE
            # stays the mean of per-sample MSE regardless of cali_bsz (batch-invariant).
            se = (q_y.float() - fp_y.float()) ** 2
            total = 0.0
            off = 0
            for si in idxs:
                b = int(samples[si]["hidden_states"].shape[0])
                total += float(se[off:off + b].mean().detach().cpu())
                off += b
            return total

        def _evaluate_current_state() -> float:
            _assert_finite_transform_state(layer, context=f"layer {layer_idx} evaluation")
            with torch.no_grad():
                total = 0.0
                for idxs in batches:
                    call_args, call_kwargs = _stack_batch_call(
                        samples, idxs, device_obj, dtype
                    )
                    fp_y = _batched_fp_target(idxs)
                    q_y = _first_tensor_output(layer(*call_args, **call_kwargs))
                    total += _per_sample_mse_sum(q_y, fp_y, idxs)
            value = total / max(1, len(samples))
            if not math.isfinite(value):
                raise FloatingPointError(
                    f"non-finite FlatQuant calibration MSE at layer {layer_idx}"
                )
            return float(value)

        # Seed best-state selection from the initialized/loaded state. Training can
        # therefore never make a saved layer worse, without a patience threshold.
        last_loss = _evaluate_current_state()
        best_loss = float(last_loss)
        best_epoch = 0
        best_state: dict[str, torch.Tensor] = _snapshot_transform_state(layer)
        for epoch in range(int(epochs)):
            for idxs in batches:
                call_args, call_kwargs = _stack_batch_call(samples, idxs, device_obj, dtype)
                fp_y = _batched_fp_target(idxs)
                q_y = _first_tensor_output(layer(*call_args, **call_kwargs))
                loss = loss_fn(q_y.float(), fp_y.float())
                if not torch.isfinite(loss):
                    raise FloatingPointError(
                        f"non-finite FlatQuant training loss at layer {layer_idx} "
                        f"epoch {epoch + 1}"
                    )
                norm_loss = loss / loss.detach().clamp_min(torch.finfo(loss.dtype).eps)
                optimizer.zero_grad(set_to_none=True)
                norm_loss.backward()
                optimizer.step()
                scheduler.step()
            # Evaluate the fixed post-update state used for checkpoint selection.
            last_loss = _evaluate_current_state()
            if last_loss < best_loss:
                best_loss = float(last_loss)
                best_epoch = int(epoch + 1)
                best_state = _snapshot_transform_state(layer)
            if int(log_every) > 0 and (epoch == 0 or (epoch + 1) % int(log_every) == 0):
                print(f"[flatquant-calib] layer={layer_idx} epoch={epoch + 1}/{epochs} mse={last_loss:.8f}", flush=True)

        _restore_transform_state(layer, best_state)
        selected_epoch = int(best_epoch)
        selected_loss = float(best_loss)
        if int(log_every) > 0:
            print(
                "[flatquant-calib] "
                f"layer={layer_idx} selected_epoch={selected_epoch}/{epochs} best_mse={best_loss:.8f} final_mse={last_loss:.8f}",
                flush=True,
            )

        _restore_param_dtypes(layer, dtype_dict)
        samples = [_next_layer_sample(sample, fp_y_cpu) for sample, fp_y_cpu in zip(samples, fp_outputs)]
        layer_reports.append({
            "layer": int(layer_idx),
            "mse": float(selected_loss),
            "best_mse": float(best_loss),
            "final_mse": float(last_loss),
            "best_epoch": int(best_epoch),
            "selected_epoch": int(selected_epoch),
            "trained_parameter_groups": trained_names,
            "samples": len(samples),
        })
        language_model.layers[layer_idx] = layer.cpu()
        # Deterministically release this layer's GPU memory before the next one.
        # The AdamW momentum buffers live on-GPU keyed by the (now CPU) params; without
        # dropping the optimizer and forcing a GC, they are only reclaimed lazily, so
        # per-layer allocations accumulate and eventually OOM on long-sequence backbones.
        del optimizer, scheduler, fp_outputs, best_state, layer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        last_summary = save_progress(layer_idx + 1)
        if int(log_every) > 0:
            print(
                "[flatquant-calib] "
                f"checkpoint_saved layer={layer_idx} state={last_summary['state']['path']} "
                f"summary={last_summary['summary_path']}",
                flush=True,
            )

    if last_summary is None:
        raise RuntimeError("FlatQuant calibration finished without saving any calibrated layer")
    return last_summary


