#!/usr/bin/env python3
"""
KernelBench Evaluation Harness -- Correctness + Performance for KernelBench problems.

Fully compatible with the KernelBench evaluation protocol:
  - 5 random input trials for correctness (atol=1e-2, rtol=1e-2)
  - 3 warmup + 100 timed runs for performance
  - Speedup vs PyTorch reference (Model)

Additional AutoKernel features:
  - Numerical stability probing (NaN/Inf detection)
  - Determinism checks (3 runs with same seed must be bitwise identical)
  - VRAM monitoring
  - Timeout protection (30s per kernel call)
  - Greppable summary output (for log parsing by the agent)

Usage:
    uv run kernelbench/bench_kb.py                     # Full evaluation
    uv run kernelbench/bench_kb.py --quick              # Quick (3 trials, 30 timed)
    uv run kernelbench/bench_kb.py --correctness-only   # Skip performance
    uv run kernelbench/bench_kb.py --n-timed 200        # More timing iterations
    uv run kernelbench/bench_kb.py --reference ref.py --kernel sol.py
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import importlib.util
import json
import math
import random
import signal
import statistics
import sys
import threading
import time
import traceback
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
WORKSPACE_DIR = PROJECT_DIR / "workspace"
KB_ACTIVE_DIR = WORKSPACE_DIR / "kb_active"
KERNEL_PY = PROJECT_DIR / "kernel.py"

# Ensure project root is on sys.path (for `from kernels.cuda._compile import ...`)
sys.path.insert(0, str(PROJECT_DIR))

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_ATOL = 1e-2
DEFAULT_RTOL = 1e-2
DEFAULT_N_CORRECTNESS = 5
DEFAULT_N_WARMUP = 3
DEFAULT_N_TIMED = 100
DEFAULT_INIT_SEED = 42
TIMEOUT_SECONDS = 30


# ---------------------------------------------------------------------------
# Timeout helper
# ---------------------------------------------------------------------------

class _Timeout:
    """Context manager that raises TimeoutError after `seconds`."""

    def __init__(self, seconds: float, msg: str = "timeout"):
        self.seconds = seconds
        self.msg = msg
        self._use_signal = hasattr(signal, "SIGALRM")  # Unix only

    def __enter__(self):
        if self._use_signal:
            self._prev = signal.signal(signal.SIGALRM, self._handler)
            signal.alarm(int(self.seconds))
        else:
            self._timer = threading.Timer(self.seconds, self._thread_raise)
            self._timer.start()
        return self

    def __exit__(self, *_):
        if self._use_signal:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, self._prev)
        else:
            self._timer.cancel()

    def _handler(self, signum, frame):
        raise TimeoutError(self.msg)

    def _thread_raise(self):
        # Thread-based fallback for Windows -- limited, can't interrupt GPU ops
        pass


# ---------------------------------------------------------------------------
# Module loading
# ---------------------------------------------------------------------------

def _load_module_from_path(path: Path, module_name: str):
    """Dynamically load a Python module from a file path."""
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_reference(ref_path: Optional[Path] = None):
    """Load the reference Model, get_inputs, get_init_inputs from reference.py."""
    path = Path(ref_path) if ref_path is not None else (KB_ACTIVE_DIR / "reference.py")
    if not path.exists():
        if ref_path is None:
            print("ERROR: No active KernelBench problem.")
            print("       Run: uv run kernelbench/bridge.py setup --level 1 --problem 1")
        else:
            print(f"ERROR: Reference file not found: {path}")
        sys.exit(1)
    mod = _load_module_from_path(path, "_kb_reference")
    Model = getattr(mod, "Model", None)
    get_inputs = getattr(mod, "get_inputs", None)
    get_init_inputs = getattr(mod, "get_init_inputs", None)
    if Model is None or get_inputs is None:
        print("ERROR: reference.py must define Model, get_inputs(), get_init_inputs().")
        sys.exit(1)
    if get_init_inputs is None:
        get_init_inputs = lambda: []
    return Model, get_inputs, get_init_inputs


def load_kernel(kernel_path: Optional[Path] = None):
    """Load ModelNew from kernel.py (or an explicit solution file)."""
    path = Path(kernel_path) if kernel_path is not None else KERNEL_PY
    if not path.exists():
        if kernel_path is None:
            print("ERROR: kernel.py not found.")
            print("       Run: uv run kernelbench/bridge.py setup --level 1 --problem 1")
        else:
            print(f"ERROR: Kernel file not found: {path}")
        sys.exit(1)
    mod = _load_module_from_path(path, "_kb_kernel")
    ModelNew = getattr(mod, "ModelNew", None)
    if ModelNew is None:
        print(f"ERROR: {path.name} must define a ModelNew class.")
        sys.exit(1)
    get_inputs = getattr(mod, "get_inputs", None)
    get_init_inputs = getattr(mod, "get_init_inputs", None)
    problem_meta = getattr(mod, "KERNELBENCH_PROBLEM", {})
    return ModelNew, get_inputs, get_init_inputs, problem_meta


def resolve_input_providers(
    ref_get_inputs: Optional[Callable],
    ref_get_init_inputs: Optional[Callable],
    kern_get_inputs: Optional[Callable] = None,
    kern_get_init_inputs: Optional[Callable] = None,
) -> Tuple[Callable, Callable]:
    """
    Resolve authoritative get_inputs / get_init_inputs callables.

    Reference functions are always preferred over agent-editable kernel.py
    definitions to prevent input tampering. Fall back to kernel.py only when
    the reference omits the corresponding provider.
    """
    get_inputs_fn = ref_get_inputs if ref_get_inputs is not None else kern_get_inputs
    if get_inputs_fn is None:
        raise ValueError("Neither reference nor kernel defines get_inputs().")
    if ref_get_init_inputs is not None:
        get_init_inputs_fn = ref_get_init_inputs
    elif kern_get_init_inputs is not None:
        get_init_inputs_fn = kern_get_init_inputs
    else:
        get_init_inputs_fn = lambda: []
    return get_inputs_fn, get_init_inputs_fn


def load_metadata(ref_path: Optional[Path] = None) -> Dict[str, Any]:
    """Load problem metadata from active workspace or alongside ref_path."""
    if ref_path is None:
        meta_path = KB_ACTIVE_DIR / "metadata.json"
        if meta_path.exists():
            try:
                return json.loads(meta_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                return {}
        return {}

    ref_p = Path(ref_path)
    for candidate in (ref_p.parent / "metadata.json", ref_p.with_suffix(".json")):
        if candidate.exists():
            try:
                meta = json.loads(candidate.read_text(encoding="utf-8"))
                if "uid" not in meta and "level" in meta and "problem_id" in meta:
                    meta["uid"] = f"L{meta['level']}_P{int(meta['problem_id']):03d}"
                return meta
            except (json.JSONDecodeError, ValueError, TypeError):
                continue
    return {}


# ---------------------------------------------------------------------------
# Device validation, seeding, tensor cloning, and model instantiation
# ---------------------------------------------------------------------------

def _validate_target_device(device: str | Any) -> Tuple[Any, bool]:
    """Validate a device spec ('cpu', 'cuda', or 'cuda:N') and return (torch.device, use_cuda)."""
    import torch

    if isinstance(device, torch.device):
        dev = device
    else:
        raw = str(device).strip()
        if not raw:
            raise ValueError("Device string must not be empty.")
        try:
            dev = torch.device(raw)
        except (RuntimeError, ValueError, TypeError) as e:
            raise ValueError(f"Invalid device {device!r}: {e}") from e

    if dev.type not in ("cpu", "cuda"):
        raise ValueError(
            f"Unsupported device {device!r}: expected 'cpu', 'cuda', or 'cuda:N'."
        )

    if dev.type == "cpu":
        if dev.index is not None:
            raise ValueError(
                f"Invalid CPU device {device!r}: use 'cpu' without a device index."
            )
        return dev, False

    # dev.type == "cuda"
    if not torch.cuda.is_available():
        return dev, False

    device_count = torch.cuda.device_count()
    if device_count <= 0:
        raise ValueError("CUDA reported available, but no CUDA devices were found.")
    if dev.index is not None and (dev.index < 0 or dev.index >= device_count):
        raise ValueError(
            f"Invalid CUDA device {device!r}: {device_count} CUDA device(s) available."
        )
    return dev, True


def resolve_device(device_arg: Optional[str]) -> Tuple[str, bool]:
    """Resolve and validate CLI --device, calling torch.cuda.set_device for CUDA targets."""
    import torch

    if device_arg is None:
        if torch.cuda.is_available():
            return "cuda", True
        return "cpu", False

    dev, use_cuda = _validate_target_device(device_arg)
    if dev.type == "cpu":
        return "cpu", False

    if not use_cuda:
        print("WARNING: CUDA requested but not available. Falling back to CPU.")
        return "cpu", False

    if dev.index is not None:
        torch.cuda.set_device(dev)
        return f"cuda:{dev.index}", True

    torch.cuda.set_device(torch.cuda.current_device())
    return "cuda", True


def _cuda_device_guard(dev: Any, use_cuda: bool):
    """Context manager binding CUDA ops/events to `dev` when CUDA is active."""
    import torch

    if use_cuda:
        return torch.cuda.device(dev)
    return contextlib.nullcontext()


def _seed_all(seed: int) -> None:
    """Fix Python, NumPy (if installed), and PyTorch CPU/CUDA RNG seeds."""
    import torch

    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _reconstruct_mapping(obj: Mapping, items: Dict[Any, Any]) -> Any:
    """Reconstruct a Mapping subclass (e.g. OrderedDict, UserDict, HF BatchEncoding)."""
    if type(obj) is dict:
        return items
    if isinstance(obj, defaultdict):
        return type(obj)(obj.default_factory, items)
    try:
        return type(obj)(items)
    except Exception:
        try:
            return type(obj)(**items)
        except Exception:
            return items


def _to_device(obj: Any, device: str | Any) -> Any:
    """Recursively move tensors/Parameters in nested containers (including Mappings) to device."""
    import torch

    if isinstance(obj, torch.nn.Parameter):
        with torch.no_grad():
            moved = obj.detach().to(device)
        return torch.nn.Parameter(moved, requires_grad=obj.requires_grad)
    if isinstance(obj, torch.Tensor):
        with torch.no_grad():
            moved = obj.detach().to(device)
        if obj.requires_grad:
            moved.requires_grad_(True)
        return moved
    if isinstance(obj, list):
        return [_to_device(item, device) for item in obj]
    if isinstance(obj, tuple):
        if hasattr(obj, "_fields"):
            return type(obj)(*(_to_device(item, device) for item in obj))
        return tuple(_to_device(item, device) for item in obj)
    if isinstance(obj, Mapping):
        moved_items = {k: _to_device(v, device) for k, v in obj.items()}
        return _reconstruct_mapping(obj, moved_items)
    return obj


def _clone_value(obj: Any) -> Any:
    """Recursively clone tensors/Parameters in nested containers (including Mappings).

    Clones under torch.no_grad() so leaf tensors remain leaf tensors without
    retaining autograd graphs, and preserves nn.Parameter instances.
    """
    import torch

    if isinstance(obj, torch.nn.Parameter):
        with torch.no_grad():
            cloned = obj.detach().clone()
        return torch.nn.Parameter(cloned, requires_grad=obj.requires_grad)
    if isinstance(obj, torch.Tensor):
        with torch.no_grad():
            cloned = obj.detach().clone()
        if obj.requires_grad:
            cloned.requires_grad_(True)
        return cloned
    if isinstance(obj, (int, float, complex, bool, str, bytes, type(None))):
        return obj
    if isinstance(obj, list):
        return [_clone_value(item) for item in obj]
    if isinstance(obj, tuple):
        if hasattr(obj, "_fields"):
            return type(obj)(*(_clone_value(item) for item in obj))
        return tuple(_clone_value(item) for item in obj)
    if isinstance(obj, Mapping):
        cloned_items = {k: _clone_value(v) for k, v in obj.items()}
        return _reconstruct_mapping(obj, cloned_items)
    try:
        return copy.deepcopy(obj)
    except Exception:
        return obj


def instantiate_model(
    model_cls: type,
    init_args: Any,
    device: str = "cuda",
    seed: int = DEFAULT_INIT_SEED,
) -> Any:
    """Deterministically instantiate a single model with cloned init_args and fixed seed."""
    dev, use_cuda = _validate_target_device(device)
    target = dev if use_cuda or dev.type == "cpu" else "cpu"
    cloned_args = _clone_value(init_args)
    with _cuda_device_guard(dev, use_cuda):
        _seed_all(seed)
        model = model_cls(*cloned_args)
        if hasattr(model, "to"):
            model = model.to(target)
        if hasattr(model, "eval"):
            model = model.eval()
    return model


def instantiate_models(
    Model: type,
    ModelNew: type,
    get_init_inputs_fn: Callable,
    device: str = "cuda",
    seed: int = DEFAULT_INIT_SEED,
) -> Tuple[Any, Any]:
    """
    Deterministically instantiate Model and ModelNew with identical seeds and
    independent init input clones.

    Using identical seeds before each constructor aligns randomly initialized
    parameters (nn.Linear, nn.Conv2d, nn.BatchNorm, nn.Parameter, etc.) without
    overwriting custom weight repacking or folding performed inside ModelNew.__init__.
    """
    dev, use_cuda = _validate_target_device(device)
    with _cuda_device_guard(dev, use_cuda):
        _seed_all(seed)
        raw_init_args = get_init_inputs_fn()
    if raw_init_args is None:
        raw_init_args = []

    model_ref = instantiate_model(Model, raw_init_args, device=device, seed=seed)
    model_new = instantiate_model(ModelNew, raw_init_args, device=device, seed=seed)
    return model_ref, model_new


# ---------------------------------------------------------------------------
# Tensor comparison
# ---------------------------------------------------------------------------

def _has_nan_inf(t) -> bool:
    import torch
    if not (t.is_floating_point() or t.is_complex()):
        return False
    return bool(torch.isnan(t).any() or torch.isinf(t).any())


def _compare(output, expected, atol: float, rtol: float) -> Dict[str, Any]:
    """Compare two tensors (shape, dtype, device, and values). Returns match info."""
    import torch

    result: Dict[str, Any] = {
        "match": False,
        "reason": "",
        "max_abs_error": float("inf"),
        "mean_abs_error": float("inf"),
    }

    # Shape, dtype, and device checks
    if output.shape != expected.shape:
        result["reason"] = f"shape mismatch: {output.shape} vs {expected.shape}"
        return result
    if output.dtype != expected.dtype:
        result["reason"] = f"dtype mismatch: {output.dtype} vs {expected.dtype}"
        return result
    if output.device != expected.device:
        result["reason"] = f"device mismatch: {output.device} vs {expected.device}"
        return result

    if output.numel() == 0:
        result["match"] = True
        result["reason"] = "PASS"
        result["max_abs_error"] = 0.0
        result["mean_abs_error"] = 0.0
        return result

    out_cpu = output.detach().cpu()
    exp_cpu = expected.detach().cpu()

    # Complex tensors: preserve imaginary part and compare in complex128
    if out_cpu.is_complex():
        out_c = out_cpu.to(torch.complex128)
        exp_c = exp_cpu.to(torch.complex128)

        out_nan_r, exp_nan_r = torch.isnan(out_c.real), torch.isnan(exp_c.real)
        out_nan_i, exp_nan_i = torch.isnan(out_c.imag), torch.isnan(exp_c.imag)
        if out_nan_r.any() or exp_nan_r.any() or out_nan_i.any() or exp_nan_i.any():
            if not (torch.equal(out_nan_r, exp_nan_r) and torch.equal(out_nan_i, exp_nan_i)):
                result["reason"] = "NaN position mismatch"
                return result
            if (out_nan_r & out_nan_i).all():
                result["match"] = True
                result["reason"] = "all NaN (matching)"
                result["max_abs_error"] = 0.0
                result["mean_abs_error"] = 0.0
                return result
            out_r = torch.where(out_nan_r, torch.zeros_like(out_c.real), out_c.real)
            exp_r = torch.where(exp_nan_r, torch.zeros_like(exp_c.real), exp_c.real)
            out_i = torch.where(out_nan_i, torch.zeros_like(out_c.imag), out_c.imag)
            exp_i = torch.where(exp_nan_i, torch.zeros_like(exp_c.imag), exp_c.imag)
            out_c = torch.complex(out_r, out_i)
            exp_c = torch.complex(exp_r, exp_i)

        same_inf_r = (out_c.real == exp_c.real) & torch.isinf(out_c.real)
        same_inf_i = (out_c.imag == exp_c.imag) & torch.isinf(out_c.imag)
        diff_r = torch.where(same_inf_r, torch.zeros_like(out_c.real), out_c.real - exp_c.real)
        diff_i = torch.where(same_inf_i, torch.zeros_like(out_c.imag), out_c.imag - exp_c.imag)
        abs_err = torch.hypot(diff_r, diff_i)
        result["max_abs_error"] = float(abs_err.max())
        result["mean_abs_error"] = float(abs_err.mean())

        # Compare finite/inf values without inf - inf becoming NaN on matching inf components
        out_cmp = torch.complex(
            torch.where(same_inf_r, torch.zeros_like(out_c.real), out_c.real),
            torch.where(same_inf_i, torch.zeros_like(out_c.imag), out_c.imag),
        )
        exp_cmp = torch.complex(
            torch.where(same_inf_r, torch.zeros_like(exp_c.real), exp_c.real),
            torch.where(same_inf_i, torch.zeros_like(exp_c.imag), exp_c.imag),
        )
        if torch.allclose(out_cmp, exp_cmp, atol=atol, rtol=rtol):
            result["match"] = True
            result["reason"] = "PASS"
        else:
            result["reason"] = (
                f"tolerance exceeded: max_abs={result['max_abs_error']:.6e}, "
                f"mean_abs={result['mean_abs_error']:.6e} (atol={atol}, rtol={rtol})"
            )
        return result

    # Integer and boolean tensors: require exact equality (avoids float32/64 precision loss on int64)
    if not out_cpu.is_floating_point():
        if torch.equal(out_cpu, exp_cpu):
            result["match"] = True
            result["reason"] = "PASS"
            result["max_abs_error"] = 0.0
            result["mean_abs_error"] = 0.0
            return result

        if out_cpu.dtype == torch.bool:
            mismatch = (out_cpu != exp_cpu).to(torch.float64)
            result["max_abs_error"] = 1.0
            result["mean_abs_error"] = float(mismatch.mean())
            result["reason"] = (
                f"boolean mismatch: {int(mismatch.sum())}/{out_cpu.numel()} elements differ"
            )
            return result

        high = torch.maximum(out_cpu, exp_cpu)
        low = torch.minimum(out_cpu, exp_cpu)
        if out_cpu.dtype == torch.int64:
            same_sign = (out_cpu >= 0) == (exp_cpu >= 0)
            same_diff = high[same_sign] - low[same_sign]
            diff_sign = ~same_sign
            cross_diff = high[diff_sign].to(torch.float64) - low[diff_sign].to(torch.float64)
            max_same = float(same_diff.max()) if same_diff.numel() else 0.0
            max_cross = float(cross_diff.max()) if cross_diff.numel() else 0.0
            max_err = max(max_same, max_cross)
            total_err = (
                (float(same_diff.to(torch.float64).sum()) if same_diff.numel() else 0.0)
                + (float(cross_diff.sum()) if cross_diff.numel() else 0.0)
            )
            mean_err = total_err / out_cpu.numel()
        elif hasattr(torch, "uint64") and out_cpu.dtype == torch.uint64:
            diff_u = high - low
            max_err = float(diff_u.max())
            mean_err = float(diff_u.to(torch.float64).mean())
        else:
            abs_err = (high.to(torch.int64) - low.to(torch.int64)).to(torch.float64)
            max_err = float(abs_err.max())
            mean_err = float(abs_err.mean())

        result["max_abs_error"] = max_err
        result["mean_abs_error"] = mean_err
        result["reason"] = (
            f"exact integer mismatch: max_abs={max_err:.6e}, mean_abs={mean_err:.6e}"
        )
        return result

    # Floating-point tensors: keep float64 precision, promote lower floats to float32
    cmp_dtype = torch.float64 if out_cpu.dtype == torch.float64 else torch.float32
    out_f = out_cpu.to(cmp_dtype)
    exp_f = exp_cpu.to(cmp_dtype)

    # NaN symmetry
    out_nan = torch.isnan(out_f)
    exp_nan = torch.isnan(exp_f)
    if out_nan.any() or exp_nan.any():
        if not torch.equal(out_nan, exp_nan):
            result["reason"] = "NaN position mismatch"
            return result
        mask = ~out_nan
        if mask.any():
            out_f = out_f[mask]
            exp_f = exp_f[mask]
        else:
            result["match"] = True
            result["reason"] = "all NaN (matching)"
            result["max_abs_error"] = 0.0
            result["mean_abs_error"] = 0.0
            return result

    same_inf = (out_f == exp_f) & torch.isinf(out_f)
    abs_err = torch.where(same_inf, torch.zeros_like(out_f), (out_f - exp_f).abs())
    result["max_abs_error"] = float(abs_err.max())
    result["mean_abs_error"] = float(abs_err.mean())

    if torch.allclose(out_f, exp_f, atol=atol, rtol=rtol):
        result["match"] = True
        result["reason"] = "PASS"
    else:
        result["reason"] = (
            f"tolerance exceeded: max_abs={result['max_abs_error']:.6e}, "
            f"mean_abs={result['mean_abs_error']:.6e} (atol={atol}, rtol={rtol})"
        )

    return result


def _compare_outputs(output, expected, atol: float, rtol: float) -> Dict[str, Any]:
    """Compare outputs: tensors, None leaves, nested tuples/lists/Mappings, or scalars."""
    import torch

    if output is None and expected is None:
        return {"match": True, "reason": "PASS", "max_abs_error": 0.0, "mean_abs_error": 0.0}
    if output is None or expected is None:
        return {
            "match": False,
            "reason": f"None mismatch: {type(output).__name__} vs {type(expected).__name__}",
        }

    if isinstance(output, torch.Tensor) and isinstance(expected, torch.Tensor):
        return _compare(output, expected, atol, rtol)

    if isinstance(output, (tuple, list)) and isinstance(expected, (tuple, list)):
        if len(output) != len(expected):
            return {"match": False, "reason": f"output count mismatch: {len(output)} vs {len(expected)}"}
        worst = {"match": True, "reason": "PASS", "max_abs_error": 0.0, "mean_abs_error": 0.0}
        for i, (o, e) in enumerate(zip(output, expected)):
            r = _compare_outputs(o, e, atol, rtol)
            if not r["match"]:
                return {"match": False, "reason": f"output[{i}]: {r['reason']}"}
            worst["max_abs_error"] = max(worst["max_abs_error"], r.get("max_abs_error", 0))
            worst["mean_abs_error"] = max(worst["mean_abs_error"], r.get("mean_abs_error", 0))
        return worst

    if isinstance(output, Mapping) and isinstance(expected, Mapping):
        if set(output.keys()) != set(expected.keys()):
            return {
                "match": False,
                "reason": (
                    f"output keys mismatch: {sorted(output.keys(), key=repr)} "
                    f"vs {sorted(expected.keys(), key=repr)}"
                ),
            }
        worst = {"match": True, "reason": "PASS", "max_abs_error": 0.0, "mean_abs_error": 0.0}
        for k in expected:
            r = _compare_outputs(output[k], expected[k], atol, rtol)
            if not r["match"]:
                return {"match": False, "reason": f"output[{k!r}]: {r['reason']}"}
            worst["max_abs_error"] = max(worst["max_abs_error"], r.get("max_abs_error", 0))
            worst["mean_abs_error"] = max(worst["mean_abs_error"], r.get("mean_abs_error", 0))
        return worst

    # Boolean scalars require exact match and must not coerce against floats/ints
    if isinstance(output, bool) or isinstance(expected, bool):
        if isinstance(output, bool) and isinstance(expected, bool):
            if output == expected:
                return {"match": True, "reason": "PASS", "max_abs_error": 0.0, "mean_abs_error": 0.0}
            return {
                "match": False,
                "reason": f"boolean scalar mismatch: {output} vs {expected}",
                "max_abs_error": 1.0,
                "mean_abs_error": 1.0,
            }
        return {"match": False, "reason": f"incomparable types: {type(output)} vs {type(expected)}"}

    # Complex scalars
    if isinstance(output, complex) or isinstance(expected, complex):
        if isinstance(output, (int, float, complex)) and isinstance(expected, (int, float, complex)):
            out_c = complex(output)
            exp_c = complex(expected)
            if (
                math.isnan(out_c.real) != math.isnan(exp_c.real)
                or math.isnan(out_c.imag) != math.isnan(exp_c.imag)
            ):
                return {"match": False, "reason": "scalar NaN mismatch"}
            if math.isnan(out_c.real) and math.isnan(out_c.imag):
                return {"match": True, "reason": "PASS", "max_abs_error": 0.0, "mean_abs_error": 0.0}
            r_out = 0.0 if math.isnan(out_c.real) else out_c.real
            r_exp = 0.0 if math.isnan(exp_c.real) else exp_c.real
            i_out = 0.0 if math.isnan(out_c.imag) else out_c.imag
            i_exp = 0.0 if math.isnan(exp_c.imag) else exp_c.imag
            if (
                (math.isinf(r_out) or math.isinf(r_exp)) and r_out != r_exp
            ) or (
                (math.isinf(i_out) or math.isinf(i_exp)) and i_out != i_exp
            ):
                return {"match": False, "reason": f"scalar Inf mismatch: {out_c} vs {exp_c}"}
            dr = 0.0 if (math.isinf(r_out) and r_out == r_exp) else (r_out - r_exp)
            di = 0.0 if (math.isinf(i_out) and i_out == i_exp) else (i_out - i_exp)
            diff = math.hypot(dr, di)
            exp_mag = math.hypot(
                0.0 if math.isinf(r_exp) else r_exp,
                0.0 if math.isinf(i_exp) else i_exp,
            )
            tol = atol + rtol * exp_mag
            if diff <= tol:
                return {"match": True, "reason": "PASS", "max_abs_error": diff, "mean_abs_error": diff}
            return {
                "match": False,
                "reason": (
                    f"scalar tolerance exceeded: {out_c} vs {exp_c} "
                    f"(diff={diff:.6e}, atol={atol}, rtol={rtol})"
                ),
                "max_abs_error": diff,
                "mean_abs_error": diff,
            }
        return {"match": False, "reason": f"incomparable types: {type(output)} vs {type(expected)}"}

    # Real numeric scalar comparison (supports both atol and rtol)
    if isinstance(output, (int, float)) and isinstance(expected, (int, float)):
        if isinstance(output, int) and isinstance(expected, int):
            diff = float(abs(output - expected))
            tol = atol + rtol * float(abs(expected))
            if diff <= tol:
                return {"match": True, "reason": "PASS", "max_abs_error": diff, "mean_abs_error": diff}
            return {
                "match": False,
                "reason": (
                    f"scalar tolerance exceeded: {output} vs {expected} "
                    f"(diff={diff:.6e}, atol={atol}, rtol={rtol})"
                ),
                "max_abs_error": diff,
                "mean_abs_error": diff,
            }
        out_f = float(output)
        exp_f = float(expected)
        if math.isnan(out_f) or math.isnan(exp_f):
            if math.isnan(out_f) and math.isnan(exp_f):
                return {"match": True, "reason": "PASS", "max_abs_error": 0.0, "mean_abs_error": 0.0}
            return {"match": False, "reason": f"scalar NaN mismatch: {out_f} vs {exp_f}"}
        if math.isinf(out_f) or math.isinf(exp_f):
            if out_f == exp_f:
                return {"match": True, "reason": "PASS", "max_abs_error": 0.0, "mean_abs_error": 0.0}
            return {"match": False, "reason": f"scalar Inf mismatch: {out_f} vs {exp_f}"}
        diff = abs(out_f - exp_f)
        tol = atol + rtol * abs(exp_f)
        if diff <= tol:
            return {"match": True, "reason": "PASS", "max_abs_error": diff, "mean_abs_error": diff}
        return {
            "match": False,
            "reason": (
                f"scalar tolerance exceeded: {out_f} vs {exp_f} "
                f"(diff={diff:.6e}, atol={atol}, rtol={rtol})"
            ),
            "max_abs_error": diff,
            "mean_abs_error": diff,
        }

    return {"match": False, "reason": f"incomparable types: {type(output)} vs {type(expected)}"}


# ---------------------------------------------------------------------------
# Correctness evaluation
# ---------------------------------------------------------------------------

def run_correctness(
    model_new,
    model_ref,
    get_inputs_fn: Callable,
    n_trials: int = DEFAULT_N_CORRECTNESS,
    atol: float = DEFAULT_ATOL,
    rtol: float = DEFAULT_RTOL,
    device: str = "cuda",
) -> Dict[str, Any]:
    """
    KernelBench-compatible correctness checks.

    Generate n_trials random input sets, run both models, compare within (atol, rtol).
    """
    import torch

    if n_trials <= 0:
        raise ValueError(f"n_trials must be >= 1, got {n_trials}")

    dev, use_cuda = _validate_target_device(device)
    target_dev = dev if (use_cuda or dev.type == "cpu") else "cpu"

    results: Dict[str, Any] = {
        "correctness": "FAIL",
        "trials_passed": 0,
        "trials_total": n_trials,
        "worst_max_abs_error": 0.0,
        "worst_mean_abs_error": 0.0,
        "details": [],
    }

    for trial in range(n_trials):
        trial_info: Dict[str, Any] = {"trial": trial, "status": "FAIL"}
        ref_inputs = None
        new_inputs = None
        expected = None
        output = None
        try:
            with _Timeout(TIMEOUT_SECONDS, f"trial {trial} timed out"), \
                    _cuda_device_guard(dev, use_cuda):
                inputs = get_inputs_fn()
                ref_inputs = _to_device(inputs, target_dev)
                del inputs
                # Clone once so inplace=True ops in model_ref cannot contaminate
                # model_new, while avoiding keeping a redundant third input copy
                # alive in GPU VRAM.
                new_inputs = _clone_value(ref_inputs)

                with torch.no_grad():
                    expected = model_ref(*ref_inputs)
                ref_inputs = None

                with torch.no_grad():
                    output = model_new(*new_inputs)
                new_inputs = None

                cmp = _compare_outputs(output, expected, atol, rtol)
                trial_info["max_abs_error"] = cmp.get("max_abs_error", float("inf"))
                trial_info["mean_abs_error"] = cmp.get("mean_abs_error", float("inf"))

                if cmp["match"]:
                    trial_info["status"] = "PASS"
                    results["trials_passed"] += 1
                    results["worst_max_abs_error"] = max(
                        results["worst_max_abs_error"], cmp.get("max_abs_error", 0)
                    )
                    results["worst_mean_abs_error"] = max(
                        results["worst_mean_abs_error"], cmp.get("mean_abs_error", 0)
                    )
                else:
                    trial_info["reason"] = cmp["reason"]

        except TimeoutError as e:
            trial_info["status"] = "TIMEOUT"
            trial_info["reason"] = str(e)
        except Exception as e:
            trial_info["status"] = "ERROR"
            trial_info["reason"] = f"{type(e).__name__}: {e}"
        finally:
            ref_inputs = None
            new_inputs = None
            expected = None
            output = None

        results["details"].append(trial_info)

        # Early exit on failure
        if trial_info["status"] != "PASS":
            break

    if n_trials > 0 and results["trials_passed"] == n_trials:
        results["correctness"] = "PASS"

    return results


def _find_nan_inf_paths(obj: Any, path: str = "output") -> List[str]:
    """Recursively find paths to tensors or scalars containing NaN/Inf."""
    import torch

    if isinstance(obj, torch.Tensor):
        return [path] if _has_nan_inf(obj) else []
    if isinstance(obj, (tuple, list)):
        bad: List[str] = []
        for i, item in enumerate(obj):
            bad.extend(_find_nan_inf_paths(item, f"{path}[{i}]"))
        return bad
    if isinstance(obj, Mapping):
        bad = []
        for k, v in obj.items():
            bad.extend(_find_nan_inf_paths(v, f"{path}[{k!r}]"))
        return bad
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return [path]
    if isinstance(obj, complex) and (
        math.isnan(obj.real) or math.isinf(obj.real)
        or math.isnan(obj.imag) or math.isinf(obj.imag)
    ):
        return [path]
    return []


def run_stability(
    model_new,
    get_inputs_fn: Callable,
    device: str = "cuda",
) -> Dict[str, Any]:
    """Test numerical stability: recursively check for NaN/Inf on normal inputs."""
    import torch

    dev, use_cuda = _validate_target_device(device)
    target_dev = dev if (use_cuda or dev.type == "cpu") else "cpu"
    result: Dict[str, Any] = {"stability": "PASS", "details": []}

    for trial in range(3):
        try:
            with _cuda_device_guard(dev, use_cuda):
                inputs = get_inputs_fn()
                inputs_dev = _to_device(inputs, target_dev)
                del inputs
                with torch.no_grad():
                    output = model_new(*inputs_dev)
                del inputs_dev

            bad_paths = _find_nan_inf_paths(output)
            if bad_paths:
                result["stability"] = "WARN"
                for p in bad_paths:
                    result["details"].append(f"trial {trial}: {p} contains NaN/Inf")

        except Exception as e:
            result["stability"] = "FAIL"
            result["details"].append(f"trial {trial}: {type(e).__name__}: {e}")

    return result


def _find_determinism_mismatches(a: Any, b: Any, path: str = "output") -> List[str]:
    """Recursively check bitwise/exact reproducibility across nested outputs."""
    import torch

    if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
        if a.shape != b.shape or a.dtype != b.dtype or a.device != b.device:
            return [
                f"{path}: metadata mismatch "
                f"({a.shape}/{a.dtype}/{a.device} vs {b.shape}/{b.dtype}/{b.device})"
            ]
        if not torch.equal(a, b):
            return [f"{path}: not bitwise identical"]
        return []
    if a is None and b is None:
        return []
    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
        if len(a) != len(b):
            return [f"{path}: length mismatch ({len(a)} vs {len(b)})"]
        diffs: List[str] = []
        for i, (item_a, item_b) in enumerate(zip(a, b)):
            diffs.extend(_find_determinism_mismatches(item_a, item_b, f"{path}[{i}]"))
        return diffs
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        if set(a.keys()) != set(b.keys()):
            return [
                f"{path}: keys mismatch "
                f"({sorted(a.keys(), key=repr)} vs {sorted(b.keys(), key=repr)})"
            ]
        diffs = []
        for k in a:
            diffs.extend(_find_determinism_mismatches(a[k], b[k], f"{path}[{k!r}]"))
        return diffs
    if type(a) is not type(b):
        return [f"{path}: type mismatch ({type(a).__name__} vs {type(b).__name__})"]
    if a != b:
        return [f"{path}: value mismatch ({a!r} vs {b!r})"]
    return []


def run_determinism(
    model_new,
    get_inputs_fn: Callable,
    device: str = "cuda",
) -> Dict[str, Any]:
    """Run 3 times with identical inputs, recursively check bitwise reproducibility."""
    import torch

    dev, use_cuda = _validate_target_device(device)
    target_dev = dev if (use_cuda or dev.type == "cpu") else "cpu"
    result: Dict[str, Any] = {"determinism": "PASS", "details": []}

    try:
        with _cuda_device_guard(dev, use_cuda):
            _seed_all(42)
            inputs = get_inputs_fn()
            inputs_dev = _to_device(inputs, target_dev)
            del inputs

            outputs = []
            for i in range(3):
                iter_inputs = _clone_value(inputs_dev) if i < 2 else inputs_dev
                with torch.no_grad():
                    out = model_new(*iter_inputs)
                del iter_inputs
                outputs.append(_clone_value(out))
                del out
            del inputs_dev

        for i in range(1, 3):
            diffs = _find_determinism_mismatches(outputs[0], outputs[i])
            if diffs:
                result["determinism"] = "WARN"
                for diff in diffs:
                    result["details"].append(f"run 0 vs run {i}, {diff}")

    except Exception as e:
        result["determinism"] = "ERROR"
        result["details"].append(f"{type(e).__name__}: {e}")

    return result


# ---------------------------------------------------------------------------
# Performance evaluation
# ---------------------------------------------------------------------------

def _create_l2_flush_buffer(device: str | Any):
    """Allocate a buffer larger than GPU L2 cache to flush L2 between timed runs."""
    import torch

    try:
        props = torch.cuda.get_device_properties(device)
        l2_bytes = getattr(props, "L2_cache_size", 0) or 0
        if l2_bytes > 0:
            buf_bytes = max(32 * 1024 * 1024, min(256 * 1024 * 1024, l2_bytes * 2))
        else:
            buf_bytes = 64 * 1024 * 1024
        return torch.empty(buf_bytes, dtype=torch.int8, device=device)
    except Exception:
        return None


def run_performance(
    model_new,
    model_ref,
    get_inputs_fn: Callable,
    n_warmup: int = DEFAULT_N_WARMUP,
    n_timed: int = DEFAULT_N_TIMED,
    device: str = "cuda",
    flush_l2: bool = True,
) -> Dict[str, Any]:
    """
    KernelBench-compatible performance benchmarking.

    Uses CUDA event timing (with L2 cache flushing between iterations) on GPU,
    and falls back to time.perf_counter() on CPU. Inputs are cloned outside
    the timed region so inplace=True ops never corrupt subsequent runs.
    Returns speedup = ref_time / kernel_time.
    """
    import torch

    if n_warmup < 0:
        raise ValueError(f"n_warmup must be >= 0, got {n_warmup}")
    if n_timed <= 0:
        raise ValueError(f"n_timed must be >= 1, got {n_timed}")

    dev, use_cuda = _validate_target_device(device)
    target_dev = dev if (use_cuda or dev.type == "cpu") else "cpu"

    result: Dict[str, Any] = {
        "kernel_time_ms": 0.0,
        "reference_time_ms": 0.0,
        "speedup": 0.0,
        "kernel_times": [],
        "reference_times": [],
    }

    flush_buf = None

    def _time_model(model, base_inputs, n_warm, n_iter):
        """Time a model using CUDA events bound to target_dev on GPU, or perf_counter on CPU."""
        for _ in range(n_warm):
            warm_inputs = _clone_value(base_inputs)
            with torch.no_grad():
                model(*warm_inputs)
            del warm_inputs
        if use_cuda:
            torch.cuda.synchronize(target_dev)

        times = []
        for _ in range(n_iter):
            iter_inputs = _clone_value(base_inputs)
            if use_cuda:
                if flush_buf is not None:
                    flush_buf.zero_()
                stream = torch.cuda.current_stream(target_dev)
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record(stream)
                with torch.no_grad():
                    model(*iter_inputs)
                end.record(stream)
                torch.cuda.synchronize(target_dev)
                times.append(start.elapsed_time(end))
            else:
                t0 = time.perf_counter()
                with torch.no_grad():
                    model(*iter_inputs)
                t1 = time.perf_counter()
                times.append((t1 - t0) * 1000.0)
            del iter_inputs
        return times

    try:
        with _cuda_device_guard(dev, use_cuda):
            _seed_all(0)
            inputs = get_inputs_fn()
            inputs_dev = _to_device(inputs, target_dev)
            del inputs

            flush_buf = _create_l2_flush_buffer(target_dev) if (use_cuda and flush_l2) else None

            ref_times = _time_model(model_ref, inputs_dev, n_warmup, n_timed)
            result["reference_times"] = ref_times
            result["reference_time_ms"] = _robust_median(ref_times)

            kernel_times = _time_model(model_new, inputs_dev, n_warmup, n_timed)
            result["kernel_times"] = kernel_times
            result["kernel_time_ms"] = _robust_median(kernel_times)

            if result["kernel_time_ms"] > 0:
                result["speedup"] = result["reference_time_ms"] / result["kernel_time_ms"]

    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"
    finally:
        if flush_buf is not None:
            del flush_buf

    return result


def _robust_median(times: List[float]) -> float:
    """Trimmed median: median of the middle 80% of measurements."""
    if not times:
        return 0.0
    s = sorted(times)
    n = len(s)
    trim = max(1, n // 10)
    trimmed = s[trim:n - trim] if n > 2 * trim else s
    mid = len(trimmed) // 2
    if len(trimmed) % 2 == 0:
        return (trimmed[mid - 1] + trimmed[mid]) / 2
    return trimmed[mid]


# ---------------------------------------------------------------------------
# VRAM monitoring
# ---------------------------------------------------------------------------

def get_vram_usage(device: Optional[str | Any] = None) -> Dict[str, float]:
    """Get current GPU VRAM usage in MB for the target CUDA device."""
    import torch
    if not torch.cuda.is_available():
        return {"allocated_mb": 0, "reserved_mb": 0, "peak_mb": 0}
    target_dev: Any = None
    if device is not None:
        dev, use_cuda = _validate_target_device(device)
        if not use_cuda:
            return {"allocated_mb": 0, "reserved_mb": 0, "peak_mb": 0}
        target_dev = dev
    return {
        "allocated_mb": torch.cuda.memory_allocated(target_dev) / 1e6,
        "reserved_mb": torch.cuda.memory_reserved(target_dev) / 1e6,
        "peak_mb": torch.cuda.max_memory_allocated(target_dev) / 1e6,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="KernelBench Evaluation -- Correctness + Performance",
    )
    parser.add_argument("--quick", action="store_true",
                        help="Quick mode: 3 trials, 30 timed runs")
    parser.add_argument("--correctness-only", action="store_true",
                        help="Skip performance benchmarking")
    parser.add_argument("--n-trials", type=int, default=None,
                        help=f"Correctness trials (default: {DEFAULT_N_CORRECTNESS})")
    parser.add_argument("--n-timed", type=int, default=None,
                        help=f"Timed iterations (default: {DEFAULT_N_TIMED})")
    parser.add_argument("--n-warmup", type=int, default=DEFAULT_N_WARMUP,
                        help=f"Warmup iterations (default: {DEFAULT_N_WARMUP})")
    parser.add_argument("--atol", type=float, default=DEFAULT_ATOL,
                        help=f"Absolute tolerance (default: {DEFAULT_ATOL})")
    parser.add_argument("--rtol", type=float, default=DEFAULT_RTOL,
                        help=f"Relative tolerance (default: {DEFAULT_RTOL})")
    parser.add_argument("--skip-stability", action="store_true",
                        help="Skip stability test")
    parser.add_argument("--skip-determinism", action="store_true",
                        help="Skip determinism test")
    parser.add_argument("--reference", type=str, default=None,
                        help="Path to reference .py file (default: workspace/kb_active/reference.py)")
    parser.add_argument("--kernel", type=str, default=None,
                        help="Path to candidate solution .py file (default: kernel.py)")
    parser.add_argument("--device", type=str, default=None,
                        help="Device to run on: 'cuda', 'cuda:N', or 'cpu' (default: auto-detect)")
    parser.add_argument("--seed", type=int, default=DEFAULT_INIT_SEED,
                        help=f"Deterministic seed for model instantiation (default: {DEFAULT_INIT_SEED})")
    parser.add_argument("--no-save", action="store_true",
                        help="Do not append results to results.json")

    args = parser.parse_args(argv)
    n_trials = args.n_trials if args.n_trials is not None else (3 if args.quick else DEFAULT_N_CORRECTNESS)
    n_timed = args.n_timed if args.n_timed is not None else (30 if args.quick else DEFAULT_N_TIMED)

    if n_trials <= 0:
        parser.error(f"--n-trials must be >= 1, got {n_trials}")
    if not args.correctness_only and n_timed <= 0:
        parser.error(f"--n-timed must be >= 1, got {n_timed}")
    if args.n_warmup < 0:
        parser.error(f"--n-warmup must be >= 0, got {args.n_warmup}")

    import torch
    try:
        device, use_cuda = resolve_device(args.device)
    except ValueError as e:
        parser.error(str(e))

    if device == "cpu":
        print("WARNING: No CUDA GPU detected. Results on CPU are not meaningful.")

    ref_path = Path(args.reference) if args.reference else None
    kernel_path = Path(args.kernel) if args.kernel else None

    meta = load_metadata(ref_path)
    uid = meta.get("uid", "unknown")
    name = meta.get("name", "unknown")
    level = meta.get("level", "?")

    print("=" * 65)
    print(f"KernelBench Evaluation: {uid} -- {name}")
    print(f"Level: {level} | Device: {device}")
    print("=" * 65)
    print()

    # ---- Load reference & kernel modules ----
    print(f"Loading reference model from {ref_path or (KB_ACTIVE_DIR / 'reference.py')}...")
    Model, ref_get_inputs, ref_get_init_inputs = load_reference(ref_path)

    print(f"Loading ModelNew from {kernel_path or KERNEL_PY}...")
    ModelNew, kern_get_inputs, kern_get_init_inputs, problem_meta = load_kernel(kernel_path)

    # Always prefer reference.py's input providers to prevent cheating via kernel.py
    get_inputs_fn, get_init_inputs_fn = resolve_input_providers(
        ref_get_inputs,
        ref_get_init_inputs,
        kern_get_inputs,
        kern_get_init_inputs,
    )

    target_dev = torch.device(device)
    with _cuda_device_guard(target_dev, use_cuda):
        _seed_all(args.seed)
        raw_init_args = get_init_inputs_fn()
    if raw_init_args is None:
        raw_init_args = []

    model_ref = instantiate_model(Model, raw_init_args, device=device, seed=args.seed)

    try:
        model_new = instantiate_model(ModelNew, raw_init_args, device=device, seed=args.seed)
    except Exception as e:
        print(f"\nFATAL: ModelNew instantiation failed: {e}")
        traceback.print_exc()
        _print_summary("FAIL", 0.0, uid, name, {"correctness": "FAIL"})
        sys.exit(1)

    if use_cuda:
        torch.cuda.reset_peak_memory_stats(target_dev)

    # ---- Stage 1: Correctness ----
    print(f"\n--- Stage 1: Correctness ({n_trials} trials, atol={args.atol}, rtol={args.rtol}) ---")
    correctness = run_correctness(
        model_new, model_ref, get_inputs_fn,
        n_trials=n_trials, atol=args.atol, rtol=args.rtol, device=device,
    )
    status = correctness["correctness"]
    print(f"  Trials passed: {correctness['trials_passed']}/{correctness['trials_total']}")
    if status == "PASS":
        print(f"  Worst max_abs_error: {correctness['worst_max_abs_error']:.6e}")
        print(f"  Worst mean_abs_error: {correctness['worst_mean_abs_error']:.6e}")
    else:
        for d in correctness["details"]:
            if d["status"] != "PASS":
                print(f"  Trial {d['trial']}: {d['status']} -- {d.get('reason', '?')}")
    print(f"  Result: {status}")

    # ---- Stage 2: Stability ----
    stability = {"stability": "SKIP"}
    if not args.skip_stability and status == "PASS":
        print("\n--- Stage 2: Numerical Stability ---")
        stability = run_stability(model_new, get_inputs_fn, device=device)
        print(f"  Result: {stability['stability']}")
        for d in stability.get("details", []):
            print(f"  {d}")

    # ---- Stage 3: Determinism ----
    determinism = {"determinism": "SKIP"}
    if not args.skip_determinism and status == "PASS":
        print("\n--- Stage 3: Determinism ---")
        determinism = run_determinism(model_new, get_inputs_fn, device=device)
        print(f"  Result: {determinism['determinism']}")
        for d in determinism.get("details", []):
            print(f"  {d}")

    # ---- Stage 4: Performance ----
    perf: Dict[str, Any] = {"speedup": 0.0}
    if not args.correctness_only and status == "PASS":
        print(f"\n--- Stage 4: Performance ({args.n_warmup} warmup + {n_timed} timed) ---")
        perf = run_performance(
            model_new, model_ref, get_inputs_fn,
            n_warmup=args.n_warmup, n_timed=n_timed, device=device,
        )
        print(f"  Reference time: {perf['reference_time_ms']:.4f} ms")
        print(f"  Kernel time:    {perf['kernel_time_ms']:.4f} ms")
        print(f"  Speedup:        {perf['speedup']:.3f}x")
        if "error" in perf:
            print(f"  Error:          {perf['error']}")
        if perf.get("kernel_times"):
            kt = perf["kernel_times"]
            print(f"  Kernel stats:   median={statistics.median(kt):.4f}ms, "
                  f"std={statistics.stdev(kt) if len(kt) > 1 else 0:.4f}ms, "
                  f"min={min(kt):.4f}ms, max={max(kt):.4f}ms")
    elif status != "PASS":
        print("\n--- Stage 4: Performance SKIPPED (correctness failed) ---")

    vram = get_vram_usage(device) if use_cuda else {}

    _print_summary(
        status, perf.get("speedup", 0.0), uid, name,
        {**correctness, **stability, **determinism, **perf, **vram},
    )
    if not args.no_save and ref_path is None and kernel_path is None:
        _save_results(uid, correctness, stability, determinism, perf, vram, meta)
    if perf.get("error"):
        sys.exit(1)


def _print_summary(
    correctness_status: str, speedup: float,
    uid: str, name: str, data: Dict[str, Any],
) -> None:
    """Print greppable summary for agent log parsing."""
    print()
    print("=" * 65)
    print("SUMMARY")
    print("=" * 65)
    print(f"problem: {uid}")
    print(f"name: {name}")
    print(f"correctness: {correctness_status}")
    print(f"speedup: {speedup:.3f}x")
    print(f"kernel_time_ms: {data.get('kernel_time_ms', 0):.4f}")
    print(f"reference_time_ms: {data.get('reference_time_ms', 0):.4f}")
    print(f"stability: {data.get('stability', 'SKIP')}")
    print(f"determinism: {data.get('determinism', 'SKIP')}")
    print(f"peak_vram_mb: {data.get('peak_mb', 0):.1f}")
    print(f"worst_max_abs_error: {data.get('worst_max_abs_error', 0):.6e}")
    if data.get("error"):
        print(f"perf_error: {data['error']}")
    for threshold in [1.0, 1.1, 1.25, 1.5, 2.0, 3.0, 5.0]:
        passes = correctness_status == "PASS" and speedup >= threshold
        print(f"fast_{threshold}: {'PASS' if passes else 'FAIL'}")
    print("=" * 65)


def _save_results(uid, correctness, stability, determinism, perf, vram, meta):
    """Append results to workspace/kb_active/results.json."""
    results_path = KB_ACTIVE_DIR / "results.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "uid": uid,
        "correctness": correctness.get("correctness", "FAIL"),
        "speedup": perf.get("speedup", 0.0),
        "kernel_time_ms": perf.get("kernel_time_ms", 0.0),
        "reference_time_ms": perf.get("reference_time_ms", 0.0),
        "worst_max_abs_error": correctness.get("worst_max_abs_error", 0.0),
        "stability": stability.get("stability", "SKIP"),
        "determinism": determinism.get("determinism", "SKIP"),
        "peak_vram_mb": vram.get("peak_mb", 0.0),
    }
    if perf.get("error"):
        entry["perf_error"] = perf["error"]
    history = []
    if results_path.exists():
        try:
            history = json.loads(results_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            history = []
    history.append(entry)
    results_path.write_text(json.dumps(history, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
