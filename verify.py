#!/usr/bin/env python3
"""
AutoKernel End-to-End Verifier -- Plug optimized kernels back into the model and verify.

Usage:
    uv run verify.py --model models/llama_7b.py --class-name LlamaModel --input-shape 1,2048
    uv run verify.py --module transformers --class-name AutoModelForCausalLM --pretrained meta-llama/Llama-2-7b-hf
    uv run verify.py --model models/llama_7b.py --class-name LlamaModel --input-shape 1,2048 --diagnose

Checks:
  1. Loads the original model
  2. Runs inference with original PyTorch ops -> captures reference output
  3. Replaces bottleneck ops with optimized Triton kernels
  4. Runs inference with optimized kernels -> captures optimized output
  5. Compares outputs (tolerance check)
  6. Benchmarks both paths -> reports end-to-end speedup
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import inspect
import json
import os
import re
import sys
import time
import traceback
import weakref
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACE_DIR = os.path.join(SCRIPT_DIR, "workspace")
ORCHESTRATION_STATE = os.path.join(WORKSPACE_DIR, "orchestration_state.json")

# Benchmarking defaults
WARMUP_RUNS = 10
TIMED_RUNS = 50

# Tolerance defaults by dtype
DEFAULT_TOLERANCES: Dict[torch.dtype, Dict[str, float]] = {
    torch.float16:  {"atol": 1e-3, "rtol": 1e-3},
    torch.bfloat16: {"atol": 2e-3, "rtol": 2e-3},
    torch.float32:  {"atol": 1e-5, "rtol": 1e-5},
}


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class KernelReplacement:
    """Describes a single kernel replacement: what to replace and with what."""
    kernel_type: str          # e.g. "matmul", "layernorm", "rmsnorm"
    rank: int                 # priority rank from profiling
    speedup: Optional[float]  # individual kernel speedup (may be None)
    optimized_path: str       # path to optimized kernel .py file
    module_fn: Optional[Callable] = None  # loaded kernel function


@dataclass
class VerificationResult:
    """Full verification result."""
    model_name: str = ""
    input_shape: str = ""
    dtype_str: str = ""
    gpu_name: str = ""

    # Reference run
    ref_output_shape: str = ""
    ref_latency_ms: float = 0.0

    # Optimized run
    opt_output_shape: str = ""
    opt_latency_ms: float = 0.0
    kernels_replaced: List[Dict[str, Any]] = field(default_factory=list)

    # Comparison
    correctness: str = "UNKNOWN"
    max_abs_error: float = 0.0
    mean_abs_error: float = 0.0
    has_nan: bool = False
    has_inf: bool = False

    # Summary
    end_to_end_speedup: float = 0.0


# ---------------------------------------------------------------------------
# 1. Model Loading
# ---------------------------------------------------------------------------

def load_model_from_file(model_path: str, class_name: str, **kwargs) -> nn.Module:
    """Load a model from a Python file by importing it and instantiating the class."""
    model_path = os.path.abspath(model_path)
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")

    spec = importlib.util.spec_from_file_location("user_model", model_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import model from: {model_path}")

    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    if not hasattr(mod, class_name):
        available = [n for n in dir(mod) if not n.startswith("_")]
        raise AttributeError(
            f"Class '{class_name}' not found in {model_path}. "
            f"Available names: {available}"
        )

    cls = getattr(mod, class_name)
    model = cls(**kwargs)
    return model


def load_model_from_module(module_name: str, class_name: str,
                           pretrained: Optional[str] = None, **kwargs) -> nn.Module:
    """Load a model from an installed Python module (e.g. 'transformers')."""
    try:
        mod = importlib.import_module(module_name)
    except ImportError as e:
        raise ImportError(
            f"Cannot import module '{module_name}'. Is it installed? Error: {e}"
        )

    if not hasattr(mod, class_name):
        raise AttributeError(
            f"Class '{class_name}' not found in module '{module_name}'."
        )

    cls = getattr(mod, class_name)

    if pretrained:
        # HuggingFace-style: cls.from_pretrained(...)
        if hasattr(cls, "from_pretrained"):
            model = cls.from_pretrained(pretrained, **kwargs)
        else:
            raise AttributeError(
                f"'{class_name}' has no 'from_pretrained' method. "
                f"Cannot load pretrained weights from '{pretrained}'."
            )
    else:
        model = cls(**kwargs)

    return model


def load_model(args) -> nn.Module:
    """Unified model loader from CLI args."""
    dtype = _parse_dtype(args.dtype)

    if args.model:
        print(f"Loading model from file: {args.model} (class: {args.class_name})")
        model = load_model_from_file(args.model, args.class_name)
    elif args.module:
        print(f"Loading model from module: {args.module} (class: {args.class_name})")
        extra_kwargs = {}
        if dtype == torch.float16:
            extra_kwargs["torch_dtype"] = torch.float16
        elif dtype == torch.bfloat16:
            extra_kwargs["torch_dtype"] = torch.bfloat16
        model = load_model_from_module(
            args.module, args.class_name, pretrained=args.pretrained, **extra_kwargs
        )
    else:
        raise ValueError("Must specify either --model (file path) or --module (Python module)")

    model = model.to(dtype=dtype)

    if torch.cuda.is_available():
        try:
            model = model.cuda()
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                print(f"WARNING: OOM moving model to GPU. Trying with smaller footprint...")
                torch.cuda.empty_cache()
                model = model.half().cuda()
            else:
                raise

    model.eval()
    return model


# ---------------------------------------------------------------------------
# 2. Input Generation
# ---------------------------------------------------------------------------

def _split_name_tokens(name: str) -> List[str]:
    """Split a dotted/underscored/camelCase module path into lowercase tokens."""
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name)
    return [tok for tok in re.split(r"[^a-z0-9]+", spaced.lower()) if tok]


def _is_aux_embedding_name(name: str) -> bool:
    """Return True for auxiliary embeddings (position, token-type, segment, timestep)."""
    tokens = set(_split_name_tokens(name))
    lower = name.lower()
    if any(
        tok in tokens
        for tok in ("pos", "position", "positions", "wpe", "segment", "segments", "timestep", "timesteps")
    ):
        return True
    if any(
        pat in lower
        for pat in ("token_type", "tokentype", "type_embed", "type_emb", "pos_emb", "posemb", "position_emb")
    ):
        return True
    return False


def _is_preferred_embedding_name(name: str) -> bool:
    """Return True for canonical token/word embedding attribute names."""
    tokens = set(_split_name_tokens(name))
    lower = name.lower()
    if any(tok in tokens for tok in ("word", "words", "tok", "token", "tokens", "wte", "vocab", "shared")):
        return True
    if any(pat in lower for pat in ("embed_tokens", "word_emb", "tok_emb")):
        return True
    return False


def _infer_vocab_size(model: nn.Module, default: int = 32000) -> int:
    """Infer token vocabulary size from a model's real token nn.Embedding layer."""
    get_input_emb = getattr(model, "get_input_embeddings", None)
    if callable(get_input_emb):
        try:
            emb = get_input_emb()
            if isinstance(emb, nn.Embedding) and emb.num_embeddings > 0:
                return int(emb.num_embeddings)
        except Exception:
            pass

    all_embeds: List[Tuple[str, nn.Embedding]] = [
        (name, mod)
        for name, mod in model.named_modules()
        if isinstance(mod, nn.Embedding) and mod.num_embeddings > 0
    ]
    if all_embeds:
        non_aux = [
            (name, mod)
            for name, mod in all_embeds
            if not _is_aux_embedding_name(name)
        ]
        candidates = non_aux or all_embeds
        for name, mod in candidates:
            if _is_preferred_embedding_name(name):
                return int(mod.num_embeddings)
        return int(candidates[0][1].num_embeddings)

    cfg = getattr(model, "config", None)
    cfg_vocab = getattr(cfg, "vocab_size", None)
    if isinstance(cfg_vocab, int) and cfg_vocab > 0:
        return cfg_vocab

    return default


def _accepts_explicit_kwarg(model: nn.Module, kwarg: str) -> bool:
    """Return True if model.forward explicitly declares `kwarg` as a keyword parameter."""
    try:
        sig = inspect.signature(model.forward)
    except (ValueError, TypeError):
        return False
    param = sig.parameters.get(kwarg)
    if param is None:
        return False
    return param.kind in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    )


def _is_language_model(model: nn.Module) -> bool:
    """Structurally detect whether the model expects integer token IDs.

    Unified with profile.py: checks forward() signature, get_input_embeddings(),
    and recursively walks submodules without class-name substring traps.
    """
    try:
        sig = inspect.signature(model.forward)
        params = sig.parameters
        if "input_ids" in params:
            return True
        first_param = next(iter(params.values()), None)
        if first_param is not None and first_param.name in ("pixel_values", "images", "image", "img"):
            return False
    except (ValueError, TypeError):
        pass

    get_input_emb = getattr(model, "get_input_embeddings", None)
    if callable(get_input_emb):
        try:
            emb = get_input_emb()
            if isinstance(emb, nn.Embedding):
                return True
        except Exception:
            pass

    for name, mod in model.named_modules():
        if mod is model:
            continue
        if isinstance(mod, (nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.Linear)):
            return False
        if isinstance(mod, nn.Embedding):
            if _is_aux_embedding_name(name):
                continue
            return True

    return False


def generate_sample_input(
    input_shape: str,
    dtype: torch.dtype,
    device: str = "cuda",
    seed: int = 42,
    vocab_size: int = 32000,
) -> torch.Tensor:
    """Generate a sample input tensor from a shape string like '1,2048'."""
    dims = [int(d.strip()) for d in input_shape.split(",")]
    torch.manual_seed(seed)

    if dtype in (torch.int32, torch.int64, torch.long):
        # For language models, generate token IDs within the model's vocabulary
        return torch.randint(0, max(1, vocab_size), dims, device=device, dtype=dtype)
    else:
        return torch.randn(dims, device=device, dtype=dtype)


def infer_input_type(model: nn.Module) -> str:
    """Determine if the model expects integer token IDs or float tensors."""
    return "token_ids" if _is_language_model(model) else "float"


def make_model_input(
    model: nn.Module,
    input_shape: str,
    dtype: torch.dtype,
    device: str = "cuda",
) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
    """Create an appropriate input for the model."""
    input_type = infer_input_type(model)

    if input_type == "token_ids":
        # Language model: expects integer input_ids within actual embedding vocab range
        dims = [int(d.strip()) for d in input_shape.split(",")]
        vocab_size = _infer_vocab_size(model)
        torch.manual_seed(42)
        input_ids = torch.randint(0, vocab_size, dims, device=device, dtype=torch.long)

        # Pass as keyword only when forward() explicitly accepts input_ids
        if _accepts_explicit_kwarg(model, "input_ids"):
            return {"input_ids": input_ids}
        return input_ids
    else:
        return generate_sample_input(input_shape, dtype, device)


# ---------------------------------------------------------------------------
# 3. Benchmarking
# ---------------------------------------------------------------------------

def benchmark_model(
    model: nn.Module,
    model_input: Union[torch.Tensor, Dict[str, torch.Tensor]],
    warmup: int = WARMUP_RUNS,
    timed: int = TIMED_RUNS,
) -> Tuple[Any, float]:
    """
    Benchmark model inference. Returns (output, median_latency_ms).
    Uses CUDA events for precise GPU timing.
    """
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for benchmarking.")

    def _run():
        with torch.no_grad():
            if isinstance(model_input, dict):
                return model(**model_input)
            else:
                return model(model_input)

    # Warmup
    print(f"  Warmup: {warmup} runs...", end="", flush=True)
    for _ in range(warmup):
        output = _run()
    torch.cuda.synchronize()
    print(" done")

    # Timed runs
    print(f"  Timed: {timed} runs...", end="", flush=True)
    start_events = [torch.cuda.Event(enable_timing=True) for _ in range(timed)]
    end_events = [torch.cuda.Event(enable_timing=True) for _ in range(timed)]

    torch.cuda.synchronize()
    for i in range(timed):
        start_events[i].record()
        _run()
        end_events[i].record()
    torch.cuda.synchronize()
    print(" done")

    # Compute median
    times_ms = sorted(s.elapsed_time(e) for s, e in zip(start_events, end_events))
    median_ms = times_ms[len(times_ms) // 2]

    # Final reference output (deterministic)
    with torch.no_grad():
        output = _run()
    torch.cuda.synchronize()

    return output, median_ms


# ---------------------------------------------------------------------------
# 4. Kernel Replacement
# ---------------------------------------------------------------------------

def load_orchestration_state() -> Optional[Dict]:
    """Load workspace/orchestration_state.json if it exists."""
    if not os.path.exists(ORCHESTRATION_STATE):
        return None
    with open(ORCHESTRATION_STATE, "r") as f:
        return json.load(f)


def discover_optimized_kernels() -> List[KernelReplacement]:
    """
    Find optimized kernels from the workspace directory.
    Checks orchestration_state.json first, then scans for *_optimized.py files.
    """
    replacements: List[KernelReplacement] = []

    # Strategy 1: Read orchestration state
    state = load_orchestration_state()
    if state and "kernels" in state:
        for k in state["kernels"]:
            ktype = k.get("op_type", k.get("type", "unknown"))
            rank = k.get("rank", 0)
            raw_speedup = k.get("speedup")
            if raw_speedup is None:
                raw_speedup = k.get("best_speedup")
            speedup = float(raw_speedup) if raw_speedup is not None else 0.0
            # optimized_path is not written by orchestrate.py, so derive it
            # from the kernel file path if available
            opt_path = k.get("optimized_path", "")

            if not opt_path:
                # Try to derive from the "file" key that orchestrate.py writes
                base_file = k.get("file", "")
                if base_file:
                    stem = Path(base_file).stem
                    opt_path = os.path.join(
                        WORKSPACE_DIR, f"{stem}_optimized.py"
                    )
                else:
                    # Fallback convention: workspace/kernel_{type}_{rank}_optimized.py
                    opt_path = os.path.join(
                        WORKSPACE_DIR, f"kernel_{ktype}_{rank}_optimized.py"
                    )

            if os.path.exists(opt_path) and speedup > 1.0:
                replacements.append(KernelReplacement(
                    kernel_type=ktype,
                    rank=rank,
                    speedup=speedup,
                    optimized_path=opt_path,
                ))
        return replacements

    # Strategy 2: Scan workspace directory for optimized kernel files
    if not os.path.isdir(WORKSPACE_DIR):
        return replacements

    for fname in sorted(os.listdir(WORKSPACE_DIR)):
        if fname.endswith("_optimized.py"):
            # Parse filename: kernel_{type}_{rank}_optimized.py
            # Type can be multi-word (e.g. flash_attention), so the rank
            # is always the last numeric segment before "_optimized.py".
            stem = fname.replace("_optimized.py", "")  # e.g. "kernel_flash_attention_1"
            parts = stem.split("_")
            if len(parts) >= 3 and parts[0] == "kernel":
                # Find the rank: last part that is purely numeric
                rank = 0
                rank_idx = len(parts)
                for i in range(len(parts) - 1, 0, -1):
                    if parts[i].isdigit():
                        rank = int(parts[i])
                        rank_idx = i
                        break
                # Everything between parts[1] and the rank index is the type
                ktype = "_".join(parts[1:rank_idx]) if rank_idx > 1 else parts[1]
                opt_path = os.path.join(WORKSPACE_DIR, fname)
                replacements.append(KernelReplacement(
                    kernel_type=ktype,
                    rank=rank,
                    speedup=0.0,  # Unknown without state file
                    optimized_path=opt_path,
                ))

    return replacements


def load_kernel_module(path: str) -> Any:
    """Dynamically import a kernel .py file and return the module."""
    path = os.path.abspath(path)
    module_name = f"opt_kernel_{os.path.basename(path).replace('.py', '')}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load kernel from: {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _is_oom_error(exc: BaseException) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


class _WeightCacheBudget:
    """Tracks VRAM budget for cached transposed weights across _LinearWrapper layers."""

    DEFAULT_CPU_BUDGET_BYTES = 256 * 1024 * 1024  # 256 MiB fallback for CPU/offline runs

    def __init__(self, max_bytes: int):
        self.max_bytes = max(0, int(max_bytes))
        self.used_bytes = 0
        self.exhausted = False
        self._wrappers: "weakref.WeakSet[_LinearWrapper]" = weakref.WeakSet()

    @classmethod
    def for_device(
        cls,
        device: torch.device,
        max_bytes: Optional[int] = None,
    ) -> "_WeightCacheBudget":
        if max_bytes is not None:
            return cls(max_bytes)
        if device.type == "cuda" and torch.cuda.is_available():
            try:
                free_bytes, total_bytes = torch.cuda.mem_get_info(device)
                reserve = min(512 * 1024 * 1024, int(total_bytes * 0.15))
                budget = max(0, int((free_bytes - reserve) * 0.5))
                return cls(budget)
            except Exception:
                return cls(0)
        return cls(cls.DEFAULT_CPU_BUDGET_BYTES)

    def try_reserve(self, nbytes: int) -> bool:
        if self.exhausted or nbytes <= 0 or (self.used_bytes + nbytes) > self.max_bytes:
            return False
        self.used_bytes += nbytes
        return True

    def release(self, nbytes: int) -> None:
        if nbytes > 0:
            self.used_bytes = max(0, self.used_bytes - nbytes)

    def register(self, wrapper: "_LinearWrapper") -> None:
        self._wrappers.add(wrapper)

    def evict_all(self, disable: bool = False) -> None:
        if disable:
            self.exhausted = True
        wrappers = list(self._wrappers)
        self._wrappers.clear()
        for w in wrappers:
            w.clear_cache()
        self.used_bytes = 0


class _LinearWrapper(nn.Module):
    """Wraps nn.Linear to use an optimized matmul kernel_fn with VRAM-budgeted weight_t caching."""

    def __init__(
        self,
        original: nn.Linear,
        kernel_fn: Callable,
        cache_budget: Optional[_WeightCacheBudget] = None,
    ):
        super().__init__()
        self.original = original
        self.kernel_fn = kernel_fn
        self.weight = original.weight
        self.bias = original.bias
        # Do NOT pre-allocate transposed weights in __init__ (would double VRAM on 7B+ models).
        self._cache_budget = cache_budget
        self._weight_t: Optional[torch.Tensor] = None
        self._cached_bytes: int = 0
        self._weight_version: Optional[int] = None
        self._weight_meta: Optional[Tuple[int, Tuple[int, ...], torch.dtype, torch.device]] = None
        self._caching_disabled: bool = False

    def clear_cache(self) -> None:
        if self._weight_t is not None:
            self._weight_t = None
        if self._cached_bytes > 0 and self._cache_budget is not None:
            self._cache_budget.release(self._cached_bytes)
        self._cached_bytes = 0
        self._weight_version = None
        self._weight_meta = None

    def _get_budget(self) -> _WeightCacheBudget:
        if self._cache_budget is None:
            self._cache_budget = _WeightCacheBudget.for_device(self.weight.device)
        return self._cache_budget

    def _get_weight_t(self) -> torch.Tensor:
        meta = (
            self.weight.data_ptr(),
            tuple(self.weight.shape),
            self.weight.dtype,
            self.weight.device,
        )
        if (
            self._weight_t is not None
            and self._weight_version == self.weight._version
            and self._weight_meta == meta
        ):
            return self._weight_t

        if self._weight_t is not None:
            self.clear_cache()

        needed_bytes = self.weight.numel() * self.weight.element_size()
        budget = self._get_budget()
        if not self._caching_disabled and budget.try_reserve(needed_bytes):
            oom_hit = False
            try:
                weight_t = self.weight.detach().t().contiguous()
            except Exception as exc:
                budget.release(needed_bytes)
                if _is_oom_error(exc):
                    if exc.__traceback__ is not None:
                        traceback.clear_frames(exc.__traceback__)
                    oom_hit = True
                else:
                    raise
            if not oom_hit:
                self._weight_t = weight_t
                self._cached_bytes = needed_bytes
                self._weight_version = self.weight._version
                self._weight_meta = meta
                budget.register(self)
                return weight_t
            self._caching_disabled = True
            budget.evict_all(disable=True)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Over VRAM budget (or caching disabled after OOM): compute on the fly
        return self.weight.detach().t().contiguous()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Reshape to 2D for kernel_fn, then reshape back
        orig_shape = x.shape
        if x.dim() == 1:
            x_2d = x.unsqueeze(0)
        elif x.dim() > 2:
            x_2d = x.reshape(-1, x.shape[-1])
        else:
            x_2d = x

        # kernel_fn expects (A, B) where A @ B = C
        # For nn.Linear: output = input @ weight.T + bias
        weight_t = self._get_weight_t()
        out = self.kernel_fn(x_2d, weight_t)

        if self.bias is not None:
            out = out + self.bias

        if len(orig_shape) == 1:
            out = out.squeeze(0)
        elif len(orig_shape) > 2:
            out = out.reshape(*orig_shape[:-1], out.shape[-1])

        return out


class _LayerNormWrapper(nn.Module):
    """Wraps nn.LayerNorm to use an optimized kernel_fn."""

    def __init__(self, original: nn.LayerNorm, kernel_fn: Callable):
        super().__init__()
        self.original = original
        self.kernel_fn = kernel_fn
        self.weight = original.weight
        self.bias = original.bias
        self.eps = original.eps
        self.normalized_shape = original.normalized_shape

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Reshape if needed: kernel_fn expects (x, weight, bias[, eps])
        orig_shape = x.shape
        if x.dim() > 2:
            x_2d = x.reshape(-1, x.shape[-1])
        else:
            x_2d = x

        try:
            # Try full signature: kernel_fn(x, weight, bias, eps)
            out = self.kernel_fn(x_2d, self.weight, self.bias, self.eps)
        except TypeError:
            try:
                # Try without eps: kernel_fn(x, weight, bias)
                out = self.kernel_fn(x_2d, self.weight, self.bias)
            except TypeError:
                # Fallback: just x
                out = self.kernel_fn(x_2d)

        if len(orig_shape) > 2:
            out = out.reshape(orig_shape)

        return out


class _RMSNormWrapper(nn.Module):
    """Wraps torch.nn.RMSNorm and custom RMSNorm modules to use an optimized kernel_fn."""

    def __init__(self, original: nn.Module, kernel_fn: Callable):
        super().__init__()
        self.original = original
        self.kernel_fn = kernel_fn
        # nn.RMSNorm may have weight=None (elementwise_affine=False) and eps=None
        self.weight = getattr(original, "weight", None)
        self.eps = getattr(original, "eps", 1e-6)
        self.normalized_shape = getattr(original, "normalized_shape", None)
        self._ones_cache: Optional[torch.Tensor] = None
        self._ones_cache_key: Optional[Tuple[int, torch.device, torch.dtype]] = None

    def _get_weight(self, x_2d: torch.Tensor) -> torch.Tensor:
        if self.weight is not None:
            return self.weight
        key = (x_2d.shape[-1], x_2d.device, x_2d.dtype)
        if self._ones_cache is None or self._ones_cache_key != key:
            self._ones_cache = torch.ones(
                x_2d.shape[-1], device=x_2d.device, dtype=x_2d.dtype
            )
            self._ones_cache_key = key
        return self._ones_cache

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if isinstance(self.normalized_shape, (tuple, list)) and len(self.normalized_shape) != 1:
            return self.original(x)

        orig_shape = x.shape
        if x.dim() == 1:
            x_2d = x.unsqueeze(0)
        elif x.dim() > 2:
            x_2d = x.reshape(-1, x.shape[-1])
        else:
            x_2d = x

        # Match torch.nn.RMSNorm default eps semantics: finfo of promoted compute dtype
        # (at least float32, avoiding fp16/bf16 finfo.eps 65,536x error).
        eps = (
            self.eps
            if self.eps is not None
            else torch.finfo(torch.promote_types(x_2d.dtype, torch.float32)).eps
        )
        weight = self._get_weight(x_2d)

        try:
            out = self.kernel_fn(x_2d, weight, eps)
        except TypeError:
            try:
                out = self.kernel_fn(x_2d, weight)
            except TypeError:
                out = self.kernel_fn(x_2d)

        if len(orig_shape) != 2:
            out = out.reshape(orig_shape)

        return out


_WRAPPER_TYPES = (_LinearWrapper, _LayerNormWrapper, _RMSNormWrapper)


class OptimizedModelContext:
    """
    Context manager that patches a model's submodules to use optimized Triton kernels.

    Usage:
        with OptimizedModelContext(model, replacements) as patched_model:
            output = patched_model(input)
    """

    def __init__(
        self,
        model: nn.Module,
        replacements: List[KernelReplacement],
        weight_cache_budget_bytes: Optional[int] = None,
    ):
        self.model = model
        self.replacements = replacements
        self.weight_cache_budget_bytes = weight_cache_budget_bytes
        self._original_modules: Dict[str, nn.Module] = {}
        self._applied: List[str] = []
        self._weight_cache_budgets: Dict[torch.device, _WeightCacheBudget] = {}

    def _set_module_by_name(self, name: str, module: nn.Module) -> None:
        parts = name.split(".")
        parent = self.model
        for p in parts[:-1]:
            parent = getattr(parent, p)
        setattr(parent, parts[-1], module)

    def _restore(self) -> None:
        for budget in self._weight_cache_budgets.values():
            budget.evict_all()
        self._weight_cache_budgets.clear()
        for name, original in reversed(list(self._original_modules.items())):
            self._set_module_by_name(name, original)
        self._original_modules.clear()
        self._applied.clear()

    def _iter_unwrapped_modules(self) -> List[Tuple[str, nn.Module]]:
        """Walk module tree without entering wrapper submodules (prevents double-wrapping .original)."""
        result: List[Tuple[str, nn.Module]] = []

        def _walk(mod: nn.Module, prefix: str) -> None:
            for child_name, child in mod.named_children():
                if child is None:
                    continue
                full_name = f"{prefix}.{child_name}" if prefix else child_name
                if isinstance(child, _WRAPPER_TYPES):
                    continue
                result.append((full_name, child))
                _walk(child, full_name)

        _walk(self.model, "")
        return result

    def _get_weight_cache_budget(self, device: torch.device) -> _WeightCacheBudget:
        budget = self._weight_cache_budgets.get(device)
        if budget is None:
            budget = _WeightCacheBudget.for_device(device, self.weight_cache_budget_bytes)
            self._weight_cache_budgets[device] = budget
        return budget

    def __enter__(self) -> nn.Module:
        try:
            for repl in self.replacements:
                if repl.module_fn is None:
                    try:
                        kernel_mod = load_kernel_module(repl.optimized_path)
                        if not hasattr(kernel_mod, "kernel_fn"):
                            print(f"  WARNING: {repl.optimized_path} has no kernel_fn, skipping")
                            continue
                        repl.module_fn = kernel_mod.kernel_fn
                    except Exception as e:
                        print(f"  WARNING: Failed to load {repl.optimized_path}: {e}")
                        continue

                replaced = self._apply_replacement(repl)
                if replaced > 0:
                    sp = repl.speedup if repl.speedup is not None else 0.0
                    self._applied.append(
                        f"  {repl.kernel_type} (rank {repl.rank}): "
                        f"{sp:.1f}x -> {repl.optimized_path}"
                    )

            return self.model
        except BaseException:
            # Roll back any layers already replaced before propagating the exception
            self._restore()
            raise

    def __exit__(self, *exc):
        self._restore()

    def _apply_replacement(self, repl: KernelReplacement) -> int:
        """
        Replace matching modules in the model. Returns number of modules replaced.
        """
        count = 0

        if repl.kernel_type == "matmul":
            count = self._replace_linear_modules(repl)
        elif repl.kernel_type == "layernorm":
            count = self._replace_layernorm_modules(repl)
        elif repl.kernel_type == "rmsnorm":
            count = self._replace_rmsnorm_modules(repl)
        else:
            print(f"  NOTE: No replacement strategy for kernel type '{repl.kernel_type}'. "
                  f"Skipping. (Supported: matmul, layernorm, rmsnorm)")

        return count

    def _replace_linear_modules(self, repl: KernelReplacement) -> int:
        """Replace all nn.Linear modules with optimized matmul wrapper."""
        count = 0
        for name, module in self._iter_unwrapped_modules():
            if isinstance(module, nn.Linear):
                budget = self._get_weight_cache_budget(module.weight.device)
                wrapper = _LinearWrapper(module, repl.module_fn, cache_budget=budget)
                self._set_module_by_name(name, wrapper)
                self._original_modules[name] = module
                count += 1
        return count

    def _replace_layernorm_modules(self, repl: KernelReplacement) -> int:
        """Replace all nn.LayerNorm modules with optimized wrapper."""
        count = 0
        for name, module in self._iter_unwrapped_modules():
            if isinstance(module, nn.LayerNorm):
                wrapper = _LayerNormWrapper(module, repl.module_fn)
                self._set_module_by_name(name, wrapper)
                self._original_modules[name] = module
                count += 1
        return count

    def _replace_rmsnorm_modules(self, repl: KernelReplacement) -> int:
        """
        Replace torch.nn.RMSNorm (single trailing dim) and custom RMSNorm modules.
        """
        count = 0
        rmsnorm_cls = getattr(nn, "RMSNorm", None)
        rmsnorm_names = {"RMSNorm", "LlamaRMSNorm", "T5LayerNorm", "GemmaRMSNorm"}

        for name, module in self._iter_unwrapped_modules():
            cls_name = type(module).__name__
            is_builtin_rmsnorm = rmsnorm_cls is not None and isinstance(module, rmsnorm_cls)
            # Match torch.nn.RMSNorm, known class names, or norm-like modules with weight & eps and no bias
            is_rmsnorm = (
                is_builtin_rmsnorm
                or cls_name in rmsnorm_names
                or (hasattr(module, "weight")
                    and hasattr(module, "eps")
                    and not hasattr(module, "bias")
                    and cls_name.lower().endswith("norm")
                    and not isinstance(module, nn.LayerNorm))
            )

            if is_rmsnorm:
                norm_shape = getattr(module, "normalized_shape", None)
                if isinstance(norm_shape, (tuple, list)) and len(norm_shape) != 1:
                    continue
                wrapper = _RMSNormWrapper(module, repl.module_fn)
                self._set_module_by_name(name, wrapper)
                self._original_modules[name] = module
                count += 1
        return count

    @property
    def applied_summary(self) -> List[str]:
        return self._applied


# ---------------------------------------------------------------------------
# 5. Output Comparison
# ---------------------------------------------------------------------------

def extract_tensor(output: Any) -> torch.Tensor:
    """
    Extract a single tensor from model output, which might be a tuple, dict,
    or ModelOutput-like object.
    """
    if isinstance(output, torch.Tensor):
        return output

    # HuggingFace ModelOutput or similar dataclass-like object
    if hasattr(output, "logits"):
        return output.logits
    if hasattr(output, "last_hidden_state"):
        return output.last_hidden_state

    # Tuple/list: return first tensor element
    if isinstance(output, (tuple, list)):
        for item in output:
            if isinstance(item, torch.Tensor):
                return item
        # Recurse into first element
        if len(output) > 0:
            return extract_tensor(output[0])

    # Dict: try common keys
    if isinstance(output, dict):
        for key in ["logits", "last_hidden_state", "output", "hidden_states"]:
            if key in output and isinstance(output[key], torch.Tensor):
                return output[key]
        # Return first tensor value
        for v in output.values():
            if isinstance(v, torch.Tensor):
                return v

    raise ValueError(
        f"Cannot extract tensor from output of type {type(output)}. "
        f"Consider adding support for this output format."
    )


def compare_outputs(
    ref_output: torch.Tensor,
    opt_output: torch.Tensor,
    dtype: torch.dtype,
    custom_atol: Optional[float] = None,
    custom_rtol: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Compare reference and optimized outputs. Returns comparison metrics.
    """
    result: Dict[str, Any] = {}

    # Shape check
    result["shapes_match"] = ref_output.shape == opt_output.shape
    result["ref_shape"] = str(list(ref_output.shape))
    result["opt_shape"] = str(list(opt_output.shape))

    if not result["shapes_match"]:
        result["correctness"] = "FAIL"
        result["reason"] = f"Shape mismatch: ref={result['ref_shape']}, opt={result['opt_shape']}"
        return result

    # NaN / Inf check
    ref_float = ref_output.float()
    opt_float = opt_output.float()

    result["ref_has_nan"] = bool(torch.isnan(ref_float).any())
    result["ref_has_inf"] = bool(torch.isinf(ref_float).any())
    result["opt_has_nan"] = bool(torch.isnan(opt_float).any())
    result["opt_has_inf"] = bool(torch.isinf(opt_float).any())

    if result["opt_has_nan"] and not result["ref_has_nan"]:
        result["correctness"] = "FAIL"
        result["reason"] = "Optimized output contains NaN where reference does not"
        return result

    if result["opt_has_inf"] and not result["ref_has_inf"]:
        result["correctness"] = "FAIL"
        result["reason"] = "Optimized output contains Inf where reference does not"
        return result

    # Numerical comparison
    diff = (ref_float - opt_float).abs()

    # Mask out positions where both are NaN (those are fine)
    valid_mask = ~(torch.isnan(ref_float) & torch.isnan(opt_float))
    if valid_mask.any():
        valid_diff = diff[valid_mask]
        result["max_abs_error"] = float(valid_diff.max())
        result["mean_abs_error"] = float(valid_diff.mean())
    else:
        result["max_abs_error"] = 0.0
        result["mean_abs_error"] = 0.0

    # Tolerance check
    tols = DEFAULT_TOLERANCES.get(dtype, {"atol": 1e-4, "rtol": 1e-4})
    atol = custom_atol if custom_atol is not None else tols["atol"]
    rtol = custom_rtol if custom_rtol is not None else tols["rtol"]

    # Use allclose on the valid (non-NaN) elements
    if valid_mask.any():
        passes = torch.allclose(
            ref_float[valid_mask], opt_float[valid_mask], atol=atol, rtol=rtol
        )
    else:
        passes = True

    result["correctness"] = "PASS" if passes else "FAIL"
    result["atol"] = atol
    result["rtol"] = rtol

    if not passes:
        result["reason"] = (
            f"Values exceed tolerance (atol={atol}, rtol={rtol}). "
            f"max_abs_error={result['max_abs_error']:.6e}, "
            f"mean_abs_error={result['mean_abs_error']:.6e}"
        )

    return result


# ---------------------------------------------------------------------------
# 6. Diagnosis Mode (apply kernels one at a time)
# ---------------------------------------------------------------------------

def diagnose_kernel_failures(
    model: nn.Module,
    model_input: Union[torch.Tensor, Dict[str, torch.Tensor]],
    ref_tensor: torch.Tensor,
    replacements: List[KernelReplacement],
    dtype: torch.dtype,
) -> List[Dict[str, Any]]:
    """
    Apply each kernel replacement individually to find which one causes failure.
    """
    results = []

    for repl in replacements:
        print(f"\n  Testing kernel: {repl.kernel_type} (rank {repl.rank})...")
        ctx = OptimizedModelContext(model, [repl])

        try:
            with ctx as patched_model:
                with torch.no_grad():
                    if isinstance(model_input, dict):
                        opt_output = patched_model(**model_input)
                    else:
                        opt_output = patched_model(model_input)
                torch.cuda.synchronize()

            opt_tensor = extract_tensor(opt_output)
            comp = compare_outputs(ref_tensor, opt_tensor, dtype)

            results.append({
                "kernel_type": repl.kernel_type,
                "rank": repl.rank,
                "path": repl.optimized_path,
                "correctness": comp["correctness"],
                "max_abs_error": comp.get("max_abs_error", 0.0),
                "mean_abs_error": comp.get("mean_abs_error", 0.0),
                "reason": comp.get("reason", ""),
            })

            status = comp["correctness"]
            if status == "PASS":
                print(f"    -> PASS (max_err={comp.get('max_abs_error', 0):.6e})")
            else:
                print(f"    -> FAIL: {comp.get('reason', 'unknown')}")

        except Exception as e:
            results.append({
                "kernel_type": repl.kernel_type,
                "rank": repl.rank,
                "path": repl.optimized_path,
                "correctness": "ERROR",
                "max_abs_error": float("inf"),
                "mean_abs_error": float("inf"),
                "reason": str(e),
            })
            print(f"    -> ERROR: {e}")

    return results


# ---------------------------------------------------------------------------
# 7. Output Formatting
# ---------------------------------------------------------------------------

def format_report(result: VerificationResult, diagnose_results: Optional[List] = None) -> str:
    """Format the verification result into a human-readable report."""
    lines = []
    lines.append("")
    lines.append("=== AutoKernel End-to-End Verification ===")
    lines.append("")
    lines.append(f"Model: {result.model_name}")
    lines.append(f"Input: [{result.input_shape}], dtype={result.dtype_str}")
    lines.append(f"GPU: {result.gpu_name}")

    # Reference run
    lines.append("")
    lines.append("--- Reference Run ---")
    lines.append(f"Output shape: {result.ref_output_shape}")
    lines.append(f"Latency: {result.ref_latency_ms:.1f} ms ({TIMED_RUNS} runs, median)")

    # Optimized run
    lines.append("")
    lines.append("--- Optimized Run ---")
    if result.kernels_replaced:
        lines.append("Kernels replaced:")
        for k in result.kernels_replaced:
            sp = k["speedup"] if k.get("speedup") is not None else 0.0
            lines.append(f"  {k['type']} (rank {k['rank']}): "
                         f"{sp:.1f}x -> {k['path']}")
    else:
        lines.append("Kernels replaced: none")
    lines.append(f"Output shape: {result.opt_output_shape}")
    lines.append(f"Latency: {result.opt_latency_ms:.1f} ms ({TIMED_RUNS} runs, median)")

    # Verification
    lines.append("")
    lines.append("--- Verification ---")
    lines.append(f"correctness: {result.correctness}")
    lines.append(f"max_abs_error: {result.max_abs_error:.2e}")
    lines.append(f"mean_abs_error: {result.mean_abs_error:.2e}")
    if result.has_nan:
        lines.append("WARNING: NaN detected in optimized output")
    if result.has_inf:
        lines.append("WARNING: Inf detected in optimized output")

    # Summary
    e2e_speedup = result.end_to_end_speedup if result.end_to_end_speedup is not None else 0.0
    lines.append("")
    lines.append("--- Summary ---")
    lines.append(f"original_latency_ms: {result.ref_latency_ms:.1f}")
    lines.append(f"optimized_latency_ms: {result.opt_latency_ms:.1f}")
    lines.append(f"end_to_end_speedup: {e2e_speedup:.2f}x")
    lines.append(f"kernels_replaced: {len(result.kernels_replaced)}")

    # Diagnosis
    if diagnose_results:
        lines.append("")
        lines.append("--- Diagnosis (per-kernel) ---")
        for dr in diagnose_results:
            status = dr["correctness"]
            line = f"  {dr['kernel_type']} (rank {dr['rank']}): {status}"
            if status == "PASS":
                line += f" | max_err={dr['max_abs_error']:.2e}"
            if dr.get("reason"):
                line += f" | {dr['reason']}"
            lines.append(line)

    lines.append("")
    return "\n".join(lines)


def save_verification_json(result: VerificationResult, path: str) -> None:
    """Save verification results as JSON for programmatic consumption."""
    data = {
        "model": result.model_name,
        "input_shape": result.input_shape,
        "dtype": result.dtype_str,
        "gpu": result.gpu_name,
        "reference": {
            "output_shape": result.ref_output_shape,
            "latency_ms": round(result.ref_latency_ms, 2),
        },
        "optimized": {
            "output_shape": result.opt_output_shape,
            "latency_ms": round(result.opt_latency_ms, 2),
            "kernels_replaced": result.kernels_replaced,
        },
        "verification": {
            "correctness": result.correctness,
            "max_abs_error": result.max_abs_error,
            "mean_abs_error": result.mean_abs_error,
            "has_nan": result.has_nan,
            "has_inf": result.has_inf,
        },
        "summary": {
            "original_latency_ms": round(result.ref_latency_ms, 2),
            "optimized_latency_ms": round(result.opt_latency_ms, 2),
            "end_to_end_speedup": round(
                result.end_to_end_speedup if result.end_to_end_speedup is not None else 0.0, 3
            ),
            "kernels_replaced": len(result.kernels_replaced),
        },
    }

    with open(path, "w") as f:
        json.dump(data, f, indent=2)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _parse_dtype(dtype_str: str) -> torch.dtype:
    """Parse a dtype string into a torch.dtype."""
    mapping = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "half": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
        "float": torch.float32,
    }
    key = dtype_str.lower().strip()
    if key not in mapping:
        raise ValueError(f"Unknown dtype '{dtype_str}'. Choose from: {list(mapping.keys())}")
    return mapping[key]


def _get_gpu_name() -> str:
    """Get current GPU name."""
    if torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    return "No GPU"


def _output_shape_str(output: Any) -> str:
    """Get shape string from model output."""
    try:
        t = extract_tensor(output)
        return str(list(t.shape))
    except Exception:
        return "unknown"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    global WORKSPACE_DIR, ORCHESTRATION_STATE, WARMUP_RUNS, TIMED_RUNS

    parser = argparse.ArgumentParser(
        description="AutoKernel End-to-End Verifier",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # Model loading
    model_group = parser.add_mutually_exclusive_group(required=True)
    model_group.add_argument(
        "--model", type=str,
        help="Path to a Python file containing the model class"
    )
    model_group.add_argument(
        "--module", type=str,
        help="Python module name (e.g. 'transformers')"
    )

    parser.add_argument(
        "--class-name", type=str, required=True,
        help="Name of the model class to instantiate"
    )
    parser.add_argument(
        "--pretrained", type=str, default=None,
        help="Pretrained model name/path (for HuggingFace models)"
    )
    parser.add_argument(
        "--input-shape", type=str, default="1,2048",
        help="Comma-separated input shape, e.g. '1,2048' (default: 1,2048)"
    )
    parser.add_argument(
        "--dtype", type=str, default="float16",
        help="Data type: float16, bfloat16, float32 (default: float16)"
    )

    # Benchmark tuning
    parser.add_argument(
        "--warmup", type=int, default=WARMUP_RUNS,
        help=f"Number of warmup iterations (default: {WARMUP_RUNS})"
    )
    parser.add_argument(
        "--timed", type=int, default=TIMED_RUNS,
        help=f"Number of timed iterations (default: {TIMED_RUNS})"
    )

    # Tolerance overrides
    parser.add_argument("--atol", type=float, default=None, help="Override absolute tolerance")
    parser.add_argument("--rtol", type=float, default=None, help="Override relative tolerance")

    # Modes
    parser.add_argument(
        "--diagnose", action="store_true",
        help="On failure, test each kernel replacement individually to find the culprit"
    )
    parser.add_argument(
        "--json", type=str, default=None,
        help="Save results to a JSON file at this path"
    )
    parser.add_argument(
        "--workspace", type=str, default=None,
        help="Override workspace directory (default: ./workspace)"
    )

    args = parser.parse_args()

    # Override globals if workspace specified
    if args.workspace:
        WORKSPACE_DIR = os.path.abspath(args.workspace)
        ORCHESTRATION_STATE = os.path.join(WORKSPACE_DIR, "orchestration_state.json")

    WARMUP_RUNS = args.warmup
    TIMED_RUNS = args.timed

    dtype = _parse_dtype(args.dtype)
    gpu_name = _get_gpu_name()

    print("=" * 60)
    print("  AutoKernel End-to-End Verifier")
    print("=" * 60)
    print()

    # -----------------------------------------------------------------------
    # Step 1: Discover optimized kernels
    # -----------------------------------------------------------------------
    print("Step 1: Discovering optimized kernels...")
    replacements = discover_optimized_kernels()
    if not replacements:
        print()
        print("No optimized kernels found.")
        print(f"  Searched: {WORKSPACE_DIR}")
        print(f"  State file: {ORCHESTRATION_STATE}")
        print()
        print("Run the optimization loop first to produce optimized kernels.")
        print("Expected files: workspace/kernel_<type>_<rank>_optimized.py")
        sys.exit(1)

    print(f"  Found {len(replacements)} optimized kernel(s):")
    for r in replacements:
        sp = r.speedup if r.speedup is not None else 0.0
        print(f"    {r.kernel_type} (rank {r.rank}): speedup={sp:.1f}x -> {r.optimized_path}")
    print()

    # -----------------------------------------------------------------------
    # Step 2: Load model
    # -----------------------------------------------------------------------
    print("Step 2: Loading model...")
    try:
        model = load_model(args)
        model_name = args.class_name
        if args.pretrained:
            model_name = f"{args.class_name} ({args.pretrained})"
        print(f"  Model loaded: {model_name}")
        param_count = sum(p.numel() for p in model.parameters())
        print(f"  Parameters: {param_count:,}")
    except Exception as e:
        print(f"\nERROR: Failed to load model: {e}")
        traceback.print_exc()
        sys.exit(1)
    print()

    # -----------------------------------------------------------------------
    # Step 3: Create input
    # -----------------------------------------------------------------------
    print("Step 3: Creating model input...")
    try:
        model_input = make_model_input(model, args.input_shape, dtype)
        if isinstance(model_input, dict):
            for k, v in model_input.items():
                print(f"  {k}: shape={list(v.shape)}, dtype={v.dtype}")
        else:
            print(f"  Input: shape={list(model_input.shape)}, dtype={model_input.dtype}")
    except Exception as e:
        print(f"\nERROR: Failed to create input: {e}")
        traceback.print_exc()
        sys.exit(1)
    print()

    # -----------------------------------------------------------------------
    # Step 4: Reference run
    # -----------------------------------------------------------------------
    print("Step 4: Reference run (original PyTorch ops)...")
    try:
        ref_output, ref_latency = benchmark_model(model, model_input, WARMUP_RUNS, TIMED_RUNS)
        ref_tensor = extract_tensor(ref_output)
        ref_shape_str = str(list(ref_tensor.shape))
        print(f"  Output shape: {ref_shape_str}")
        print(f"  Median latency: {ref_latency:.1f} ms")
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            print(f"\nERROR: GPU out of memory during reference run.")
            print("  Try a smaller --input-shape or a smaller model.")
            torch.cuda.empty_cache()
            sys.exit(1)
        else:
            raise
    except Exception as e:
        print(f"\nERROR: Reference run failed: {e}")
        traceback.print_exc()
        sys.exit(1)
    print()

    # -----------------------------------------------------------------------
    # Step 5: Optimized run
    # -----------------------------------------------------------------------
    print("Step 5: Optimized run (with Triton kernel replacements)...")
    ctx = OptimizedModelContext(model, replacements)
    try:
        with ctx as patched_model:
            if ctx.applied_summary:
                print("  Replacements applied:")
                for line in ctx.applied_summary:
                    print(f"  {line}")
            else:
                print("  WARNING: No kernel replacements could be applied to this model.")
                print("  The model may not contain modules matching the optimized kernel types.")

            opt_output, opt_latency = benchmark_model(
                patched_model, model_input, WARMUP_RUNS, TIMED_RUNS
            )
            opt_tensor = extract_tensor(opt_output)
            opt_shape_str = str(list(opt_tensor.shape))
            print(f"  Output shape: {opt_shape_str}")
            print(f"  Median latency: {opt_latency:.1f} ms")
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            print(f"\nERROR: GPU out of memory during optimized run.")
            print("  The optimized kernels may use more memory than expected.")
            torch.cuda.empty_cache()
            sys.exit(1)
        else:
            print(f"\nERROR: Optimized run failed: {e}")
            traceback.print_exc()
            sys.exit(1)
    except Exception as e:
        print(f"\nERROR: Optimized run failed: {e}")
        traceback.print_exc()
        sys.exit(1)
    print()

    # -----------------------------------------------------------------------
    # Step 6: Compare outputs
    # -----------------------------------------------------------------------
    print("Step 6: Comparing outputs...")
    comp = compare_outputs(ref_tensor, opt_tensor, dtype, args.atol, args.rtol)
    print(f"  correctness: {comp['correctness']}")
    print(f"  max_abs_error: {comp.get('max_abs_error', 0):.2e}")
    print(f"  mean_abs_error: {comp.get('mean_abs_error', 0):.2e}")
    if comp.get("reason"):
        print(f"  reason: {comp['reason']}")
    print()

    # -----------------------------------------------------------------------
    # Step 6b: Diagnose failures if requested
    # -----------------------------------------------------------------------
    diagnose_results = None
    if args.diagnose and comp["correctness"] == "FAIL":
        print("Step 6b: Diagnosing failure (testing each kernel individually)...")
        diagnose_results = diagnose_kernel_failures(
            model, model_input, ref_tensor, replacements, dtype
        )
        print()

    # -----------------------------------------------------------------------
    # Step 7: Build and display final report
    # -----------------------------------------------------------------------
    speedup = ref_latency / opt_latency if opt_latency > 0 else 0.0

    result = VerificationResult(
        model_name=model_name if args.pretrained else args.class_name,
        input_shape=args.input_shape,
        dtype_str=args.dtype,
        gpu_name=gpu_name,
        ref_output_shape=ref_shape_str,
        ref_latency_ms=ref_latency,
        opt_output_shape=opt_shape_str,
        opt_latency_ms=opt_latency,
        kernels_replaced=[
            {
                "type": r.kernel_type,
                "rank": r.rank,
                "speedup": r.speedup if r.speedup is not None else 0.0,
                "path": r.optimized_path,
            }
            for r in replacements
            if r.module_fn is not None
        ],
        correctness=comp["correctness"],
        max_abs_error=comp.get("max_abs_error", 0.0),
        mean_abs_error=comp.get("mean_abs_error", 0.0),
        has_nan=comp.get("opt_has_nan", False),
        has_inf=comp.get("opt_has_inf", False),
        end_to_end_speedup=speedup,
    )

    report = format_report(result, diagnose_results)
    print(report)

    # Save JSON if requested
    if args.json:
        json_path = os.path.abspath(args.json)
        save_verification_json(result, json_path)
        print(f"Results saved to: {json_path}")

    # Default: save to workspace
    default_json = os.path.join(WORKSPACE_DIR, "verification_result.json")
    os.makedirs(WORKSPACE_DIR, exist_ok=True)
    save_verification_json(result, default_json)
    print(f"Results saved to: {default_json}")

    # Exit code: 0 for PASS, 1 for FAIL
    if result.correctness != "PASS":
        sys.exit(1)


if __name__ == "__main__":
    main()
