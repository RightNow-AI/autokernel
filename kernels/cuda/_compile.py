"""
AutoKernel -- CUDA C++ kernel compilation utility.

Compiles CUDA C++ source strings into callable PyTorch extensions using
torch.utils.cpp_extension.load_inline(). Provides:
  - Hash-based caching (source, CUDA/host/arch flags, ABI, nvcc version, env)
  - nvcc-aware architecture auto-detection (sm_90a/sm_100a/sm_103a/sm_120a/sm_121a)
  - Platform-aware host compiler flags (MSVC /O2 vs GCC/Clang -O3)
  - Robust error handling with source-level diagnostics
  - Thread-safe and inter-process-safe compilation via bounded file locking
"""

from contextlib import contextmanager
import errno
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from typing import Optional
import warnings

import torch

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None

try:
    import msvcrt
except ImportError:  # POSIX
    msvcrt = None

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "autokernel", "cuda_build")

# Default CUDA compiler flags
_DEFAULT_CUDA_FLAGS = [
    "-O3",
    "--use_fast_math",
    "-lineinfo",
    "--expt-relaxed-constexpr",
    "-std=c++17",
]

# Minimum nvcc (major, minor) required for architecture-specific "a" targets.
# Hopper (sm_90a), datacenter Blackwell (sm_100a / sm_103a), and consumer
# Blackwell (sm_120a / sm_121a) expose wgmma / tcgen05 / TMEM / arch-specific
# MMA instructions only through the "a" suffix.
_ARCH_A_MIN_NVCC: dict[tuple[int, int], tuple[int, int]] = {
    (9, 0): (12, 0),
    (10, 0): (12, 8),
    (10, 3): (12, 9),
    (12, 0): (12, 8),
    (12, 1): (12, 9),
}

# Errnos indicating transient lock contention (safe to retry until timeout).
_RETRYABLE_LOCK_ERRNOS: frozenset[int] = frozenset(
    e for e in (
        getattr(errno, "EACCES", None),
        getattr(errno, "EAGAIN", None),
        getattr(errno, "EWOULDBLOCK", None),
        getattr(errno, "EDEADLK", None),
    )
    if e is not None
)

_DEFAULT_LOCK_TIMEOUT = 600.0
_UNSET = object()

# C/C++ lexical stripper for comments, raw/normal string literals, and char literals
_CPP_COMMENT_OR_STRING_RE = re.compile(
    r"""
      //(?:\\(?:\r?\n)|[^\n])*                       # C++ line comment (incl. line continuation)
    | /\*.*?\*/                                      # C block comment
    | (?:u8|u|U|L)?R"([^\s()\\]{0,16})\(.*?\)\1"     # C++11 raw string literal
    | (?:u8|u|U|L)?"(?:\\(?:\r\n|.)|[^"\\\n])*"      # Normal string literal
    | (?:u8|u|U|L)?'(?:\\(?:\r\n|.)|[^'\\\n])*'      # Character literal
    """,
    re.DOTALL | re.VERBOSE,
)

# Module-level caches
_module_cache: dict = {}
_nvcc_version_cache: dict[str, tuple[int, int]] = {}
_compile_lock = threading.Lock()


# ---------------------------------------------------------------------------
# Cross-platform inter-process file lock
# ---------------------------------------------------------------------------

@contextmanager
def _file_lock(
    lock_path: str,
    timeout: float = _DEFAULT_LOCK_TIMEOUT,
    poll_interval: float = 0.05,
):
    """Acquire an exclusive inter-process file lock with bounded retry.

    Retries only lock-contention errnos (EACCES / EAGAIN / EWOULDBLOCK / EDEADLK)
    and raises TimeoutError if the lock cannot be acquired within ``timeout``
    seconds. Any other OSError is propagated immediately.
    """
    if timeout < 0:
        raise ValueError(f"timeout must be non-negative, got {timeout}")

    parent = os.path.dirname(lock_path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    if fcntl is not None:
        with open(lock_path, "a+") as lock_file:
            deadline = time.monotonic() + timeout
            while True:
                try:
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except OSError as exc:
                    if exc.errno not in _RETRYABLE_LOCK_ERRNOS:
                        raise
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError(
                            f"Timed out after {timeout:.2f}s waiting for compile lock: {lock_path}"
                        ) from exc
                    time.sleep(min(poll_interval, remaining))
            try:
                yield
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
    elif msvcrt is not None:
        with open(lock_path, "a+b") as lock_file:
            deadline = time.monotonic() + timeout
            while True:
                try:
                    # Ensure at least 1 byte exists to lock on Windows
                    lock_file.seek(0, os.SEEK_END)
                    if lock_file.tell() == 0:
                        lock_file.write(b"\0")
                        lock_file.flush()
                    lock_file.seek(0)
                    msvcrt.locking(lock_file.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as exc:
                    if exc.errno not in _RETRYABLE_LOCK_ERRNOS:
                        raise
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError(
                            f"Timed out after {timeout:.2f}s waiting for compile lock: {lock_path}"
                        ) from exc
                    time.sleep(min(poll_interval, remaining))
            try:
                yield
            finally:
                lock_file.seek(0)
                msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        yield


# ---------------------------------------------------------------------------
# Compiler flag helpers, nvcc detection & architecture selection
# ---------------------------------------------------------------------------

def _get_default_host_flags(platform: Optional[str] = None) -> list[str]:
    """Return platform-appropriate host optimization flags (MSVC /O2 vs GCC -O3)."""
    plat = sys.platform if platform is None else platform
    return ["/O2"] if plat == "win32" else ["-O3"]


def _find_nvcc() -> Optional[str]:
    """Locate the nvcc executable following PyTorch's CUDA_HOME / PATH order."""
    exe = "nvcc.exe" if sys.platform == "win32" else "nvcc"
    candidates = []
    for env_var in ("CUDA_HOME", "CUDA_PATH"):
        cuda_root = os.environ.get(env_var)
        if cuda_root:
            candidates.append(os.path.join(cuda_root, "bin", exe))
            if exe != "nvcc":
                candidates.append(os.path.join(cuda_root, "bin", "nvcc"))
    for path in candidates:
        if path and os.path.isfile(path):
            return path

    which_nvcc = shutil.which("nvcc")
    if which_nvcc:
        return which_nvcc

    try:
        from torch.utils.cpp_extension import CUDA_HOME as torch_cuda_home
        if torch_cuda_home:
            path = os.path.join(torch_cuda_home, "bin", exe)
            if os.path.isfile(path):
                return path
    except Exception:
        pass

    return None


def _parse_nvcc_version(output: str) -> Optional[tuple[int, int]]:
    """Parse ``(major, minor)`` version tuple from ``nvcc --version`` output."""
    match = re.search(r"release\s+(\d+)\.(\d+)", output)
    if match:
        return int(match.group(1)), int(match.group(2))
    return None


def _get_nvcc_version() -> Optional[tuple[int, int]]:
    """Detect the active nvcc ``(major, minor)`` version, or None if unavailable."""
    nvcc_path = _find_nvcc()
    if not nvcc_path:
        return None
    if nvcc_path in _nvcc_version_cache:
        return _nvcc_version_cache[nvcc_path]

    try:
        proc = subprocess.run(
            [nvcc_path, "--version"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None

    version = _parse_nvcc_version(f"{proc.stdout}\n{proc.stderr}")
    if version is not None:
        _nvcc_version_cache[nvcc_path] = version
    return version


def _has_explicit_arch_flag(flags: list) -> bool:
    """Return True if flags already specify a CUDA architecture target."""
    prefixes = (
        "-gencode",
        "--generate-code",
        "-arch",
        "--gpu-architecture",
    )
    prefix_eq = tuple(p + "=" for p in prefixes)
    return any(
        isinstance(f, str) and (f in prefixes or f.startswith(prefix_eq))
        for f in flags
    )


def _fallback_ptx_arch(cap: tuple[int, int], nvcc_version: tuple[int, int]) -> str:
    """Return highest portable non-'a' virtual arch <= cap supported by nvcc."""
    candidates = [
        ((12, 1), "121", (12, 9)),
        ((12, 0), "120", (12, 8)),
        ((10, 3), "103", (12, 9)),
        ((10, 0), "100", (12, 8)),
        ((9, 0),  "90",  (11, 8)),
        ((8, 9),  "89",  (11, 8)),
        ((8, 6),  "86",  (11, 1)),
        ((8, 0),  "80",  (11, 0)),
    ]
    for arch_cap, arch_str, min_ver in candidates:
        # Keep datacenter Blackwell (10.x) and consumer Blackwell (12.x)
        # families distinct so we never emit cross-family PTX.
        if arch_cap[0] in (10, 12) and arch_cap[0] != cap[0]:
            continue
        if arch_cap <= cap and nvcc_version >= min_ver:
            return arch_str

    raise RuntimeError(
        f"CUDA toolkit nvcc {nvcc_version[0]}.{nvcc_version[1]} is too old "
        f"to target GPU architecture sm_{cap[0]}{cap[1]}."
    )


def _get_arch_flags(nvcc_version=_UNSET) -> list[str]:
    """Generate -gencode flags for the current GPU architecture and nvcc version.

    For architecture-specific ``sm_*a`` targets (sm_90a, sm_100a, sm_103a,
    sm_120a, sm_121a), emits only a single ``-gencode`` flag targeting the exact
    ``sm_*a`` cubin — never stacking a second non-``a`` PTX pass that would
    reject arch-specific instructions and double compile time.
    """
    if not torch.cuda.is_available():
        return []

    cap = torch.cuda.get_device_capability()
    major, minor = cap
    sm = f"{major}{minor}"

    # Pre-Hopper architectures do not use the "a" suffix: emit native cubin + PTX.
    if major < 9:
        return [
            f"-gencode=arch=compute_{sm},code=sm_{sm}",
            f"-gencode=arch=compute_{sm},code=compute_{sm}",
        ]

    nvcc_ver = _get_nvcc_version() if nvcc_version is _UNSET else nvcc_version
    if nvcc_ver is None:
        warnings.warn(
            f"Could not detect nvcc version for GPU sm_{sm}; deferring "
            f"architecture flags to PyTorch instead of emitting sm_{sm}a.",
            RuntimeWarning,
            stacklevel=2,
        )
        return []

    min_nvcc = _ARCH_A_MIN_NVCC.get(cap)
    if min_nvcc is not None and nvcc_ver >= min_nvcc:
        # Single arch-specific -gencode pass (no non-"a" PTX pass).
        return [f"-gencode=arch=compute_{sm}a,code=sm_{sm}a"]

    fallback_sm = _fallback_ptx_arch(cap, nvcc_ver)
    req_msg = (
        f" (requires nvcc >= {min_nvcc[0]}.{min_nvcc[1]} for sm_{sm}a)"
        if min_nvcc is not None
        else ""
    )
    warnings.warn(
        f"nvcc {nvcc_ver[0]}.{nvcc_ver[1]} does not support sm_{sm}a{req_msg}; "
        f"falling back to compute_{fallback_sm}.",
        RuntimeWarning,
        stacklevel=2,
    )
    if fallback_sm == sm:
        # Exact non-"a" target supported by this nvcc (e.g. sm_90 on CUDA 11.8/11.9)
        return [
            f"-gencode=arch=compute_{sm},code=sm_{sm}",
            f"-gencode=arch=compute_{sm},code=compute_{sm}",
        ]
    # Cross-arch fallback: emit portable PTX so the driver can JIT for this GPU.
    return [f"-gencode=arch=compute_{fallback_sm},code=compute_{fallback_sm}"]


# ---------------------------------------------------------------------------
# Source parsing & hashing
# ---------------------------------------------------------------------------

def _strip_cpp_comments_and_strings(src: str) -> str:
    """Strip C/C++ comments, string literals, and char literals from source."""
    return _CPP_COMMENT_OR_STRING_RE.sub(" ", src)


def _has_pybind_module(src: str) -> bool:
    """Return True if C/C++ source defines a real PYBIND11_MODULE(...) binding."""
    if not src:
        return False
    cleaned = _strip_cpp_comments_and_strings(src)
    return bool(re.search(r"\bPYBIND11_MODULE\s*\(", cleaned))


def _extract_forward_decl(cuda_src: str, func_name: str) -> str:
    """
    Extract a forward declaration for func_name from the CUDA source.

    load_inline auto-generates pybind11 bindings in main.cpp when
    ``functions=[func_name]`` is passed, but main.cpp has no visibility
    of functions defined in cuda.cu.  Providing a forward declaration in
    cpp_sources fixes the 'not declared in this scope' error.
    """
    # Match: return_type func_name(args) { ...
    pattern = (
        r"((?:torch::Tensor|std::vector<torch::Tensor>|at::Tensor|void)"
        r"\s+" + re.escape(func_name) + r"\s*\([^{]*?\))\s*\{"
    )
    match = re.search(pattern, cuda_src, re.DOTALL)
    if match:
        return match.group(1).strip() + ";"
    return ""


def _hash_source(
    cuda_src: str,
    cpp_src: str,
    extra_cuda_cflags: Optional[list] = None,
    extra_cflags: Optional[list] = None,
    arch_flags: Optional[list] = None,
    nvcc_version=_UNSET,
    torch_cuda_arch_list: Optional[str] = None,
    python_abi: Optional[tuple[int, int]] = None,
) -> str:
    """Create a deterministic cache key hash of source, flags, and toolchain state."""
    nvcc_ver = _get_nvcc_version() if nvcc_version is _UNSET else nvcc_version
    abi = sys.version_info[:2] if python_abi is None else tuple(python_abi[:2])
    arch_env = (
        os.environ.get("TORCH_CUDA_ARCH_LIST", "")
        if torch_cuda_arch_list is None
        else torch_cuda_arch_list
    )

    payload = [
        cuda_src,
        cpp_src,
        list(extra_cuda_cflags or []),
        list(extra_cflags or []),
        list(arch_flags or []),
        torch.__version__,
        torch.version.cuda or "unknown",
        f"{abi[0]}.{abi[1]}",
        f"{nvcc_ver[0]}.{nvcc_ver[1]}" if nvcc_ver is not None else "unknown",
        arch_env,
    ]
    encoded = json.dumps(payload, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


# ---------------------------------------------------------------------------
# C++ wrapper generation
# ---------------------------------------------------------------------------

def _generate_cpp_wrapper(func_name: str, arg_specs: list) -> str:
    """
    Generate a pybind11-compatible C++ wrapper that forwards torch::Tensor
    arguments to the CUDA kernel launcher.

    arg_specs: list of (name, type_str) pairs. Supported types:
        - "tensor" -> torch::Tensor
        - "int" -> int64_t
        - "float" -> double
        - "bool" -> bool
    """
    # Build function signature
    cpp_args = []
    for name, type_str in arg_specs:
        if type_str == "tensor":
            cpp_args.append(f"torch::Tensor {name}")
        elif type_str == "int":
            cpp_args.append(f"int64_t {name}")
        elif type_str == "float":
            cpp_args.append(f"double {name}")
        elif type_str == "bool":
            cpp_args.append(f"bool {name}")
        else:
            cpp_args.append(f"torch::Tensor {name}")

    args_str = ", ".join(cpp_args)
    forward_args = ", ".join(name for name, _ in arg_specs)

    wrapper = f"""
#include <torch/extension.h>

// Forward declaration of CUDA launcher (defined in .cu source)
torch::Tensor {func_name}_cuda({args_str});

// Python-facing wrapper
torch::Tensor {func_name}({args_str}) {{
    return {func_name}_cuda({forward_args});
}}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {{
    m.def("{func_name}", &{func_name}, "{func_name}");
}}
"""
    return wrapper


# ---------------------------------------------------------------------------
# Main compilation function
# ---------------------------------------------------------------------------

def compile_cuda(
    cuda_src: str,
    func_name: str,
    cpp_src: str = "",
    extra_cuda_cflags: list = None,
    extra_cflags: list = None,
    verbose: bool = False,
):
    """
    Compile CUDA C++ source into a callable PyTorch extension module.

    Parameters
    ----------
    cuda_src : str
        The CUDA C++ source code (kernel + launcher function).
        When ``cpp_src`` is omitted, the launcher must be named ``func_name``.
    func_name : str
        Name of the Python-callable function.
    cpp_src : str, optional
        Custom C++ wrapper source. If it defines ``PYBIND11_MODULE``, load_inline's
        auto-generated module binding is omitted to avoid duplicate symbols.
    extra_cuda_cflags : list, optional
        Additional nvcc flags.
    extra_cflags : list, optional
        Additional host compiler flags.
    verbose : bool
        Print compilation output.

    Returns
    -------
    module
        Compiled extension module with ``module.{func_name}(...)`` callable.
    """
    from torch.utils.cpp_extension import load_inline

    extra_cuda_list = list(extra_cuda_cflags) if extra_cuda_cflags else []
    extra_host_list = list(extra_cflags) if extra_cflags else []

    nvcc_ver = _get_nvcc_version()
    if _has_explicit_arch_flag(extra_cuda_list):
        arch_flags = []
    else:
        arch_flags = _get_arch_flags(nvcc_version=nvcc_ver)

    cuda_flags = list(_DEFAULT_CUDA_FLAGS) + arch_flags + extra_cuda_list
    host_flags = _get_default_host_flags() + extra_host_list

    # If no custom C++ source, generate a forward declaration so that the
    # auto-generated pybind11 main.cpp can see the CUDA function.
    cuda_has_pybind = _has_pybind_module(cuda_src)
    if not cpp_src:
        if cuda_has_pybind:
            cpp_src_final = ""
        else:
            fwd_decl = _extract_forward_decl(cuda_src, func_name)
            if fwd_decl:
                cpp_src_final = f"#include <torch/extension.h>\n{fwd_decl}\n"
            else:
                cpp_src_final = ""
    else:
        cpp_src_final = cpp_src

    # Avoid duplicate PYBIND11_MODULE definitions when custom source defines its own
    has_pybind = _has_pybind_module(cpp_src_final) or cuda_has_pybind
    load_functions = None if has_pybind else [func_name]

    # Hash for caching (includes source, flags, arch, ABI, nvcc, env)
    src_hash = _hash_source(
        cuda_src=cuda_src,
        cpp_src=cpp_src_final,
        extra_cuda_cflags=cuda_flags,
        extra_cflags=host_flags,
        arch_flags=arch_flags,
        nvcc_version=nvcc_ver,
    )
    cache_key = f"{func_name}_{src_hash}"

    # Check in-memory cache first
    if cache_key in _module_cache:
        return _module_cache[cache_key]

    # Ensure build directory exists
    build_dir = os.path.join(_CACHE_DIR, cache_key)
    os.makedirs(build_dir, exist_ok=True)
    lock_path = os.path.join(build_dir, ".compile.lock")

    with _compile_lock:
        # Double-check after acquiring thread lock
        if cache_key in _module_cache:
            return _module_cache[cache_key]

        with _file_lock(lock_path):
            try:
                module = load_inline(
                    name=cache_key,
                    cpp_sources=[cpp_src_final] if cpp_src_final else [],
                    cuda_sources=[cuda_src],
                    functions=load_functions,
                    extra_cuda_cflags=cuda_flags,
                    extra_cflags=host_flags,
                    build_directory=build_dir,
                    verbose=verbose,
                )
            except Exception as e:
                # Print diagnostics
                print(f"\n{'='*60}", file=sys.stderr)
                print(f"CUDA COMPILATION FAILED: {func_name}", file=sys.stderr)
                print(f"{'='*60}", file=sys.stderr)
                print(f"Error: {e}", file=sys.stderr)
                print(f"\nCUDA source ({len(cuda_src.splitlines())} lines):", file=sys.stderr)
                for i, line in enumerate(cuda_src.splitlines(), 1):
                    print(f"  {i:4d} | {line}", file=sys.stderr)
                print(f"\nCUDA flags: {' '.join(cuda_flags)}", file=sys.stderr)
                print(f"Host flags: {' '.join(host_flags)}", file=sys.stderr)
                print(f"Build dir: {build_dir}", file=sys.stderr)
                print(f"{'='*60}\n", file=sys.stderr)
                raise

            _module_cache[cache_key] = module
            return module


# ---------------------------------------------------------------------------
# Convenience: compile with auto-generated C++ wrapper
# ---------------------------------------------------------------------------

def compile_cuda_with_wrapper(
    cuda_src: str,
    func_name: str,
    arg_specs: list,
    extra_cuda_cflags: list = None,
    verbose: bool = False,
    extra_cflags: list = None,
):
    """
    Like compile_cuda, but auto-generates the C++ wrapper from arg_specs.

    Parameters
    ----------
    cuda_src : str
        CUDA source that defines ``torch::Tensor {func_name}_cuda(...)``.
    func_name : str
        Function name.
    arg_specs : list of (name, type_str) tuples
        Argument specifications. See ``_generate_cpp_wrapper`` for types.
    extra_cuda_cflags : list, optional
        Additional nvcc flags.
    verbose : bool
        Print compilation output.
    extra_cflags : list, optional
        Additional host compiler flags.
    """
    cpp_src = _generate_cpp_wrapper(func_name, arg_specs)
    return compile_cuda(
        cuda_src=cuda_src,
        func_name=func_name,
        cpp_src=cpp_src,
        extra_cuda_cflags=extra_cuda_cflags,
        extra_cflags=extra_cflags,
        verbose=verbose,
    )
