"""Offline and GPU regression tests for kernels/cuda/_compile.py.

Run offline (CPU-only):
    CUDA_VISIBLE_DEVICES="" python -m unittest tests/test_cuda_compile.py -v

Run full (with GPU):
    python -m unittest tests/test_cuda_compile.py -v
"""

from __future__ import annotations

import errno
import multiprocessing
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from kernels.cuda import _compile  # noqa: E402


def _lock_holder_process(lock_path: str, ready_evt, release_evt) -> None:
    """Top-level multiprocessing target (spawn-safe on Windows and POSIX)."""
    with _compile._file_lock(lock_path, timeout=10.0):
        ready_evt.set()
        release_evt.wait(timeout=10.0)


def _concurrent_compile_worker(cache_dir: str, cuda_src: str, func_name: str, result_queue) -> None:
    """Top-level multiprocessing target for concurrent GPU compilation."""
    try:
        _compile._CACHE_DIR = cache_dir
        _compile._module_cache.clear()
        mod = _compile.compile_cuda(cuda_src, func_name)
        x = torch.ones(16, device="cuda", dtype=torch.float32)
        out = getattr(mod, func_name)(x)
        result_queue.put(("ok", float(out.sum().item())))
    except Exception as exc:
        result_queue.put(("err", repr(exc)))


# =========================================================================
# Offline unit tests (no GPU, no nvcc invocation)
# =========================================================================

class NvccAndArchFlagTests(unittest.TestCase):
    def test_parse_nvcc_version(self):
        samples = [
            ("Cuda compilation tools, release 12.8, V12.8.93", (12, 8)),
            ("Cuda compilation tools, release 12.9, V12.9.41", (12, 9)),
            ("Cuda compilation tools, release 11.8, V11.8.89", (11, 8)),
            ("Cuda compilation tools, release 13.0, V13.0.1", (13, 0)),
            ("no version string here", None),
        ]
        for text, expected in samples:
            with self.subTest(text=text):
                self.assertEqual(_compile._parse_nvcc_version(text), expected)

    def test_get_nvcc_version_caches_and_handles_errors(self):
        fake_proc = SimpleNamespace(
            stdout="Cuda compilation tools, release 12.8, V12.8.93\n",
            stderr="",
        )
        with patch.dict(_compile._nvcc_version_cache, {}, clear=True), \
             patch.object(_compile, "_find_nvcc", return_value="/fake/cuda/bin/nvcc"), \
             patch.object(subprocess, "run", return_value=fake_proc) as mock_run:
            self.assertEqual(_compile._get_nvcc_version(), (12, 8))
            self.assertEqual(_compile._get_nvcc_version(), (12, 8))
            self.assertEqual(mock_run.call_count, 1)

        with patch.dict(_compile._nvcc_version_cache, {}, clear=True), \
             patch.object(_compile, "_find_nvcc", return_value=None):
            self.assertIsNone(_compile._get_nvcc_version())

        with patch.dict(_compile._nvcc_version_cache, {}, clear=True), \
             patch.object(_compile, "_find_nvcc", return_value="/broken/nvcc"), \
             patch.object(subprocess, "run", side_effect=OSError("boom")):
            self.assertIsNone(_compile._get_nvcc_version())

    def test_arch_a_targets_emit_single_gencode_without_non_a_ptx(self):
        cases = [
            ((9, 0), (12, 0), "-gencode=arch=compute_90a,code=sm_90a"),
            ((10, 0), (12, 8), "-gencode=arch=compute_100a,code=sm_100a"),
            ((10, 3), (12, 9), "-gencode=arch=compute_103a,code=sm_103a"),
            ((12, 0), (12, 8), "-gencode=arch=compute_120a,code=sm_120a"),
            ((12, 0), (12, 9), "-gencode=arch=compute_120a,code=sm_120a"),
            ((12, 1), (12, 9), "-gencode=arch=compute_121a,code=sm_121a"),
            ((12, 1), (13, 0), "-gencode=arch=compute_121a,code=sm_121a"),
        ]
        for cap, nvcc_ver, expected_flag in cases:
            with self.subTest(cap=cap, nvcc_ver=nvcc_ver):
                with patch.object(torch.cuda, "is_available", return_value=True), \
                     patch.object(torch.cuda, "get_device_capability", return_value=cap):
                    flags = _compile._get_arch_flags(nvcc_version=nvcc_ver)
                self.assertEqual(flags, [expected_flag])

    def test_arch_a_nvcc_version_gating_and_safe_fallback(self):
        # sm_120 with nvcc < 12.8 must NOT emit sm_120a; falls back to portable compute_90 PTX
        with patch.object(torch.cuda, "is_available", return_value=True), \
             patch.object(torch.cuda, "get_device_capability", return_value=(12, 0)), \
             warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            flags = _compile._get_arch_flags(nvcc_version=(12, 6))
        self.assertEqual(flags, ["-gencode=arch=compute_90,code=compute_90"])
        self.assertTrue(any("sm_120a" in str(w.message) for w in caught))

        # sm_121 with nvcc 12.8 must NOT emit sm_121a or sm_120a; falls back to compute_120 PTX
        with patch.object(torch.cuda, "is_available", return_value=True), \
             patch.object(torch.cuda, "get_device_capability", return_value=(12, 1)), \
             warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            flags = _compile._get_arch_flags(nvcc_version=(12, 8))
        self.assertEqual(flags, ["-gencode=arch=compute_120,code=compute_120"])
        self.assertTrue(any("sm_121a" in str(w.message) for w in caught))

        # sm_103 with nvcc 12.8 falls back to compute_100 PTX (not 103a, not 120)
        with patch.object(torch.cuda, "is_available", return_value=True), \
             patch.object(torch.cuda, "get_device_capability", return_value=(10, 3)), \
             warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            flags = _compile._get_arch_flags(nvcc_version=(12, 8))
        self.assertEqual(flags, ["-gencode=arch=compute_100,code=compute_100"])

        # sm_90 with nvcc 11.8 falls back to non-'a' sm_90 + compute_90
        with patch.object(torch.cuda, "is_available", return_value=True), \
             patch.object(torch.cuda, "get_device_capability", return_value=(9, 0)), \
             warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            flags = _compile._get_arch_flags(nvcc_version=(11, 8))
        self.assertEqual(
            flags,
            [
                "-gencode=arch=compute_90,code=sm_90",
                "-gencode=arch=compute_90,code=compute_90",
            ],
        )

        # Unknown nvcc (None) must NOT blindly emit sm_120a
        with patch.object(torch.cuda, "is_available", return_value=True), \
             patch.object(torch.cuda, "get_device_capability", return_value=(12, 0)), \
             warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            flags = _compile._get_arch_flags(nvcc_version=None)
        self.assertEqual(flags, [])
        self.assertTrue(caught)

        # Ancient nvcc raises clear RuntimeError
        with patch.object(torch.cuda, "is_available", return_value=True), \
             patch.object(torch.cuda, "get_device_capability", return_value=(12, 0)):
            with self.assertRaises(RuntimeError):
                _compile._get_arch_flags(nvcc_version=(10, 2))

    def test_pre_hopper_and_no_cuda_arch_flags(self):
        for cap, sm in [((7, 0), "70"), ((7, 5), "75"), ((8, 0), "80"), ((8, 9), "89")]:
            with self.subTest(cap=cap):
                with patch.object(torch.cuda, "is_available", return_value=True), \
                     patch.object(torch.cuda, "get_device_capability", return_value=cap):
                    flags = _compile._get_arch_flags(nvcc_version=(12, 8))
                self.assertEqual(
                    flags,
                    [
                        f"-gencode=arch=compute_{sm},code=sm_{sm}",
                        f"-gencode=arch=compute_{sm},code=compute_{sm}",
                    ],
                )

        with patch.object(torch.cuda, "is_available", return_value=False):
            self.assertEqual(_compile._get_arch_flags(nvcc_version=(12, 8)), [])

    def test_platform_host_flags(self):
        self.assertEqual(_compile._get_default_host_flags("win32"), ["/O2"])
        self.assertEqual(_compile._get_default_host_flags("linux"), ["-O3"])
        self.assertEqual(_compile._get_default_host_flags("darwin"), ["-O3"])


class PybindDetectionTests(unittest.TestCase):
    def test_has_pybind_module_strips_comments_and_strings(self):
        false_cases = [
            "",
            "// PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {}",
            "// line continuation \\\nPYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {}",
            "/* PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {} */",
            'const char* s = "PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)";',
            r'const char* s = "escaped \" PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)";',
            'const char* r = R"(PYBIND11_MODULE(TORCH_EXTENSION_NAME, m))";',
            'const char* r = R"(\nPYBIND11_MODULE(TORCH_EXTENSION_NAME, m)\n)";',
            'const char* r = R"DELIM(PYBIND11_MODULE(TORCH_EXTENSION_NAME, m))DELIM";',
            "MY_PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {}",
        ]
        for src in false_cases:
            with self.subTest(expected=False, src=src):
                self.assertFalse(_compile._has_pybind_module(src))

        true_cases = [
            "PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def(\"f\", &f); }",
            "PYBIND11_MODULE /* comment */ (TORCH_EXTENSION_NAME, m) {}",
            "char q = '\"'; PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {}",
            'const char* s = "// not a comment"; PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {}',
            'const char* a = "/*"; PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {} const char* b = "*/";',
            "/* comment */ PYBIND11_MODULE(foo, m) {}",
        ]
        for src in true_cases:
            with self.subTest(expected=True, src=src):
                self.assertTrue(_compile._has_pybind_module(src))


class CacheHashingAndCompileWiringTests(unittest.TestCase):
    def test_hash_source_includes_all_invalidation_inputs(self):
        base = dict(
            cuda_src="cu",
            cpp_src="cpp",
            extra_cuda_cflags=["-O3"],
            extra_cflags=["-O3"],
            arch_flags=["-gencode=arch=compute_120a,code=sm_120a"],
            nvcc_version=(12, 8),
            torch_cuda_arch_list="",
            python_abi=(3, 12),
        )
        base_hash = _compile._hash_source(**base)

        mutations = {
            "cuda_src": {**base, "cuda_src": "cu2"},
            "cpp_src": {**base, "cpp_src": "cpp2"},
            "extra_cuda_cflags": {**base, "extra_cuda_cflags": ["-O3", "-DFOO=1"]},
            "extra_cflags": {**base, "extra_cflags": ["-O3", "-DBAR=1"]},
            "host_msvc_vs_gcc": {**base, "extra_cflags": ["/O2"]},
            "arch_flags": {**base, "arch_flags": ["-gencode=arch=compute_90a,code=sm_90a"]},
            "nvcc_version": {**base, "nvcc_version": (12, 9)},
            "nvcc_unknown": {**base, "nvcc_version": None},
            "torch_cuda_arch_list": {**base, "torch_cuda_arch_list": "12.0"},
            "python_abi": {**base, "python_abi": (3, 11)},
            "flag_order": {**base, "extra_cuda_cflags": ["-O2", "-O3"]},
            "flag_order_rev": {**base, "extra_cuda_cflags": ["-O3", "-O2"]},
            "delimiter_joined": {**base, "extra_cflags": ["a|b"]},
            "delimiter_split": {**base, "extra_cflags": ["a", "b"]},
        }
        hashes = {"base": base_hash}
        for label, kwargs in mutations.items():
            h = _compile._hash_source(**kwargs)
            self.assertNotEqual(h, base_hash, f"Hash did not change for {label}")
            hashes[label] = h
        self.assertEqual(len(set(hashes.values())), len(hashes))

    def test_hash_source_reads_env_torch_cuda_arch_list(self):
        with patch.dict(os.environ, {"TORCH_CUDA_ARCH_LIST": "8.0"}):
            h1 = _compile._hash_source("cu", "cpp", nvcc_version=(12, 8))
        with patch.dict(os.environ, {"TORCH_CUDA_ARCH_LIST": "12.0"}):
            h2 = _compile._hash_source("cu", "cpp", nvcc_version=(12, 8))
        self.assertNotEqual(h1, h2)

    def test_compile_cuda_with_wrapper_and_commented_pybind(self):
        calls = []

        def fake_load_inline(**kwargs):
            calls.append(kwargs)
            return object()

        with tempfile.TemporaryDirectory() as tmpdir, \
             patch.object(_compile, "_CACHE_DIR", tmpdir), \
             patch.dict(_compile._module_cache, {}, clear=True), \
             patch.object(_compile, "_get_nvcc_version", return_value=(12, 8)), \
             patch.object(torch.cuda, "is_available", return_value=False), \
             patch("torch.utils.cpp_extension.load_inline", side_effect=fake_load_inline):
            _compile.compile_cuda_with_wrapper(
                cuda_src="torch::Tensor foo_cuda(torch::Tensor x) { return x; }",
                func_name="foo",
                arg_specs=[("x", "tensor")],
                extra_cflags=["-DTEST_FLAG=1"],
            )
            # Commented-out PYBIND11_MODULE must still generate functions=[func_name]
            _compile.compile_cuda(
                cuda_src="torch::Tensor bar_cuda(torch::Tensor x) { return x; }",
                func_name="bar_cuda",
                cpp_src="// PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {}\ntorch::Tensor bar_cuda(torch::Tensor x);\n",
            )

        self.assertIsNone(calls[0]["functions"])
        self.assertEqual(len(calls[0]["cpp_sources"]), 1)
        self.assertEqual(calls[0]["cpp_sources"][0].count("PYBIND11_MODULE"), 1)
        self.assertIn("-DTEST_FLAG=1", calls[0]["extra_cflags"])

        self.assertEqual(calls[1]["functions"], ["bar_cuda"])

    def test_compile_cuda_cache_invalidation_across_flags_and_env(self):
        seen_names = []
        seen_cuda_flags = []

        def fake_load_inline(**kwargs):
            seen_names.append(kwargs["name"])
            seen_cuda_flags.append(kwargs["extra_cuda_cflags"])
            return object()

        cuda_src = "torch::Tensor bar_cuda(torch::Tensor x) { return x; }"
        with tempfile.TemporaryDirectory() as tmpdir, \
             patch.object(_compile, "_CACHE_DIR", tmpdir), \
             patch.dict(_compile._module_cache, {}, clear=True), \
             patch.object(_compile, "_get_nvcc_version", return_value=(12, 8)), \
             patch.object(torch.cuda, "is_available", return_value=True), \
             patch.object(torch.cuda, "get_device_capability", return_value=(12, 0)), \
             patch("torch.utils.cpp_extension.load_inline", side_effect=fake_load_inline):
            with patch.dict(os.environ, {"TORCH_CUDA_ARCH_LIST": ""}):
                _compile.compile_cuda(cuda_src, "bar_cuda", extra_cflags=["-DOPT=1"])
                _compile.compile_cuda(cuda_src, "bar_cuda", extra_cflags=["-DOPT=2"])
                _compile.compile_cuda(cuda_src, "bar_cuda", extra_cuda_cflags=["-arch=sm_80"])
            with patch.dict(os.environ, {"TORCH_CUDA_ARCH_LIST": "12.0"}):
                _compile.compile_cuda(cuda_src, "bar_cuda", extra_cflags=["-DOPT=1"])

        self.assertEqual(len(seen_names), 4)
        self.assertEqual(len(set(seen_names)), 4)
        # First call got sm_120a single gencode; third call used explicit -arch=sm_80 without auto arch
        self.assertIn("-gencode=arch=compute_120a,code=sm_120a", seen_cuda_flags[0])
        self.assertNotIn("-gencode=arch=compute_120,code=compute_120", seen_cuda_flags[0])
        self.assertIn("-arch=sm_80", seen_cuda_flags[2])
        self.assertNotIn("-gencode=arch=compute_120a,code=sm_120a", seen_cuda_flags[2])


class FileLockTests(unittest.TestCase):
    def test_negative_timeout_rejected(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaises(ValueError):
                with _compile._file_lock(os.path.join(tmpdir, "a.lock"), timeout=-1.0):
                    pass

    def test_interprocess_file_lock_waits_and_times_out(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            lock_path = os.path.join(tmpdir, "build.lock")
            ctx = multiprocessing.get_context("spawn")
            ready = ctx.Event()
            release = ctx.Event()
            proc = ctx.Process(target=_lock_holder_process, args=(lock_path, ready, release))
            proc.start()
            try:
                self.assertTrue(ready.wait(timeout=10.0))

                # Timeout guard prevents infinite wait while lock is held
                t_timeout_start = time.monotonic()
                with self.assertRaises(TimeoutError):
                    with _compile._file_lock(lock_path, timeout=0.12, poll_interval=0.01):
                        pass
                timeout_elapsed = time.monotonic() - t_timeout_start
                self.assertGreaterEqual(timeout_elapsed, 0.10)
                self.assertLess(timeout_elapsed, 3.0)

                # Once released by holder, lock succeeds cleanly
                t0 = time.monotonic()

                def delayed_release():
                    time.sleep(0.20)
                    release.set()

                t = threading.Thread(target=delayed_release)
                t.start()
                with _compile._file_lock(lock_path, timeout=5.0, poll_interval=0.02):
                    elapsed = time.monotonic() - t0
                t.join()
                self.assertGreaterEqual(elapsed, 0.15)
            finally:
                release.set()
                proc.join(timeout=10.0)

    def test_file_lock_retries_only_lock_errnos_posix(self):
        fake_fcntl = MagicMock()
        fake_fcntl.LOCK_EX = 2
        fake_fcntl.LOCK_NB = 4
        fake_fcntl.LOCK_UN = 8

        with tempfile.TemporaryDirectory() as tmpdir:
            lock_path = os.path.join(tmpdir, "posix.lock")

            # Non-lock OSError (EBADF) must propagate immediately on 1st try
            fake_fcntl.flock.side_effect = OSError(errno.EBADF, "Bad file descriptor")
            with patch.object(_compile, "fcntl", fake_fcntl):
                with self.assertRaises(OSError) as cm:
                    with _compile._file_lock(lock_path, timeout=1.0, poll_interval=0.01):
                        pass
            self.assertEqual(cm.exception.errno, errno.EBADF)
            self.assertEqual(fake_fcntl.flock.call_count, 1)

            # Retryable EAGAIN retries and then succeeds
            fake_fcntl.flock.reset_mock()
            fake_fcntl.flock.side_effect = [
                OSError(errno.EAGAIN, "Resource temporarily unavailable"),
                OSError(errno.EACCES, "Permission denied"),
                None,  # lock acquired
                None,  # unlock
            ]
            with patch.object(_compile, "fcntl", fake_fcntl):
                with _compile._file_lock(lock_path, timeout=1.0, poll_interval=0.005):
                    pass
            self.assertEqual(fake_fcntl.flock.call_count, 4)

    def test_file_lock_retries_only_lock_errnos_windows(self):
        fake_msvcrt = MagicMock()
        fake_msvcrt.LK_NBLCK = 2
        fake_msvcrt.LK_UNLCK = 0

        with tempfile.TemporaryDirectory() as tmpdir:
            lock_path = os.path.join(tmpdir, "win.lock")

            # Non-lock OSError (EINVAL) must NOT retry
            fake_msvcrt.locking.side_effect = OSError(errno.EINVAL, "Invalid argument")
            with patch.object(_compile, "fcntl", None), \
                 patch.object(_compile, "msvcrt", fake_msvcrt):
                with self.assertRaises(OSError) as cm:
                    with _compile._file_lock(lock_path, timeout=1.0, poll_interval=0.01):
                        pass
            self.assertEqual(cm.exception.errno, errno.EINVAL)
            self.assertEqual(fake_msvcrt.locking.call_count, 1)

            # Retryable EACCES / EDEADLK retries then succeeds
            fake_msvcrt.locking.reset_mock()
            fake_msvcrt.locking.side_effect = [
                OSError(errno.EACCES, "Permission denied"),
                OSError(errno.EDEADLK, "Deadlock avoided"),
                None,  # lock acquired
                None,  # unlock
            ]
            with patch.object(_compile, "fcntl", None), \
                 patch.object(_compile, "msvcrt", fake_msvcrt):
                with _compile._file_lock(lock_path, timeout=1.0, poll_interval=0.005):
                    pass
            self.assertEqual(fake_msvcrt.locking.call_count, 4)

            # Persistent EACCES hits timeout guard instead of looping forever
            fake_msvcrt.locking.reset_mock()
            fake_msvcrt.locking.side_effect = OSError(errno.EACCES, "Locked")
            with patch.object(_compile, "fcntl", None), \
                 patch.object(_compile, "msvcrt", fake_msvcrt):
                with self.assertRaises(TimeoutError):
                    with _compile._file_lock(lock_path, timeout=0.05, poll_interval=0.01):
                        pass


# =========================================================================
# GPU-conditional end-to-end compilation tests
# =========================================================================

@unittest.skipUnless(torch.cuda.is_available(), "CUDA GPU required")
class CompileGPUTests(unittest.TestCase):
    def test_live_gpu_nvcc_and_arch_flags(self):
        nvcc_ver = _compile._get_nvcc_version()
        self.assertIsNotNone(nvcc_ver, "nvcc should be detectable on GPU host")
        flags = _compile._get_arch_flags(nvcc_version=nvcc_ver)
        cap = torch.cuda.get_device_capability()
        if cap == (12, 0) and nvcc_ver >= (12, 8):
            self.assertEqual(flags, ["-gencode=arch=compute_120a,code=sm_120a"])
        elif cap == (12, 1) and nvcc_ver >= (12, 9):
            self.assertEqual(flags, ["-gencode=arch=compute_121a,code=sm_121a"])
        elif cap == (10, 0) and nvcc_ver >= (12, 8):
            self.assertEqual(flags, ["-gencode=arch=compute_100a,code=sm_100a"])
        elif cap == (9, 0) and nvcc_ver >= (12, 0):
            self.assertEqual(flags, ["-gencode=arch=compute_90a,code=sm_90a"])

    def test_compile_cuda_with_wrapper_end_to_end(self):
        cuda_src = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void scale_add_kernel(const float* x, float* y, float scale, int64_t n) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        y[idx] = x[idx] * scale + 1.0f;
    }
}

torch::Tensor scale_add_cuda(torch::Tensor x, double scale) {
    auto y = torch::empty_like(x);
    int64_t n = x.numel();
    int blocks = static_cast<int>((n + 255) / 256);
    scale_add_kernel<<<blocks, 256>>>(x.data_ptr<float>(), y.data_ptr<float>(), static_cast<float>(scale), n);
    return y;
}
"""
        with tempfile.TemporaryDirectory() as tmpdir, \
             patch.object(_compile, "_CACHE_DIR", tmpdir), \
             patch.dict(_compile._module_cache, {}, clear=True):
            mod = _compile.compile_cuda_with_wrapper(
                cuda_src=cuda_src,
                func_name="scale_add",
                arg_specs=[("x", "tensor"), ("scale", "float")],
                extra_cflags=["-DAUTOKERNEL_WRAPPER_TEST=1"],
            )
            x = torch.randn(1024, device="cuda", dtype=torch.float32)
            out = mod.scale_add(x, 2.5)
            torch.testing.assert_close(out, x * 2.5 + 1.0, atol=1e-5, rtol=1e-5)

    def test_compile_cuda_commented_pybind_end_to_end(self):
        cuda_src = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void add_two_kernel(const float* x, float* y, int64_t n) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        y[idx] = x[idx] + 2.0f;
    }
}

torch::Tensor add_two_cuda(torch::Tensor x) {
    auto y = torch::empty_like(x);
    int64_t n = x.numel();
    int blocks = static_cast<int>((n + 255) / 256);
    add_two_kernel<<<blocks, 256>>>(x.data_ptr<float>(), y.data_ptr<float>(), n);
    return y;
}
"""
        cpp_src = r"""
#include <torch/extension.h>
// PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { /* commented out */ }
torch::Tensor add_two_cuda(torch::Tensor x);
"""
        with tempfile.TemporaryDirectory() as tmpdir, \
             patch.object(_compile, "_CACHE_DIR", tmpdir), \
             patch.dict(_compile._module_cache, {}, clear=True):
            mod = _compile.compile_cuda(cuda_src, "add_two_cuda", cpp_src=cpp_src)
            x = torch.randn(256, device="cuda", dtype=torch.float32)
            out = mod.add_two_cuda(x)
            torch.testing.assert_close(out, x + 2.0, atol=1e-5, rtol=1e-5)

    def test_compile_cuda_cache_invalidation_end_to_end(self):
        cuda_src = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>

#ifndef AK_MUL_FACTOR
#define AK_MUL_FACTOR 1
#endif

__global__ void mul_macro_kernel(const float* x, float* y, int64_t n) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        y[idx] = x[idx] * static_cast<float>(AK_MUL_FACTOR);
    }
}

torch::Tensor mul_macro_cuda(torch::Tensor x) {
    auto y = torch::empty_like(x);
    int64_t n = x.numel();
    int blocks = static_cast<int>((n + 255) / 256);
    mul_macro_kernel<<<blocks, 256>>>(x.data_ptr<float>(), y.data_ptr<float>(), n);
    return y;
}
"""
        cpp_src = r"""
#include <torch/extension.h>
#ifndef AK_HOST_BIAS
#define AK_HOST_BIAS 0
#endif

torch::Tensor mul_macro_cuda(torch::Tensor x);

torch::Tensor mul_bias(torch::Tensor x) {
    return mul_macro_cuda(x) + static_cast<float>(AK_HOST_BIAS);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("mul_bias", &mul_bias, "mul_bias");
}
"""
        x = torch.ones(64, device="cuda", dtype=torch.float32)
        with tempfile.TemporaryDirectory() as tmpdir, \
             patch.object(_compile, "_CACHE_DIR", tmpdir), \
             patch.dict(_compile._module_cache, {}, clear=True):
            mod_a = _compile.compile_cuda(
                cuda_src,
                "mul_bias",
                cpp_src=cpp_src,
                extra_cuda_cflags=["-DAK_MUL_FACTOR=2"],
                extra_cflags=["-DAK_HOST_BIAS=3"],
            )
            mod_b = _compile.compile_cuda(
                cuda_src,
                "mul_bias",
                cpp_src=cpp_src,
                extra_cuda_cflags=["-DAK_MUL_FACTOR=4"],
                extra_cflags=["-DAK_HOST_BIAS=5"],
            )
            torch.testing.assert_close(mod_a.mul_bias(x), torch.full_like(x, 5.0))
            torch.testing.assert_close(mod_b.mul_bias(x), torch.full_like(x, 9.0))

    def test_concurrent_multiprocess_compile(self):
        cuda_src = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void add_three_kernel(const float* x, float* y, int64_t n) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        y[idx] = x[idx] + 3.0f;
    }
}

torch::Tensor add_three_cuda(torch::Tensor x) {
    auto y = torch::empty_like(x);
    int64_t n = x.numel();
    int blocks = static_cast<int>((n + 255) / 256);
    add_three_kernel<<<blocks, 256>>>(x.data_ptr<float>(), y.data_ptr<float>(), n);
    return y;
}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            ctx = multiprocessing.get_context("spawn")
            q = ctx.Queue()
            procs = [
                ctx.Process(
                    target=_concurrent_compile_worker,
                    args=(tmpdir, cuda_src, "add_three_cuda", q),
                )
                for _ in range(2)
            ]
            for p in procs:
                p.start()
            for p in procs:
                p.join(timeout=120.0)
                self.assertEqual(p.exitcode, 0)
            results = [q.get(timeout=5.0) for _ in procs]
            self.assertEqual(results, [("ok", 64.0), ("ok", 64.0)])


if __name__ == "__main__":
    unittest.main()
