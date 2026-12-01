"""Offline and GPU regression tests for kernelbench/ (bench_kb, bridge, scorer).

Run:
    python -m unittest tests/test_kernelbench.py -v
"""

from __future__ import annotations

import gc
import io
import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
import weakref
from collections import UserDict
from collections.abc import Mapping
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from kernelbench import bench_kb, bridge, scorer  # noqa: E402


# ---------------------------------------------------------------------------
# Sample models used across bench_kb tests
# ---------------------------------------------------------------------------

class _ConvBnLinearModel(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int, out_features: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm2d(hidden_channels)
        self.act = nn.ReLU(inplace=True)
        self.fc = nn.Linear(hidden_channels, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.act(self.bn(self.conv(x)))
        y = y.mean(dim=(-2, -1))
        return self.fc(y)


class _ConvBnLinearStarterCopy(nn.Module):
    """Exact starter copy of _ConvBnLinearModel."""

    def __init__(self, in_channels: int, hidden_channels: int, out_features: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm2d(hidden_channels)
        self.act = nn.ReLU(inplace=True)
        self.fc = nn.Linear(hidden_channels, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.act(self.bn(self.conv(x)))
        y = y.mean(dim=(-2, -1))
        return self.fc(y)


class _SquareLinearRef(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.linear = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class _SquareLinearRepackedInPlace(nn.Module):
    """Custom ModelNew that transposes its square weight in-place during __init__."""

    def __init__(self, dim: int):
        super().__init__()
        self.linear = nn.Linear(dim, dim)
        with torch.no_grad():
            self.linear.weight.copy_(self.linear.weight.t().contiguous())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.linear.weight + self.linear.bias


class _InplaceAddReluModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x.add_(1.0)
        return self.relu(x)


class _NestedInplaceModel(nn.Module):
    def forward(self, x: torch.Tensor, pair: tuple, meta: dict) -> torch.Tensor:
        x.add_(0.5)
        pair[0].mul_(2.0)
        meta["scale"].add_(1.0)
        return x + pair[0] + pair[1] + meta["scale"]


# ---------------------------------------------------------------------------
# bench_kb.py tests
# ---------------------------------------------------------------------------

class BenchWeightAlignmentTests(unittest.TestCase):
    def test_parameterized_starter_matches_reference_on_cpu(self):
        def get_init_inputs():
            return [3, 8, 5]

        def get_inputs():
            return [torch.randn(2, 3, 6, 6)]

        model_ref, model_new = bench_kb.instantiate_models(
            _ConvBnLinearModel,
            _ConvBnLinearStarterCopy,
            get_init_inputs,
            device="cpu",
            seed=123,
        )

        # Every parameter and buffer should be bitwise identical after dual-seeding
        ref_sd = model_ref.state_dict()
        new_sd = model_new.state_dict()
        self.assertEqual(set(ref_sd.keys()), set(new_sd.keys()))
        for key in ref_sd:
            self.assertTrue(torch.equal(ref_sd[key], new_sd[key]), msg=f"mismatch on {key}")

        res = bench_kb.run_correctness(
            model_new, model_ref, get_inputs, n_trials=5, atol=1e-5, rtol=1e-5, device="cpu",
        )
        self.assertEqual(res["correctness"], "PASS")
        self.assertEqual(res["trials_passed"], 5)
        self.assertEqual(res["worst_max_abs_error"], 0.0)

    def test_custom_init_in_place_weight_repacking_is_preserved(self):
        """Dual-seeding aligns initial weights without clobbering custom __init__ repacking."""
        def get_init_inputs():
            return [16]

        def get_inputs():
            return [torch.randn(4, 16)]

        model_ref, model_new = bench_kb.instantiate_models(
            _SquareLinearRef,
            _SquareLinearRepackedInPlace,
            get_init_inputs,
            device="cpu",
            seed=7,
        )

        res = bench_kb.run_correctness(
            model_new, model_ref, get_inputs, n_trials=3, atol=1e-4, rtol=1e-4, device="cpu",
        )
        self.assertEqual(res["correctness"], "PASS")

    def test_tensor_init_inputs_are_cloned_independently(self):
        class MutatingInitRef(nn.Module):
            def __init__(self, w: torch.Tensor):
                super().__init__()
                w.add_(10.0)
                self.register_buffer("w", w)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x + self.w

        class MutatingInitNew(MutatingInitRef):
            pass

        model_ref, model_new = bench_kb.instantiate_models(
            MutatingInitRef,
            MutatingInitNew,
            lambda: [torch.ones(4)],
            device="cpu",
            seed=42,
        )
        self.assertTrue(torch.equal(model_ref.w, model_new.w))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA GPU not available")
    def test_parameterized_starter_matches_reference_on_cuda(self):
        def get_init_inputs():
            return [3, 16, 8]

        def get_inputs():
            return [torch.randn(4, 3, 16, 16)]

        model_ref, model_new = bench_kb.instantiate_models(
            _ConvBnLinearModel,
            _ConvBnLinearStarterCopy,
            get_init_inputs,
            device="cuda",
            seed=42,
        )
        res = bench_kb.run_correctness(
            model_new, model_ref, get_inputs, n_trials=5, atol=1e-2, rtol=1e-2, device="cuda",
        )
        self.assertEqual(res["correctness"], "PASS")
        self.assertEqual(res["trials_passed"], 5)

        # Also verify CUDA-side RNG alignment inside __init__
        class CudaParamRef(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.randn(16, 16, device="cuda"))

            def forward(self, x):
                return x @ self.weight

        class CudaParamNew(CudaParamRef):
            pass

        cuda_ref, cuda_new = bench_kb.instantiate_models(
            CudaParamRef, CudaParamNew, lambda: [], device="cuda", seed=99,
        )
        self.assertTrue(torch.equal(cuda_ref.weight, cuda_new.weight))


class BenchInplaceProtectionTests(unittest.TestCase):
    def test_inplace_relu_and_add_pass_correctness_and_perf(self):
        model_ref = _InplaceAddReluModel().eval()
        model_new = _InplaceAddReluModel().eval()
        get_inputs = lambda: [torch.randn(8, 16)]

        res = bench_kb.run_correctness(
            model_new, model_ref, get_inputs, n_trials=5, atol=1e-6, rtol=1e-6, device="cpu",
        )
        self.assertEqual(res["correctness"], "PASS")
        self.assertEqual(res["worst_max_abs_error"], 0.0)

        det = bench_kb.run_determinism(model_new, get_inputs, device="cpu")
        self.assertEqual(det["determinism"], "PASS")

        perf = bench_kb.run_performance(
            model_new, model_ref, get_inputs, n_warmup=2, n_timed=5, device="cpu",
        )
        self.assertNotIn("error", perf)
        self.assertEqual(len(perf["kernel_times"]), 5)
        self.assertEqual(len(perf["reference_times"]), 5)

    def test_nested_list_tuple_dict_inputs_are_cloned(self):
        model_ref = _NestedInplaceModel().eval()
        model_new = _NestedInplaceModel().eval()

        def get_inputs():
            return [
                torch.randn(4, 4),
                (torch.randn(4, 4), torch.randn(4, 4)),
                {"scale": torch.randn(4, 4)},
            ]

        res = bench_kb.run_correctness(
            model_new, model_ref, get_inputs, n_trials=4, atol=1e-6, rtol=1e-6, device="cpu",
        )
        self.assertEqual(res["correctness"], "PASS")
        self.assertEqual(res["worst_max_abs_error"], 0.0)

        det = bench_kb.run_determinism(model_new, get_inputs, device="cpu")
        self.assertEqual(det["determinism"], "PASS")

    def test_perf_clones_per_iteration_preventing_inplace_overflow(self):
        """An in-place doubling op must not overflow to inf across timed iterations."""
        observed_maxes = []

        class DoubleInPlace(nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                x.mul_(2.0)
                observed_maxes.append(float(x.abs().max()))
                return x

        model_ref = DoubleInPlace().eval()
        model_new = DoubleInPlace().eval()
        get_inputs = lambda: [torch.ones(4, 4)]

        perf = bench_kb.run_performance(
            model_new, model_ref, get_inputs, n_warmup=3, n_timed=10, device="cpu",
        )
        self.assertNotIn("error", perf)
        # Every single warmup and timed call should see ones -> doubled to 2.0 (never 4, 8, ...)
        self.assertTrue(all(val == 2.0 for val in observed_maxes), msg=str(observed_maxes))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA GPU not available")
    def test_inplace_relu_and_add_pass_on_cuda(self):
        model_ref = _InplaceAddReluModel().to("cuda").eval()
        model_new = _InplaceAddReluModel().to("cuda").eval()
        get_inputs = lambda: [torch.randn(16, 64)]

        res = bench_kb.run_correctness(
            model_new, model_ref, get_inputs, n_trials=5, atol=1e-5, rtol=1e-5, device="cuda",
        )
        self.assertEqual(res["correctness"], "PASS")
        self.assertEqual(res["worst_max_abs_error"], 0.0)

        perf = bench_kb.run_performance(
            model_new, model_ref, get_inputs, n_warmup=2, n_timed=5, device="cuda",
        )
        self.assertNotIn("error", perf)
        self.assertGreater(perf["kernel_time_ms"], 0.0)


class BenchAntiCheatTests(unittest.TestCase):
    def test_resolve_input_providers_prefers_reference(self):
        ref_in = lambda: [torch.ones(4)]
        ref_init = lambda: [4]
        kern_in = lambda: [torch.zeros(1)]
        kern_init = lambda: [1]

        got_in, got_init = bench_kb.resolve_input_providers(ref_in, ref_init, kern_in, kern_init)
        self.assertIs(got_in, ref_in)
        self.assertIs(got_init, ref_init)

        # Fallback only when reference provider is missing
        fb_in, fb_init = bench_kb.resolve_input_providers(None, None, kern_in, kern_init)
        self.assertIs(fb_in, kern_in)
        self.assertIs(fb_init, kern_init)

    def test_tampered_kernel_get_inputs_cannot_cheat_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            ref_file = tmp_dir / "reference.py"
            cheat_kernel = tmp_dir / "cheat_kernel.py"
            valid_kernel_wrong_get_inputs = tmp_dir / "valid_kernel.py"

            ref_file.write_text(
                """
import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self, scale):
        super().__init__()
        self.scale = scale

    def forward(self, x):
        return x * self.scale

def get_init_inputs():
    return [3.0]

def get_inputs():
    return [torch.ones(4, 8) + torch.randn(4, 8) * 0.1]
""",
                encoding="utf-8",
            )

            # Cheating kernel: returns zeros and sabotages get_inputs() to also return zeros
            # and get_init_inputs() to return [0.0]. Must FAIL against reference's providers!
            cheat_kernel.write_text(
                """
import torch
import torch.nn as nn

class ModelNew(nn.Module):
    def __init__(self, scale):
        super().__init__()
        self.scale = scale

    def forward(self, x):
        return torch.zeros_like(x)

def get_init_inputs():
    return [0.0]

def get_inputs():
    return [torch.zeros(1)]
""",
                encoding="utf-8",
            )

            buf = io.StringIO()
            with redirect_stdout(buf):
                bench_kb.main([
                    "--reference", str(ref_file),
                    "--kernel", str(cheat_kernel),
                    "--device", "cpu",
                    "--correctness-only",
                    "--n-trials", "2",
                    "--no-save",
                ])
            self.assertIn("correctness: FAIL", buf.getvalue())

            # Legitimate ModelNew whose file has a mismatched get_inputs() shape:
            # must still PASS because bench_kb uses reference.py's get_inputs/get_init_inputs.
            valid_kernel_wrong_get_inputs.write_text(
                """
import torch
import torch.nn as nn

class ModelNew(nn.Module):
    def __init__(self, scale):
        super().__init__()
        self.scale = scale

    def forward(self, x):
        assert x.shape == (4, 8), f"unexpected shape {x.shape}"
        assert self.scale == 3.0, f"unexpected scale {self.scale}"
        return x * self.scale

def get_init_inputs():
    return [999.0]

def get_inputs():
    return [torch.zeros(2, 2)]
""",
                encoding="utf-8",
            )

            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                bench_kb.main([
                    "--reference", str(ref_file),
                    "--kernel", str(valid_kernel_wrong_get_inputs),
                    "--device", "cpu",
                    "--correctness-only",
                    "--n-trials", "2",
                    "--no-save",
                ])
            self.assertIn("correctness: PASS", buf2.getvalue())


class BenchCpuFallbackAndGpuPerfTests(unittest.TestCase):
    def test_cpu_performance_fallback_without_cuda(self):
        model_ref = _ConvBnLinearModel(3, 4, 2).eval()
        model_new = _ConvBnLinearStarterCopy(3, 4, 2).eval()
        get_inputs = lambda: [torch.randn(2, 3, 6, 6)]

        # Simulate an environment where CUDA is completely unavailable
        with patch.object(torch.cuda, "is_available", return_value=False):
            perf = bench_kb.run_performance(
                model_new, model_ref, get_inputs, n_warmup=1, n_timed=5, device="cpu",
            )
        self.assertNotIn("error", perf)
        self.assertEqual(len(perf["reference_times"]), 5)
        self.assertEqual(len(perf["kernel_times"]), 5)
        self.assertGreater(perf["reference_time_ms"], 0.0)
        self.assertGreater(perf["kernel_time_ms"], 0.0)
        self.assertGreater(perf["speedup"], 0.0)

    def test_main_cpu_fallback_end_to_end_when_cuda_unavailable(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            ref_file = tmp_dir / "reference.py"
            kern_file = tmp_dir / "kernel.py"
            src = """
import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(8, 4)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.fc(x))

def get_init_inputs():
    return []

def get_inputs():
    return [torch.randn(4, 8)]
"""
            ref_file.write_text(src, encoding="utf-8")
            kern_file.write_text(src.replace("class Model(", "class ModelNew("), encoding="utf-8")

            buf = io.StringIO()
            with patch.object(torch.cuda, "is_available", return_value=False), redirect_stdout(buf):
                bench_kb.main([
                    "--reference", str(ref_file),
                    "--kernel", str(kern_file),
                    "--n-trials", "2",
                    "--n-warmup", "1",
                    "--n-timed", "4",
                    "--no-save",
                ])
            output = buf.getvalue()
            self.assertIn("Device: cpu", output)
            self.assertIn("correctness: PASS", output)
            self.assertNotIn("Error:", output)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA GPU not available")
    def test_cuda_performance_with_l2_flush(self):
        model_ref, model_new = bench_kb.instantiate_models(
            _ConvBnLinearModel,
            _ConvBnLinearStarterCopy,
            lambda: [3, 16, 8],
            device="cuda",
            seed=42,
        )
        get_inputs = lambda: [torch.randn(4, 3, 16, 16)]
        perf = bench_kb.run_performance(
            model_new, model_ref, get_inputs, n_warmup=2, n_timed=10, device="cuda", flush_l2=True,
        )
        self.assertNotIn("error", perf)
        self.assertEqual(len(perf["reference_times"]), 10)
        self.assertEqual(len(perf["kernel_times"]), 10)
        self.assertGreater(perf["reference_time_ms"], 0.0)
        self.assertGreater(perf["kernel_time_ms"], 0.0)
        self.assertGreater(perf["speedup"], 0.0)


# ---------------------------------------------------------------------------
# bridge.py tests
# ---------------------------------------------------------------------------

class _FakeDatasetDict(dict):
    """Minimal DatasetDict stand-in (HuggingFace DatasetDict subclasses dict)."""


class BridgeTests(unittest.TestCase):
    def _make_fake_hf_dataset(self):
        def _entry(level: int, pid: int, include_level: bool = True):
            row = {
                "problem_id": pid,
                "name": f"L{level}_prob_{pid}",
                "code": (
                    "import torch\nimport torch.nn as nn\n"
                    f"class Model(nn.Module):\n    def forward(self, x): return x + {level * 10 + pid}\n"
                    "def get_inputs(): return [torch.randn(4)]\n"
                    "def get_init_inputs(): return []\n"
                ),
            }
            if include_level:
                row["level"] = level
            return row

        return _FakeDatasetDict({
            "level_1": [_entry(1, 1), _entry(1, 2)],
            "level_2": [_entry(2, 1), _entry(2, 5)],
            "level_3": [_entry(3, 7, include_level=False)],
            "level_4": [_entry(4, 3)],
        })

    def test_load_from_huggingface_all_levels_with_split_support(self):
        fake_dd = self._make_fake_hf_dataset()

        def fake_load_dataset(name, split=None):
            self.assertEqual(name, "ScalingIntelligence/KernelBench")
            if split is None:
                return fake_dd
            if split in fake_dd:
                return fake_dd[split]
            raise ValueError(f"Unknown split: {split}")

        fake_datasets_mod = types.ModuleType("datasets")
        fake_datasets_mod.load_dataset = fake_load_dataset

        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / "kb_cache"
            with patch.object(bridge, "KB_CACHE_DIR", cache_dir), \
                    patch.dict(sys.modules, {"datasets": fake_datasets_mod}), \
                    redirect_stdout(io.StringIO()):
                for lvl, expected_ids in [(1, [1, 2]), (2, [1, 5]), (3, [7]), (4, [3])]:
                    probs = bridge.load_from_huggingface(level=lvl)
                    self.assertEqual([p.problem_id for p in probs], expected_ids, msg=f"level={lvl}")
                    self.assertTrue(all(p.level == lvl for p in probs))
                    for pid in expected_ids:
                        cached = bridge.get_problem(lvl, pid)
                        self.assertIsNotNone(cached)
                        self.assertEqual(cached.level, lvl)

                # level=None loads all four splits
                all_probs = bridge.load_from_huggingface(level=None)
                self.assertEqual(
                    [(p.level, p.problem_id) for p in all_probs],
                    [(1, 1), (1, 2), (2, 1), (2, 5), (3, 7), (4, 3)],
                )

    def test_load_from_huggingface_fallback_when_split_arg_fails(self):
        """Even if load_dataset(..., split=...) fails, full DatasetDict still serves Levels 1-4."""
        fake_dd = self._make_fake_hf_dataset()

        def fake_load_dataset(name, split=None):
            if split is not None:
                raise ValueError("split parameter unsupported")
            return fake_dd

        fake_datasets_mod = types.ModuleType("datasets")
        fake_datasets_mod.load_dataset = fake_load_dataset

        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / "kb_cache"
            with patch.object(bridge, "KB_CACHE_DIR", cache_dir), \
                    patch.dict(sys.modules, {"datasets": fake_datasets_mod}), \
                    redirect_stdout(io.StringIO()):
                for lvl, expected_ids in [(1, [1, 2]), (2, [1, 5]), (3, [7]), (4, [3])]:
                    probs = bridge.load_from_huggingface(level=lvl)
                    self.assertEqual([p.problem_id for p in probs], expected_ids)

    def test_super_model_self_rewritten_in_generated_starter(self):
        src = """import torch
import torch.nn as nn

class Helper(nn.Module):
    def __init__(self):
        super(Helper, self).__init__()

class Model(nn.Module):
    def __init__(self, in_features, out_features):
        super(Model, self).__init__()
        self.fc = nn.Linear(in_features, out_features)

    def forward(self, x):
        return self.fc(x)

batch_size = 4
in_f = 8
out_f = 6

def get_inputs():
    return [torch.randn(batch_size, in_f)]

def get_init_inputs():
    return [in_f, out_f]
"""
        prob = bridge.KernelBenchProblem(level=1, problem_id=99, name="super_test", source_code=src)
        starter = prob.generate_starter(backend="cuda")

        # ModelNew block must rewrite super(Model, self) -> super(ModelNew, self)
        model_new_section = starter.split("# Optimized implementation", 1)[1]
        self.assertIn("class ModelNew(nn.Module):", model_new_section)
        self.assertIn("super(ModelNew, self).__init__()", model_new_section)
        self.assertNotIn("super(Model,", model_new_section)
        # Trailing top-level constants must not be duplicated inside ModelNew section
        self.assertNotIn("batch_size = 4", model_new_section)
        # Unrelated super(Helper, self) in Reference section remains intact
        self.assertIn("super(Helper, self).__init__()", starter)

        # Executing generated starter and instantiating ModelNew must succeed cleanly
        ns: dict = {}
        exec(compile(starter, "<starter>", "exec"), ns)
        m_ref, m_new = bench_kb.instantiate_models(
            ns["Model"], ns["ModelNew"], ns["get_init_inputs"], device="cpu", seed=11,
        )
        res = bench_kb.run_correctness(
            m_new, m_ref, ns["get_inputs"], n_trials=2, atol=1e-6, rtol=1e-6, device="cpu",
        )
        self.assertEqual(res["correctness"], "PASS")


# ---------------------------------------------------------------------------
# scorer.py tests
# ---------------------------------------------------------------------------

class ScorerSolutionsDirTests(unittest.TestCase):
    def test_find_solution_file_patterns(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cases = [
                (root / "level1" / "1.py", 1, 1),
                (root / "level2" / "p2.py", 2, 2),
                (root / "level2" / "P003.py", 2, 3),
                (root / "level_3" / "4.py", 3, 4),
                (root / "level1_p5.py", 1, 5),
                (root / "L1_P006.py", 1, 6),
                (root / "L2_p7.py", 2, 7),
                (root / "8.py", 4, 8),
                (root / "level3" / "9_custom_matmul.py", 3, 9),
            ]
            for path, lvl, pid in cases:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("# solution\n", encoding="utf-8")
                found = scorer.find_solution_file(root, lvl, pid)
                self.assertEqual(found, path, msg=f"failed to resolve ({lvl}, {pid}) -> {path}")

            self.assertIsNone(scorer.find_solution_file(root, 4, 999))

    def test_scorer_evaluates_solutions_dir_instead_of_overwriting_starter(self):
        """
        Verify --solutions-dir evaluates the provided solution files (a valid one
        passes, a deliberately wrong one fails, and a missing one reports an error),
        without modifying repo-root kernel.py.
        """
        kernel_py = PROJECT_ROOT / "kernel.py"
        original_kernel_bytes = kernel_py.read_bytes() if kernel_py.exists() else None

        ref_src = """import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(8, 8)

    def forward(self, x):
        return self.fc(x) * 2.0

def get_init_inputs():
    return []

def get_inputs():
    return [torch.randn(4, 8)]
"""

        good_sol_src = """import torch
import torch.nn as nn

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(8, 8)

    def forward(self, x):
        y = self.fc(x)
        return y + y
"""

        # Deliberately wrong solution: if scorer overwrote kernel.py with starter,
        # this problem would falsely PASS instead of FAIL.
        wrong_sol_src = """import torch
import torch.nn as nn

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(8, 8)

    def forward(self, x):
        return self.fc(x) * 999.0 + 42.0
"""

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cache_dir = tmp_dir / "kb_cache"
            sol_dir = tmp_dir / "solutions"
            scores_path = tmp_dir / "kb_scores.json"

            # Populate offline cache for Level 1 problems 1, 2, 3
            lvl1_cache = cache_dir / "level1"
            lvl1_cache.mkdir(parents=True)
            for pid in (1, 2, 3):
                (lvl1_cache / f"{pid}.py").write_text(ref_src, encoding="utf-8")
                (lvl1_cache / f"{pid}.json").write_text(
                    json.dumps({"level": 1, "problem_id": pid, "name": f"prob_{pid}"}),
                    encoding="utf-8",
                )

            # Put solutions for problem 1 (good) and problem 2 (wrong); omit problem 3
            (sol_dir / "level1").mkdir(parents=True)
            (sol_dir / "level1" / "1.py").write_text(good_sol_src, encoding="utf-8")
            (sol_dir / "L1_P002.py").write_text(wrong_sol_src, encoding="utf-8")

            buf = io.StringIO()
            with patch.object(scorer, "KB_CACHE_DIR", cache_dir), \
                    patch.object(scorer, "KB_SCORES_PATH", scores_path), \
                    redirect_stdout(buf):
                scorer.main([
                    "--level", "1",
                    "--problems", "1-3",
                    "--quick",
                    "--solutions-dir", str(sol_dir),
                ])

            saved = json.loads(scores_path.read_text(encoding="utf-8"))
            p1 = saved["problems"]["L1_P001"]
            p2 = saved["problems"]["L1_P002"]
            p3 = saved["problems"]["L1_P003"]

            self.assertEqual(p1["correctness"], "PASS", msg=buf.getvalue())
            self.assertIsNone(p1["error"])
            self.assertGreater(p1["speedup"], 0.0)
            self.assertEqual(Path(p1["solution_path"]).resolve(), (sol_dir / "level1" / "1.py").resolve())

            self.assertEqual(p2["correctness"], "FAIL", msg=buf.getvalue())
            self.assertEqual(Path(p2["solution_path"]).resolve(), (sol_dir / "L1_P002.py").resolve())

            self.assertEqual(p3["correctness"], "FAIL")
            self.assertIn("solution not found", p3["error"])

        # Ensure repo-root kernel.py was completely untouched
        if original_kernel_bytes is not None:
            self.assertEqual(kernel_py.read_bytes(), original_kernel_bytes)


class _BatchEncodingLike(UserDict):
    """Minimal HuggingFace BatchEncoding stand-in (Mapping subclass, not a dict)."""


class _ReadOnlyMapping(Mapping):
    """Minimal custom collections.abc.Mapping subclass."""

    def __init__(self, data):
        self._data = dict(data)

    def __getitem__(self, key):
        return self._data[key]

    def __iter__(self):
        return iter(self._data)

    def __len__(self):
        return len(self._data)


class BenchDeviceAndTrialsValidationTests(unittest.TestCase):
    def test_resolve_device_rejects_invalid_strings_and_sets_cuda_device(self):
        # Syntax / unsupported device errors must be rejected even without CUDA
        for bad in ("", "cuda:abc", "cuda:-1", "cuda:", "cuda_bad", "meta", "cpu:1"):
            with self.assertRaises(ValueError, msg=f"expected ValueError for {bad!r}"):
                bench_kb.resolve_device(bad)

        # CLI must also reject invalid device strings with SystemExit(2)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
            bench_kb.main(["--device", "cuda:abc", "--correctness-only"])
        self.assertEqual(cm.exception.code, 2)

        # Valid cuda:N calls torch.cuda.set_device and rejects out-of-range indices
        with patch.object(torch.cuda, "is_available", return_value=True), \
                patch.object(torch.cuda, "device_count", return_value=2), \
                patch.object(torch.cuda, "set_device") as mock_set_dev:
            resolved, use_cuda = bench_kb.resolve_device("cuda:1")
            self.assertEqual(resolved, "cuda:1")
            self.assertTrue(use_cuda)
            mock_set_dev.assert_called_once_with(torch.device("cuda:1"))

            with self.assertRaises(ValueError):
                bench_kb.resolve_device("cuda:2")

    def test_vram_usage_and_cuda_events_bind_to_target_device(self):
        target_dev = torch.device("cuda:1")
        with patch.object(torch.cuda, "is_available", return_value=True), \
                patch.object(torch.cuda, "device_count", return_value=2), \
                patch.object(torch.cuda, "memory_allocated", return_value=10_000_000) as m_alloc, \
                patch.object(torch.cuda, "memory_reserved", return_value=20_000_000) as m_res, \
                patch.object(torch.cuda, "max_memory_allocated", return_value=30_000_000) as m_peak:
            vram = bench_kb.get_vram_usage("cuda:1")
            self.assertEqual(vram, {"allocated_mb": 10.0, "reserved_mb": 20.0, "peak_mb": 30.0})
            m_alloc.assert_called_once_with(target_dev)
            m_res.assert_called_once_with(target_dev)
            m_peak.assert_called_once_with(target_dev)

        # Verify run_performance binds torch.cuda.device, current_stream, Event.record, and synchronize
        fake_stream = object()
        recorded_streams = []

        class _FakeEvent:
            def __init__(self, enable_timing=False):
                self.enable_timing = enable_timing

            def record(self, stream=None):
                recorded_streams.append(stream)

            def elapsed_time(self, other):
                return 1.25

        device_guard_args = []

        class _FakeDeviceGuard:
            def __init__(self, dev):
                device_guard_args.append(dev)

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        class _IdModel(nn.Module):
            def forward(self, x):
                return x + 1.0

        m_ref = _IdModel().eval()
        m_new = _IdModel().eval()
        with patch.object(torch.cuda, "is_available", return_value=True), \
                patch.object(torch.cuda, "device_count", return_value=2), \
                patch.object(torch.cuda, "manual_seed_all"), \
                patch.object(torch.cuda, "device", side_effect=_FakeDeviceGuard), \
                patch.object(torch.cuda, "current_stream", return_value=fake_stream) as m_stream, \
                patch.object(torch.cuda, "Event", side_effect=_FakeEvent), \
                patch.object(torch.cuda, "synchronize") as m_sync, \
                patch.object(bench_kb, "_to_device", side_effect=lambda obj, dev: obj):
            perf = bench_kb.run_performance(
                m_new, m_ref, lambda: [torch.ones(4)],
                n_warmup=1, n_timed=2, device="cuda:1", flush_l2=False,
            )

        self.assertNotIn("error", perf)
        self.assertEqual(device_guard_args, [target_dev])
        self.assertTrue(all(call.args == (target_dev,) for call in m_stream.call_args_list))
        self.assertEqual(len(recorded_streams), 8)  # 2 models * 2 timed iters * (start + end)
        self.assertTrue(all(s is fake_stream for s in recorded_streams))
        self.assertTrue(all(call.args == (target_dev,) for call in m_sync.call_args_list))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA GPU not available")
    def test_cuda_explicit_device_index_on_gpu(self):
        resolved, use_cuda = bench_kb.resolve_device("cuda:0")
        self.assertEqual(resolved, "cuda:0")
        self.assertTrue(use_cuda)
        self.assertEqual(torch.cuda.current_device(), 0)

        with self.assertRaises(ValueError):
            bench_kb.resolve_device(f"cuda:{torch.cuda.device_count()}")

        vram = bench_kb.get_vram_usage("cuda:0")
        self.assertIn("peak_mb", vram)

        model_ref, model_new = bench_kb.instantiate_models(
            _ConvBnLinearModel, _ConvBnLinearStarterCopy,
            lambda: [3, 8, 4], device="cuda:0", seed=7,
        )
        perf = bench_kb.run_performance(
            model_new, model_ref, lambda: [torch.randn(2, 3, 8, 8)],
            n_warmup=1, n_timed=3, device="cuda:0", flush_l2=False,
        )
        self.assertNotIn("error", perf)
        self.assertGreater(perf["kernel_time_ms"], 0.0)

    def test_reject_non_positive_n_trials(self):
        class _AlwaysWrong(nn.Module):
            def forward(self, x):
                return x + 100.0

        class _Ref(nn.Module):
            def forward(self, x):
                return x

        for bad_n in (0, -1, -5):
            with self.assertRaises(ValueError):
                bench_kb.run_correctness(
                    _AlwaysWrong(), _Ref(), lambda: [torch.ones(2)],
                    n_trials=bad_n, device="cpu",
                )

            out_buf = io.StringIO()
            err_buf = io.StringIO()
            with redirect_stdout(out_buf), redirect_stderr(err_buf), \
                    self.assertRaises(SystemExit) as cm:
                bench_kb.main([
                    "--n-trials", str(bad_n),
                    "--correctness-only",
                    "--device", "cpu",
                ])
            self.assertEqual(cm.exception.code, 2)
            self.assertNotIn("PASS", out_buf.getvalue())
            self.assertIn("--n-trials", err_buf.getvalue())


class BenchComparisonCloningAndContainerTests(unittest.TestCase):
    def test_compare_checks_dtype_device_complex_and_int64(self):
        # Dtype mismatch must fail even when numeric values match
        r_dtype = bench_kb._compare(
            torch.ones(4, dtype=torch.float32),
            torch.ones(4, dtype=torch.float16),
            atol=1e-2, rtol=1e-2,
        )
        self.assertFalse(r_dtype["match"])
        self.assertIn("dtype mismatch", r_dtype["reason"])

        # Device mismatch must fail (tested offline using meta vs cpu tensors)
        r_dev = bench_kb._compare(
            torch.empty(4, dtype=torch.float32, device="meta"),
            torch.empty(4, dtype=torch.float32, device="cpu"),
            atol=1e-2, rtol=1e-2,
        )
        self.assertFalse(r_dev["match"])
        self.assertIn("device mismatch", r_dev["reason"])

        # Complex tensors: differing imaginary parts must NOT be discarded
        z_out = torch.tensor([1.0 + 2.0j, 3.0 + 4.0j], dtype=torch.complex64)
        z_exp_diff_imag = torch.tensor([1.0 + 3.0j, 3.0 + 4.0j], dtype=torch.complex64)
        z_exp_close = torch.tensor([1.0 + 2.001j, 3.0 + 4.0j], dtype=torch.complex64)
        r_cplx_fail = bench_kb._compare(z_out, z_exp_diff_imag, atol=1e-2, rtol=1e-2)
        self.assertFalse(r_cplx_fail["match"])
        self.assertAlmostEqual(r_cplx_fail["max_abs_error"], 1.0, places=5)
        r_cplx_pass = bench_kb._compare(z_out, z_exp_close, atol=1e-2, rtol=1e-2)
        self.assertTrue(r_cplx_pass["match"])

        # Complex NaN symmetry
        z_nan_a = torch.tensor([complex(float("nan"), 1.0)], dtype=torch.complex128)
        z_nan_b = torch.tensor([complex(float("nan"), 2.0)], dtype=torch.complex128)
        self.assertFalse(bench_kb._compare(z_nan_a, z_nan_b, atol=1e-2, rtol=1e-2)["match"])
        self.assertTrue(bench_kb._compare(z_nan_a, z_nan_a.clone(), atol=1e-2, rtol=1e-2)["match"])

        # int64: must not lose precision via float32/float64 cast or allow rtol slack
        big_a = torch.tensor([2**55], dtype=torch.int64)
        big_b = torch.tensor([2**55 + 1], dtype=torch.int64)
        r_big = bench_kb._compare(big_a, big_b, atol=1e-2, rtol=1e-2)
        self.assertFalse(r_big["match"])
        self.assertEqual(r_big["max_abs_error"], 1.0)
        self.assertTrue(bench_kb._compare(big_a, big_a.clone(), atol=1e-2, rtol=1e-2)["match"])

        r_idx = bench_kb._compare(
            torch.tensor([1000], dtype=torch.int64),
            torch.tensor([1005], dtype=torch.int64),
            atol=1e-2, rtol=1e-2,
        )
        self.assertFalse(r_idx["match"])
        self.assertEqual(r_idx["max_abs_error"], 5.0)

        # Extreme int64 opposite signs must not overflow
        r_extreme = bench_kb._compare(
            torch.tensor([2**63 - 1], dtype=torch.int64),
            torch.tensor([-(2**63)], dtype=torch.int64),
            atol=1e-2, rtol=1e-2,
        )
        self.assertFalse(r_extreme["match"])
        self.assertGreater(r_extreme["max_abs_error"], 1e18)

    def test_compare_outputs_supports_none_leaves_and_scalar_rtol(self):
        # None leaves inside tuples/dicts
        r_none_ok = bench_kb._compare_outputs(
            (torch.ones(3), None, {"cache": None, "val": torch.zeros(2)}),
            (torch.ones(3), None, {"cache": None, "val": torch.zeros(2)}),
            atol=1e-2, rtol=1e-2,
        )
        self.assertTrue(r_none_ok["match"])

        r_none_mismatch = bench_kb._compare_outputs(
            (torch.ones(3), None),
            (torch.ones(3), torch.ones(3)),
            atol=1e-2, rtol=1e-2,
        )
        self.assertFalse(r_none_mismatch["match"])

        # Scalar comparison must honor rtol (diff=0.5 > atol=1e-2, but <= 1e-2 + 1e-2 * 1000)
        r_scalar_rtol_pass = bench_kb._compare_outputs(1000.5, 1000.0, atol=1e-2, rtol=1e-2)
        self.assertTrue(r_scalar_rtol_pass["match"])

        r_scalar_rtol_fail = bench_kb._compare_outputs(1050.0, 1000.0, atol=1e-2, rtol=1e-2)
        self.assertFalse(r_scalar_rtol_fail["match"])
        self.assertIn("tolerance exceeded", r_scalar_rtol_fail["reason"])

        # Bool scalar must not silently coerce against float
        self.assertFalse(bench_kb._compare_outputs(True, 1.0, atol=1e-2, rtol=1e-2)["match"])
        self.assertTrue(bench_kb._compare_outputs(True, True, atol=1e-2, rtol=1e-2)["match"])

    def test_stability_and_determinism_recursive_dict_and_nested_containers(self):
        class _NestedNanModel(nn.Module):
            def forward(self, x):
                return {"outer": [None, (x, torch.tensor([1.0, float("nan")]))]}

        stab = bench_kb.run_stability(_NestedNanModel(), lambda: [torch.ones(2)], device="cpu")
        self.assertEqual(stab["stability"], "WARN")
        self.assertTrue(any("output['outer'][1][1]" in d for d in stab["details"]), msg=stab)

        class _NestedCleanModel(nn.Module):
            def forward(self, x):
                return {"logits": x * 2.0, "indices": torch.tensor([1, 2], dtype=torch.int64), "extra": (None,)}

        stab_ok = bench_kb.run_stability(_NestedCleanModel(), lambda: [torch.ones(2)], device="cpu")
        self.assertEqual(stab_ok["stability"], "PASS")
        det_ok = bench_kb.run_determinism(_NestedCleanModel(), lambda: [torch.ones(2)], device="cpu")
        self.assertEqual(det_ok["determinism"], "PASS")

        class _NestedNondetModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.step = 0

            def forward(self, x):
                self.step += 1
                return {"nested": (x, {"leaf": x + float(self.step)})}

        det_warn = bench_kb.run_determinism(_NestedNondetModel(), lambda: [torch.ones(2)], device="cpu")
        self.assertEqual(det_warn["determinism"], "WARN")
        self.assertTrue(
            any("output['nested'][1]['leaf']" in d for d in det_warn["details"]),
            msg=det_warn,
        )

    def test_clone_value_preserves_parameter_leaf_tensor_and_mapping(self):
        param_grad = nn.Parameter(torch.randn(4), requires_grad=True)
        param_nograd = nn.Parameter(torch.randn(4), requires_grad=False)
        leaf_grad = torch.randn(4, requires_grad=True)
        batch_enc = _BatchEncodingLike({
            "input_ids": torch.tensor([1, 2, 3], dtype=torch.int64),
            "weight": param_grad,
            "nested": _ReadOnlyMapping({"leaf": leaf_grad, "fixed": param_nograd}),
        })

        cloned = bench_kb._clone_value(batch_enc)
        self.assertIsInstance(cloned, _BatchEncodingLike)
        self.assertIsInstance(cloned["nested"], _ReadOnlyMapping)

        c_param = cloned["weight"]
        self.assertIsInstance(c_param, nn.Parameter)
        self.assertTrue(c_param.is_leaf)
        self.assertTrue(c_param.requires_grad)
        self.assertIsNone(c_param.grad_fn)
        self.assertNotEqual(c_param.data_ptr(), param_grad.data_ptr())

        c_fixed = cloned["nested"]["fixed"]
        self.assertIsInstance(c_fixed, nn.Parameter)
        self.assertTrue(c_fixed.is_leaf)
        self.assertFalse(c_fixed.requires_grad)

        c_leaf = cloned["nested"]["leaf"]
        self.assertNotIsInstance(c_leaf, nn.Parameter)
        self.assertTrue(c_leaf.is_leaf)
        self.assertTrue(c_leaf.requires_grad)
        self.assertIsNone(c_leaf.grad_fn)
        self.assertNotEqual(c_leaf.data_ptr(), leaf_grad.data_ptr())

        # _to_device must also preserve Mapping subclasses, nn.Parameter, and leaf tensors
        moved = bench_kb._to_device(batch_enc, "cpu")
        self.assertIsInstance(moved, _BatchEncodingLike)
        self.assertIsInstance(moved["weight"], nn.Parameter)
        self.assertTrue(moved["nested"]["leaf"].is_leaf)

        # End-to-end instantiate_models with nn.Parameter in get_init_inputs()
        class _ParamInitModel(nn.Module):
            def __init__(self, w: nn.Parameter):
                super().__init__()
                self.w = w

            def forward(self, x):
                return x * self.w

        m_ref, m_new = bench_kb.instantiate_models(
            _ParamInitModel, _ParamInitModel,
            lambda: [nn.Parameter(torch.ones(4), requires_grad=True)],
            device="cpu", seed=13,
        )
        self.assertIn("w", dict(m_ref.named_parameters()))
        self.assertIn("w", dict(m_new.named_parameters()))
        self.assertNotEqual(m_ref.w.data_ptr(), m_new.w.data_ptr())

    def test_run_correctness_frees_redundant_input_copies(self):
        ref_input_weakrefs = []
        ref_alive_during_new = []

        class _RefModel(nn.Module):
            def forward(self, x):
                ref_input_weakrefs.append(weakref.ref(x))
                return x * 2.0

        class _NewModel(nn.Module):
            def forward(self, x):
                gc.collect()
                ref_alive_during_new.append(ref_input_weakrefs[-1]() is not None)
                return x * 2.0

        res = bench_kb.run_correctness(
            _NewModel().eval(),
            _RefModel().eval(),
            lambda: [torch.randn(8, 8)],
            n_trials=2,
            atol=1e-6,
            rtol=1e-6,
            device="cpu",
        )
        self.assertEqual(res["correctness"], "PASS")
        # ref_inputs must already be released before model_new executes
        self.assertEqual(ref_alive_during_new, [False, False])


class BridgeEdgeCaseTests(unittest.TestCase):
    def test_load_from_huggingface_handles_none_level_and_problem_id(self):
        code_src = (
            "import torch\nimport torch.nn as nn\n"
            "class Model(nn.Module):\n    def forward(self, x): return x\n"
            "def get_inputs(): return [torch.randn(2)]\n"
            "def get_init_inputs(): return []\n"
        )
        fake_split = [
            # level is explicitly None -> falls back to split level (2); name is None -> default name
            {"level": None, "problem_id": 4, "name": None, "code": code_src},
            # lowercase keys are None -> falls back to capitalized keys
            {"level": None, "Level": 2, "problem_id": None, "Problem_ID": 5, "name": "p5", "code": code_src},
            # problem_id is None with no fallback -> skipped cleanly (no TypeError)
            {"level": 2, "problem_id": None, "name": "missing_pid", "code": code_src},
            # code is None -> skipped cleanly (not cached as literal "None")
            {"level": 2, "problem_id": 6, "name": "null_code", "code": None},
        ]

        fake_datasets_mod = types.ModuleType("datasets")
        fake_datasets_mod.load_dataset = lambda name, split=None: fake_split

        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / "kb_cache"
            with patch.object(bridge, "KB_CACHE_DIR", cache_dir), \
                    patch.dict(sys.modules, {"datasets": fake_datasets_mod}), \
                    redirect_stdout(io.StringIO()):
                probs = bridge.load_from_huggingface(level=2)

            self.assertEqual([(p.level, p.problem_id, p.name) for p in probs], [
                (2, 4, "problem_4"),
                (2, 5, "p5"),
            ])
            self.assertIsNone(bridge.get_problem(2, 6))

    def test_load_from_huggingface_does_not_redownload_on_network_error(self):
        for exc in (
            ConnectionError("network unreachable"),
            TimeoutError("read timed out"),
            OSError("temporary DNS failure"),
            json.JSONDecodeError("bad gateway html", "<html>", 0),
        ):
            calls = []

            def fake_load_dataset(name, split=None, _exc=exc):
                calls.append((name, split))
                raise _exc

            fake_datasets_mod = types.ModuleType("datasets")
            fake_datasets_mod.load_dataset = fake_load_dataset

            with patch.dict(sys.modules, {"datasets": fake_datasets_mod}), \
                    redirect_stdout(io.StringIO()), \
                    self.assertRaises(SystemExit) as cm:
                bridge.load_from_huggingface(level=1)

            self.assertEqual(cm.exception.code, 1)
            # Must NOT retry with split=None (which would trigger a full download of all levels)
            self.assertEqual(calls, [("ScalingIntelligence/KernelBench", "level_1")], msg=repr(exc))


class ScorerRegressionTests(unittest.TestCase):
    def test_find_solution_file_prevents_cross_level_collision_and_is_symmetric(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Unscoped root file that could collide across levels
            (root / "1.py").write_text("# unscoped\n", encoding="utf-8")
            (root / "2.py").write_text("# unscoped\n", encoding="utf-8")
            (root / "5.py").write_text("# unscoped\n", encoding="utf-8")

            # Level-scoped files in level2/ and level_2/ (including <id>_*.py and symmetric p/P patterns)
            (root / "level2").mkdir()
            (root / "level2" / "1_conv2d.py").write_text("# l2 p1\n", encoding="utf-8")
            (root / "level_2").mkdir()
            (root / "level_2" / "p2.py").write_text("# l2 p2\n", encoding="utf-8")
            (root / "level_2" / "P003.py").write_text("# l2 p3\n", encoding="utf-8")
            (root / "level_2" / "4_fused.py").write_text("# l2 p4\n", encoding="utf-8")
            (root / "level2_p5.py").write_text("# l2 p5\n", encoding="utf-8")
            (root / "level1").mkdir()
            (root / "level1" / "6.py").write_text("# l1 p6\n", encoding="utf-8")

            # Level-scoped matches MUST beat unscoped root files
            self.assertEqual(scorer.find_solution_file(root, 2, 1), root / "level2" / "1_conv2d.py")
            self.assertEqual(scorer.find_solution_file(root, 2, 2), root / "level_2" / "p2.py")
            self.assertEqual(scorer.find_solution_file(root, 2, 3), root / "level_2" / "P003.py")
            self.assertEqual(scorer.find_solution_file(root, 2, 4), root / "level_2" / "4_fused.py")
            self.assertEqual(scorer.find_solution_file(root, 2, 5), root / "level2_p5.py")
            # Level 1 file must not match Level 2
            self.assertIsNone(scorer.find_solution_file(root, 2, 6))
            # Unscoped fallback still works when no level-scoped match exists
            self.assertEqual(scorer.find_solution_file(root, 1, 1), root / "1.py")

    def test_run_level_solutions_dir_auto_fetch_and_preserves_fast_p_denominator(self):
        ref_src = (
            "import torch\nimport torch.nn as nn\n"
            "class Model(nn.Module):\n    def forward(self, x): return x * 2.0\n"
            "def get_init_inputs(): return []\n"
            "def get_inputs(): return [torch.randn(4, 4)]\n"
        )
        sol_src = (
            "import torch\nimport torch.nn as nn\n"
            "class ModelNew(nn.Module):\n    def forward(self, x): return x + x\n"
        )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cache_dir = tmp_dir / "kb_cache"  # Initially completely empty!
            sol_dir = tmp_dir / "solutions"
            scores_path = tmp_dir / "scores.json"
            (sol_dir / "level1").mkdir(parents=True)
            (sol_dir / "level1" / "1.py").write_text(sol_src, encoding="utf-8")
            (sol_dir / "level1" / "2.py").write_text(sol_src, encoding="utf-8")

            fetch_calls = []

            def fake_subprocess_run(cmd, *args, **kwargs):
                if "bridge.py" in str(cmd[1]) and "fetch" in cmd:
                    pid = int(cmd[cmd.index("--problem") + 1])
                    fetch_calls.append(pid)
                    if pid == 1:
                        # Auto-fetch succeeds for problem 1
                        lvl_dir = cache_dir / "level1"
                        lvl_dir.mkdir(parents=True, exist_ok=True)
                        (lvl_dir / "1.py").write_text(ref_src, encoding="utf-8")
                        return subprocess.CompletedProcess(cmd, 0, stdout="Cached 1 problem(s).\n", stderr="")
                    # Auto-fetch fails for problem 2
                    return subprocess.CompletedProcess(
                        cmd, 1,
                        stdout="ERROR: Failed to load dataset: offline\n",
                        stderr="/usr/lib/python/warnings.py:1: UserWarning: noisy warning\n",
                    )
                # bench_kb.py invocation for problem 1
                return subprocess.CompletedProcess(
                    cmd, 0,
                    stdout="correctness: PASS\nspeedup: 1.500x\nkernel_time_ms: 1.0\nreference_time_ms: 1.5\n",
                    stderr="",
                )

            with patch.object(scorer, "KB_CACHE_DIR", cache_dir), \
                    patch("subprocess.run", side_effect=fake_subprocess_run), \
                    redirect_stdout(io.StringIO()):
                results = scorer.run_level(
                    level=1,
                    problem_ids=[1, 2, 3],  # 1: auto-fetched PASS, 2: fetch FAIL, 3: missing solution
                    quick=True,
                    solutions_dir=sol_dir,
                    scores_path=scores_path,
                )

            self.assertEqual(fetch_calls, [1, 2])
            self.assertEqual(len(results), 3)
            self.assertEqual(results[0]["correctness"], "PASS")
            self.assertEqual(results[1]["correctness"], "FAIL")
            self.assertIn("ERROR: Failed to load dataset: offline", results[1]["error"])
            self.assertNotIn("UserWarning", results[1]["error"])
            self.assertEqual(results[2]["correctness"], "FAIL")
            self.assertIn("solution not found", results[2]["error"])
            # Denominator MUST be all 3 requested problems (1/3), never shrunk to 1/1
            self.assertAlmostEqual(scorer.compute_fast_p(results, 1.0), 1.0 / 3.0, places=6)

        # Also verify problem_ids=None with empty cache triggers level-wide auto-fetch
        with tempfile.TemporaryDirectory() as tmp2:
            tmp_dir = Path(tmp2)
            cache_dir = tmp_dir / "kb_cache"
            sol_dir = tmp_dir / "solutions"
            scores_path = tmp_dir / "scores.json"
            (sol_dir / "level1").mkdir(parents=True)
            (sol_dir / "level1" / "1.py").write_text(sol_src, encoding="utf-8")

            level_fetch_called = []

            def fake_level_run(cmd, *args, **kwargs):
                if "bridge.py" in str(cmd[1]) and "fetch" in cmd:
                    level_fetch_called.append(cmd)
                    lvl_dir = cache_dir / "level1"
                    lvl_dir.mkdir(parents=True, exist_ok=True)
                    (lvl_dir / "1.py").write_text(ref_src, encoding="utf-8")
                    (lvl_dir / "1.json").write_text(
                        json.dumps({"level": 1, "problem_id": 1, "name": "p1"}),
                        encoding="utf-8",
                    )
                    return subprocess.CompletedProcess(cmd, 0, stdout="Cached 1 problem(s).\n", stderr="")
                return subprocess.CompletedProcess(
                    cmd, 0,
                    stdout="correctness: PASS\nspeedup: 2.000x\nkernel_time_ms: 0.5\nreference_time_ms: 1.0\n",
                    stderr="",
                )

            with patch.object(scorer, "KB_CACHE_DIR", cache_dir), \
                    patch("subprocess.run", side_effect=fake_level_run), \
                    redirect_stdout(io.StringIO()):
                level_results = scorer.run_level(
                    level=1,
                    problem_ids=None,
                    quick=True,
                    solutions_dir=sol_dir,
                    scores_path=scores_path,
                )

            self.assertEqual(len(level_fetch_called), 1)
            self.assertEqual(len(level_results), 1)
            self.assertEqual(level_results[0]["correctness"], "PASS")

    def test_error_extraction_not_overwritten_by_stderr_warnings_and_perf_failure_recorded(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cache_dir = tmp_dir / "kb_cache"
            sol_dir = tmp_dir / "solutions"
            (cache_dir / "level1").mkdir(parents=True)
            (sol_dir / "level1").mkdir(parents=True)

            ref_src = (
                "import torch\nimport torch.nn as nn\n"
                "class Model(nn.Module):\n    def forward(self, x): return x * 2.0\n"
                "def get_init_inputs(): return []\n"
                "def get_inputs(): return [torch.randn(4, 4)]\n"
            )
            # Solution that passes 3 --quick correctness trials, then raises during run_performance!
            perf_crash_sol = (
                "import torch\nimport torch.nn as nn\n"
                "class ModelNew(nn.Module):\n"
                "    def __init__(self):\n"
                "        super().__init__()\n"
                "        self._calls = 0\n"
                "    def forward(self, x):\n"
                "        self._calls += 1\n"
                "        if self._calls > 3:\n"
                "            raise RuntimeError('perf stage boom')\n"
                "        return x * 2.0\n"
            )
            (cache_dir / "level1" / "1.py").write_text(ref_src, encoding="utf-8")
            (sol_dir / "level1" / "1.py").write_text(perf_crash_sol, encoding="utf-8")

            # 1. Real subprocess end-to-end: run_performance raises -> error must NOT be None
            with patch.object(scorer, "KB_CACHE_DIR", cache_dir):
                res_perf_err = scorer.run_single_problem(
                    1, 1, quick=True, solutions_dir=sol_dir,
                )
            self.assertIsNotNone(res_perf_err["error"])
            self.assertIn("perf stage boom", res_perf_err["error"])
            self.assertEqual(res_perf_err["speedup"], 0.0)

            # 2. PyTorch UserWarning on stderr must not overwrite stdout ERROR:
            warn_proc = subprocess.CompletedProcess(
                ["bench_kb.py"], 1,
                stdout="Loading ModelNew...\nERROR: sol.py must define a ModelNew class.\n",
                stderr=(
                    "/usr/lib/torch/cuda/__init__.py:128: UserWarning: CUDA init warning\n"
                    "  warnings.warn('CUDA init warning')\n"
                ),
            )
            with patch.object(scorer, "KB_CACHE_DIR", cache_dir), \
                    patch("subprocess.run", return_value=warn_proc):
                res_warn = scorer.run_single_problem(1, 1, quick=True, solutions_dir=sol_dir)
            self.assertEqual(res_warn["error"], "ERROR: sol.py must define a ModelNew class.")

            # 3. Even if bench_kb exits 0 after printing perf_error, error must be recorded
            perf_zero_exit = subprocess.CompletedProcess(
                ["bench_kb.py"], 0,
                stdout="correctness: PASS\nspeedup: 0.000x\nperf_error: RuntimeError: OOM\n",
                stderr="",
            )
            with patch.object(scorer, "KB_CACHE_DIR", cache_dir), \
                    patch("subprocess.run", return_value=perf_zero_exit):
                res_perf_zero = scorer.run_single_problem(1, 1, quick=True, solutions_dir=sol_dir)
            self.assertIsNotNone(res_perf_zero["error"])
            self.assertIn("OOM", res_perf_zero["error"])

    def test_scores_path_isolates_solutions_dir_from_default_kb_scores(self):
        ref_src = (
            "import torch\nimport torch.nn as nn\n"
            "class Model(nn.Module):\n    def forward(self, x): return x * 2.0\n"
            "def get_init_inputs(): return []\n"
            "def get_inputs(): return [torch.randn(4, 4)]\n"
        )
        sol_src = (
            "import torch\nimport torch.nn as nn\n"
            "class ModelNew(nn.Module):\n    def forward(self, x): return x + x\n"
        )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cache_dir = tmp_dir / "kb_cache"
            sol_dir = tmp_dir / "solutions"
            default_scores = tmp_dir / "default_kb_scores.json"
            custom_scores = tmp_dir / "custom_scores.json"

            (cache_dir / "level1").mkdir(parents=True)
            (cache_dir / "level1" / "1.py").write_text(ref_src, encoding="utf-8")
            (cache_dir / "level1" / "1.json").write_text(
                json.dumps({"level": 1, "problem_id": 1, "name": "prob_1"}),
                encoding="utf-8",
            )
            (sol_dir / "level1").mkdir(parents=True)
            (sol_dir / "level1" / "1.py").write_text(sol_src, encoding="utf-8")

            sentinel = {
                "problems": {"L1_P999": {"level": 1, "problem_id": 999, "correctness": "PASS", "speedup": 2.0}},
                "metadata": {},
            }
            default_scores.write_text(json.dumps(sentinel), encoding="utf-8")

            with patch.object(scorer, "KB_CACHE_DIR", cache_dir), \
                    patch.object(scorer, "KB_SCORES_PATH", default_scores), \
                    redirect_stdout(io.StringIO()):
                scorer.main([
                    "--level", "1",
                    "--problems", "1",
                    "--quick",
                    "--solutions-dir", str(sol_dir),
                    "--scores-path", str(custom_scores),
                ])

            # Default kb_scores.json must remain completely untouched
            self.assertEqual(json.loads(default_scores.read_text(encoding="utf-8")), sentinel)
            custom_data = json.loads(custom_scores.read_text(encoding="utf-8"))
            self.assertIn("L1_P001", custom_data["problems"])
            self.assertEqual(custom_data["problems"]["L1_P001"]["correctness"], "PASS")

            # --report --scores-path reads the custom file
            rep_buf = io.StringIO()
            with patch.object(scorer, "KB_SCORES_PATH", default_scores), \
                    redirect_stdout(rep_buf):
                scorer.main(["--report", "--scores-path", str(custom_scores)])
            self.assertIn("P001:", rep_buf.getvalue())
            self.assertNotIn("P999:", rep_buf.getvalue())


if __name__ == "__main__":
    unittest.main()
