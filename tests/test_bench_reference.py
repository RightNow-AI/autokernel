"""Offline and contract tests for PR 3a (`bench.py`, `reference.py`, `extract.py`).

Run:
    python -m unittest tests/test_bench_reference.py -v
"""

from __future__ import annotations

import io
import os
import sys
import types
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import bench  # noqa: E402
import extract  # noqa: E402
import reference  # noqa: E402


class ReferenceContractTests(unittest.TestCase):
    def test_rmsnorm_ref_fp16_no_overflow_and_preserves_dtype(self):
        # 500.0 ** 2 = 250_000 overflows float16 (max 65504) if not promoted to float32.
        x = torch.full((4, 16), 500.0, dtype=torch.float16)
        w = torch.ones(16, dtype=torch.float16)
        out = reference.rmsnorm_ref(x, w, eps=1e-6)
        self.assertEqual(out.dtype, torch.float16)
        self.assertFalse(torch.isnan(out).any())
        self.assertFalse(torch.isinf(out).any())
        torch.testing.assert_close(out, torch.ones_like(x), atol=1e-3, rtol=1e-3)

    def test_rmsnorm_ref_bf16_and_fp32_accuracy(self):
        torch.manual_seed(0)
        for dtype, atol in ((torch.bfloat16, 2e-2), (torch.float32, 1e-6)):
            x = torch.randn(8, 64, dtype=dtype) * 200.0
            w = torch.randn(64, dtype=dtype)
            out = reference.rmsnorm_ref(x, w, eps=1e-6)
            self.assertEqual(out.dtype, dtype)
            x64 = x.double()
            expected = ((x64 / torch.sqrt(torch.mean(x64 ** 2, dim=-1, keepdim=True) + 1e-6)) * w.double()).to(dtype)
            torch.testing.assert_close(out, expected, atol=atol, rtol=atol)

    def test_rmsnorm_ref_does_not_downcast_float64(self):
        # Perturbation at 1e-10 is well below float32 machine epsilon (~1.19e-7) and would vanish if downcast.
        x = torch.tensor([[1.0, 1.0 + 1e-10, 1.0 - 1e-10, 1.0]], dtype=torch.float64)
        w = torch.ones(4, dtype=torch.float64)
        out = reference.rmsnorm_ref(x, w, eps=1e-12)
        self.assertEqual(out.dtype, torch.float64)
        expected = x / torch.sqrt(torch.mean(x ** 2, dim=-1, keepdim=True) + 1e-12)
        torch.testing.assert_close(out, expected, atol=1e-15, rtol=1e-15)
        self.assertGreater(abs((out[0, 1] - out[0, 0]).item()), 5e-11)

    def test_cross_entropy_ref_always_returns_float32_and_handles_shapes(self):
        torch.manual_seed(7)
        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            logits = torch.randn(16, 128, dtype=dtype)
            targets = torch.randint(0, 128, (16,), dtype=torch.long)
            loss = reference.cross_entropy_ref(logits, targets)
            self.assertEqual(loss.dtype, torch.float32)
            self.assertEqual(loss.ndim, 0)
            expected = F.cross_entropy(logits.float(), targets)
            torch.testing.assert_close(loss, expected, atol=1e-6, rtol=1e-6)

        # 3D and non-contiguous input support
        logits_3d = torch.randn(2, 5, 32, dtype=torch.float16).transpose(0, 1)
        targets_2d = torch.randint(0, 32, (5, 2), dtype=torch.long)
        self.assertFalse(logits_3d.is_contiguous())
        loss_3d = reference.cross_entropy_ref(logits_3d, targets_2d)
        self.assertEqual(loss_3d.dtype, torch.float32)
        expected_3d = F.cross_entropy(logits_3d.reshape(-1, 32).float(), targets_2d.reshape(-1))
        torch.testing.assert_close(loss_3d, expected_3d, atol=1e-6, rtol=1e-6)

    def test_cross_entropy_contract_matches_triton_and_cuda_float32_output(self):
        # Both Triton (kernels/cross_entropy.py) and CUDA (kernels/cuda/cross_entropy.py) return float32 scalar loss.
        # Verify reference + strict _compare() agree across all configured test_dtypes.
        cfg = bench.KERNEL_CONFIGS["cross_entropy"]
        size = cfg["test_sizes"][0][1]
        for dtype in cfg["test_dtypes"]:
            inputs = cfg["input_generator"](size, dtype, "cpu", seed=42)
            ref_loss = cfg["reference_fn"](inputs)
            self.assertEqual(ref_loss.dtype, torch.float32)
            # Simulated kernel output in float32 (matching Triton/CUDA starter contract)
            kernel_loss = F.cross_entropy(inputs["logits"].float(), inputs["targets"]).to(torch.float32)
            tol = cfg["tolerances"][dtype]
            cmp = bench._compare(kernel_loss, ref_loss, **tol)
            self.assertTrue(cmp["match"], f"cross_entropy contract failed for {dtype}: {cmp}")

    def test_flash_attention_ref_default_is_causal(self):
        torch.manual_seed(11)
        Q = torch.randn(1, 2, 8, 16, dtype=torch.float32)
        K = torch.randn(1, 2, 8, 16, dtype=torch.float32)
        V = torch.randn(1, 2, 8, 16, dtype=torch.float32)
        base = reference.flash_attention_ref(Q, K, V)
        K_future = K.clone()
        V_future = V.clone()
        K_future[:, :, 4:, :] += 50.0
        V_future[:, :, 4:, :] += 50.0
        out_future = reference.flash_attention_ref(Q, K_future, V_future)
        torch.testing.assert_close(out_future[:, :, :4, :], base[:, :, :4, :], atol=0, rtol=0)
        self.assertFalse(torch.allclose(out_future[:, :, 4:, :], base[:, :, 4:, :]))


class BenchCompareTests(unittest.TestCase):
    def test_compare_rejects_shape_device_and_dtype_mismatch(self):
        a = torch.ones(4, 4, dtype=torch.float16)
        b_shape = torch.ones(4, 8, dtype=torch.float16)
        res_shape = bench._compare(a, b_shape, atol=1e-2, rtol=1e-2)
        self.assertFalse(res_shape["match"])
        self.assertIn("shape mismatch", res_shape["reason"])

        b_dtype = torch.ones(4, 4, dtype=torch.float32)
        res_dtype = bench._compare(a, b_dtype, atol=1e-2, rtol=1e-2)
        self.assertFalse(res_dtype["match"])
        self.assertIn("dtype mismatch", res_dtype["reason"])

        b_dev = torch.ones(4, 4, dtype=torch.float16, device="meta")
        res_dev = bench._compare(a, b_dev, atol=1e-2, rtol=1e-2)
        self.assertFalse(res_dev["match"])
        self.assertIn("device mismatch", res_dev["reason"])

    def test_compare_preserves_float64_precision_and_handles_empty(self):
        a = torch.tensor([1.0], dtype=torch.float64)
        b = torch.tensor([1.0 + 1e-10], dtype=torch.float64)
        res = bench._compare(a, b, atol=1e-12, rtol=0.0)
        self.assertFalse(res["match"])
        self.assertAlmostEqual(res["max_abs_error"], 1e-10, delta=1e-13)

        empty = torch.empty((0, 4), dtype=torch.float16)
        res_empty = bench._compare(empty, empty.clone(), atol=1e-2, rtol=1e-2)
        self.assertTrue(res_empty["match"])
        self.assertEqual(res_empty["pct_within_tol"], 100.0)


class FlashAttentionFlopsSyncTests(unittest.TestCase):
    def test_bench_and_extract_causal_flash_attention_flops_match(self):
        shape = {"batch": 2, "heads": 16, "seq_len": 1024, "head_dim": 64}
        expected_flops = 2 * 2 * 16 * (1024 ** 2) * 64
        self.assertEqual(bench.KERNEL_CONFIGS["flash_attention"]["flops_fn"](shape), expected_flops)

        # Verify extract.py FLOPS_FN_SRC and generated kernel file match bench.py
        ns = {}
        exec(f"def flops_fn(s):\n    {extract.FLOPS_FN_SRC['flash_attention']}\n", ns)
        self.assertEqual(ns["flops_fn"](shape), expected_flops)

        generated = extract.generate_kernel_file(
            op_type="flash_attention",
            rank=1,
            pct_total=25.0,
            model_shape=shape,
            model_name="TestModel",
            gpu_time_ms=10.0,
            starter_code="import torch\ndef kernel_fn(Q, K, V):\n    return Q\n",
        )
        gen_ns = {}
        exec(generated, gen_ns)
        self.assertEqual(gen_ns["FLOPS_FN"](shape), expected_flops)


class BenchRooflineAndSkipTests(unittest.TestCase):
    def test_peak_tflops_for_dtype_and_fallbacks(self):
        gpu = bench.GPUSpec(
            name="TestGPU",
            peak_tflops_fp16=400.0,
            peak_tflops_bf16=350.0,
            peak_tflops_fp32=150.0,
            peak_bandwidth_gb_s=1000.0,
        )
        self.assertEqual(bench._peak_tflops_for_dtype(gpu, torch.float16), 400.0)
        self.assertEqual(bench._peak_tflops_for_dtype(gpu, torch.bfloat16), 350.0)
        self.assertEqual(bench._peak_tflops_for_dtype(gpu, torch.float32), 150.0)
        self.assertEqual(bench._peak_tflops_for_dtype(gpu, torch.float64), 75.0)

        gpu_fp16_only = bench.GPUSpec(name="Partial", peak_tflops_fp16=200.0, peak_bandwidth_gb_s=500.0)
        self.assertEqual(bench._peak_tflops_for_dtype(gpu_fp16_only, torch.bfloat16), 200.0)
        self.assertEqual(bench._peak_tflops_for_dtype(gpu_fp16_only, torch.float32), 100.0)
        self.assertEqual(bench._peak_tflops_for_dtype(gpu_fp16_only, torch.float64), 50.0)

    def test_roofline_uses_active_dtype_peak_and_prints_both_tflops_and_gbs(self):
        gpu = bench.GPUSpec(
            name="TestGPU",
            peak_tflops_fp16=400.0,
            peak_tflops_bf16=400.0,
            peak_tflops_fp32=100.0,
            peak_bandwidth_gb_s=1000.0,
        )
        # fp32 ridge point = 100e12 / 1000e9 = 100 FLOP/byte.
        # tiny (M=N=K=64): flops=2*64^3=524288, bytes=3*64^2*4=49152 -> AI=10.67 < 100 (memory_bound)
        # large (M=N=K=2048): flops=2*2048^3, bytes=3*2048^2*4 -> AI=341.33 > 100 (compute_bound)
        config = {
            **bench.KERNEL_CONFIGS["matmul"],
            "test_sizes": [
                ("tiny", {"M": 64, "N": 64, "K": 64}),
                ("large", {"M": 2048, "N": 2048, "K": 2048}),
            ],
            "test_dtypes": [torch.float32],
            "input_generator": lambda s, dt, device, seed=42: {
                "A": torch.empty((1, 1), dtype=dt),
                "B": torch.empty((1, 1), dtype=dt),
            },
            "reference_fn": lambda inp: inp["A"],
        }

        buf = io.StringIO()
        with patch.object(bench, "_do_bench", return_value=1.0), \
             patch.object(torch.cuda, "empty_cache", lambda: None), \
             redirect_stdout(buf):
            res = bench.run_performance(lambda A, B: A, config, gpu, sizes_filter="all")

        out = buf.getvalue()
        tiny_entry, large_entry = res["all"]
        self.assertEqual(tiny_entry["peak_tflops_for_dtype"], 100.0)
        self.assertAlmostEqual(tiny_entry["ridge_point"], 100.0, places=3)
        self.assertEqual(tiny_entry["bottleneck"], "memory_bound")
        self.assertEqual(large_entry["bottleneck"], "compute_bound")
        self.assertAlmostEqual(
            large_entry["pct_peak_compute"],
            large_entry["throughput_tflops"] / 100.0 * 100.0,
            places=5,
        )
        # Both TFLOPS and GB/s must be printed for both memory_bound and compute_bound entries
        lines = [ln for ln in out.splitlines() if "kernel:" in ln]
        self.assertEqual(len(lines), 2)
        for ln in lines:
            self.assertIn("TFLOPS", ln)
            self.assertIn("GB/s", ln)
        self.assertIn("[memory_bound]", lines[0])
        self.assertIn("[compute_bound]", lines[1])

    def test_main_skips_performance_on_correctness_fail_and_preserves_grep_fields(self):
        fake_kernel = types.ModuleType("kernel")
        fake_kernel.KERNEL_TYPE = "matmul"
        fake_kernel.kernel_fn = lambda A, B: A

        gpu = bench.GPUSpec(
            name="TestGPU",
            peak_tflops_fp16=300.0,
            peak_tflops_bf16=300.0,
            peak_tflops_fp32=150.0,
            peak_bandwidth_gb_s=1000.0,
        )

        # Case 1: correctness FAIL -> run_performance MUST NOT be called
        buf_fail = io.StringIO()
        with patch.object(sys, "argv", ["bench.py"]), \
             patch.object(bench.importlib, "import_module", return_value=fake_kernel), \
             patch.object(bench, "detect_gpu", return_value=gpu), \
             patch.object(bench, "run_correctness", return_value={"correctness": "FAIL", "smoke_test": "FAIL"}), \
             patch.object(bench, "run_performance", side_effect=AssertionError("must be skipped")), \
             redirect_stdout(buf_fail):
            bench.main()

        out_fail = buf_fail.getvalue()
        self.assertIn("SKIP: correctness failed", out_fail)
        self.assertIn("correctness: FAIL", out_fail)
        self.assertIn("throughput_tflops: 0.000", out_fail)
        self.assertIn("bandwidth_gb_s: 0.0", out_fail)
        self.assertIn("pct_peak_compute: 0.0%", out_fail)
        self.assertIn("pct_peak_bandwidth: 0.0%", out_fail)

        # Case 2: correctness PASS -> size sweep + final print both TFLOPS and GB/s + all program.md grep fields
        fake_perf = {
            "primary": {
                "label": "large",
                "size": {"M": 2048, "N": 2048, "K": 2048},
                "dtype": "torch.float16",
                "flops": 2 * 2048 ** 3,
                "bytes": 3 * (2048 ** 2) * 2,
                "kernel_latency_us": 100.0,
                "pytorch_latency_us": 150.0,
                "throughput_tflops": 171.799,
                "bandwidth_gb_s": 251.7,
                "ref_throughput_tflops": 114.532,
                "peak_tflops_for_dtype": 300.0,
                "pct_peak_compute": 57.3,
                "pct_peak_bandwidth": 25.2,
                "arithmetic_intensity": 682.67,
                "ridge_point": 300.0,
                "bottleneck": "compute_bound",
                "speedup_vs_pytorch": 1.5,
                "calibrated_peak": None,
                "pct_calibrated_peak": None,
            },
            "all": [],
        }
        tiny_entry = {
            **fake_perf["primary"],
            "label": "tiny",
            "throughput_tflops": 0.42,
            "bandwidth_gb_s": 98.3,
            "pct_peak_compute": 0.1,
            "pct_peak_bandwidth": 9.8,
            "bottleneck": "memory_bound",
        }
        fake_perf["all"] = [tiny_entry, fake_perf["primary"]]

        buf_pass = io.StringIO()
        with patch.object(sys, "argv", ["bench.py"]), \
             patch.object(bench.importlib, "import_module", return_value=fake_kernel), \
             patch.object(bench, "detect_gpu", return_value=gpu), \
             patch.object(bench, "run_correctness", return_value={"correctness": "PASS", "smoke_test": "PASS"}), \
             patch.object(bench, "run_performance", return_value=fake_perf), \
             patch.object(torch.cuda, "is_available", return_value=False), \
             redirect_stdout(buf_pass):
            bench.main()

        out_pass = buf_pass.getvalue()
        for field in (
            "correctness: PASS",
            "throughput_tflops:",
            "bandwidth_gb_s:",
            "latency_us:",
            "speedup_vs_pytorch:",
            "pct_peak_compute:",
            "pct_peak_bandwidth:",
            "bottleneck: compute_bound",
            "peak_vram_mb:",
        ):
            self.assertIn(field, out_pass, f"Missing greppable field: {field}")
        # Size sweep table prints both tflops and gb/s columns and per-size bound tags
        self.assertIn("=== SIZE SWEEP ===", out_pass)
        self.assertIn("tflops", out_pass)
        self.assertIn("gb/s", out_pass)
        self.assertIn("memory", out_pass)
        self.assertIn("compute", out_pass)


if __name__ == "__main__":
    unittest.main()
