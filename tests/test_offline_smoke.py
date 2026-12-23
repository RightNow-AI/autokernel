"""Offline CPU smoke tests for:
  - All 10 Triton starter templates (+ root kernel.py) under TRITON_INTERPRET=1
  - InterpretedFunction CPU guard verification (no runtime env-var spoofing)
  - All 4 model architectures in models/ (BertModel, GPT2, LlamaModel, MyModel)
  - Core pipeline modules on CPU (reference, bench, extract, orchestrate, profile, verify, export_hf)

Run:
    TRITON_INTERPRET=1 CUDA_VISIBLE_DEVICES="" python -m unittest tests/test_offline_smoke.py -v
"""

from __future__ import annotations

import importlib
import importlib.util
import io
import json
import os
import re
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn as nn

if not torch.cuda.is_available():
    os.environ.setdefault("TRITON_INTERPRET", "1")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import bench  # noqa: E402
import export_hf  # noqa: E402
import extract  # noqa: E402
import orchestrate  # noqa: E402
import reference  # noqa: E402
import verify  # noqa: E402

try:
    import triton
    from triton.runtime.interpreter import InterpretedFunction
    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


def _install_triton_numpy24_compat() -> None:
    """Test-only workaround for upstream Triton #9171 (triton < 3.7 + numpy >= 2.4 under TRITON_INTERPRET=1)."""
    if not HAS_TRITON or os.environ.get("TRITON_INTERPRET") != "1":
        return
    import numpy as np
    import triton.runtime.interpreter as interp

    ver = lambda s: tuple(int(p) for p in re.findall(r"\d+", s)[:2])
    if ver(triton.__version__) >= (3, 7) or ver(np.__version__) < (2, 4):
        return
    orig = getattr(interp, "_patch_lang_tensor", None)
    if orig is None or getattr(orig, "_autokernel_numpy24_patched", False):
        return

    def _patched_lang_tensor(tensor, *args, **kwargs):
        orig(tensor, *args, **kwargs)
        scope = args[0] if args else kwargs.get("scope")
        idx = lambda self: int(self.handle.data.squeeze())
        scope.set_attr(tensor, "__index__", idx) if hasattr(scope, "set_attr") else setattr(tensor, "__index__", idx)

    _patched_lang_tensor._autokernel_numpy24_patched = True
    interp._patch_lang_tensor = _patched_lang_tensor


_install_triton_numpy24_compat()


def _dummy_triton_fn(x):
    return x


def _load_autokernel_profile():
    """Load profile.py cleanly without colliding with stdlib profile loaded by bench.py."""
    spec = importlib.util.spec_from_file_location("autokernel_profile_smoke", PROJECT_ROOT / "profile.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["autokernel_profile_smoke"] = mod
    spec.loader.exec_module(mod)
    return mod


ak_profile = _load_autokernel_profile()


# =========================================================================
# 1. All 10 Triton starter templates under TRITON_INTERPRET=1 on CPU
# =========================================================================

@unittest.skipUnless(HAS_TRITON, "triton is not installed")
class TritonInterpretSmokeTests(unittest.TestCase):
    # Triton's CPU interpreter stores bfloat16 as raw uint16 inside create_dot,
    # so tl.dot kernels exercise fp32/fp16 on CPU while non-dot kernels also cover bf16.
    DOT_DTYPES = (
        (torch.float32, 1e-3, 1e-3),
        (torch.float16, 2e-2, 2e-2),
    )
    ALL_DTYPES = (
        (torch.float32, 1e-4, 1e-4),
        (torch.float16, 2e-2, 2e-2),
        (torch.bfloat16, 5e-2, 5e-2),
    )

    @classmethod
    def setUpClass(cls):
        _install_triton_numpy24_compat()

    def setUp(self):
        if os.environ.get("TRITON_INTERPRET") != "1":
            self.skipTest("TRITON_INTERPRET=1 required for CPU Triton interpreter tests")

    def test_cpu_guard_checks_interpreted_function(self):
        """CPU guards must inspect the kernel object (InterpretedFunction), not runtime env strings."""
        import kernel as root_kernel
        from kernels import (
            cross_entropy,
            flash_attention,
            fused_mlp,
            gqa_prefill_attention,
            layernorm,
            matmul,
            reduce,
            rmsnorm,
            rotary_embedding,
            softmax,
        )

        with patch.dict(os.environ, {"TRITON_INTERPRET": "0"}):
            real_jit = triton.jit(_dummy_triton_fn)
        self.assertNotIsInstance(real_jit, InterpretedFunction)

        x2d = torch.randn(4, 16, dtype=torch.float32)
        w1d = torch.randn(16, dtype=torch.float32)
        qkv = torch.randn(1, 2, 16, 16, dtype=torch.float32)
        gqa_size = {"batch": 1, "heads_q": 4, "heads_kv": 2, "q_len": 16, "kv_len": 32, "head_dim": 32}
        gqa_inp = bench.gen_gqa_prefill_attention_inputs(gqa_size, torch.float32, "cpu", seed=1)

        cases = [
            (root_kernel, "matmul_kernel", (torch.randn(16, 16), torch.randn(16, 16)), {}),
            (matmul, "matmul_kernel", (torch.randn(16, 16), torch.randn(16, 16)), {}),
            (softmax, "softmax_kernel", (x2d,), {}),
            (layernorm, "layernorm_kernel", (x2d, w1d, w1d), {}),
            (rmsnorm, "rmsnorm_kernel", (x2d, w1d), {}),
            (flash_attention, "flash_attention_kernel", (qkv, qkv, qkv), {}),
            (fused_mlp, "fused_gate_up_kernel", (x2d, torch.randn(16, 16), torch.randn(16, 16), torch.randn(16, 16)), {}),
            (cross_entropy, "cross_entropy_kernel", (x2d, torch.randint(0, 16, (4,))), {}),
            (rotary_embedding, "rotary_embedding_kernel", (qkv, torch.randn(16, 8), torch.randn(16, 8)), {}),
            (reduce, "reduce_sum_kernel", (x2d,), {}),
            (gqa_prefill_attention, "gqa_prefill_attention_kernel", (), gqa_inp),
        ]

        # Spoofing TRITON_INTERPRET=1 at call time must NOT bypass the guard for a JITFunction.
        with patch.dict(os.environ, {"TRITON_INTERPRET": "1"}):
            for mod, kernel_attr, args, kwargs in cases:
                with self.subTest(module=mod.__name__):
                    self.assertIsInstance(getattr(mod, kernel_attr), InterpretedFunction)
                    with patch.object(mod, kernel_attr, real_jit):
                        with self.assertRaises(AssertionError):
                            mod.kernel_fn(*args, **kwargs)

        # Conversely, an InterpretedFunction still passes the guard even if TRITON_INTERPRET is flipped to "0".
        with patch.dict(os.environ, {"TRITON_INTERPRET": "0"}):
            with patch.object(softmax.softmax_kernel, "run") as mock_run:
                softmax.kernel_fn(x2d)
                mock_run.assert_called_once()

    def test_matmul_triton_cpu(self):
        from kernels import matmul as mod

        # 70x75 @ 75x68 crosses BLOCK_M=64, BLOCK_N=64, BLOCK_K=32 (multi-tile K-loop + boundary masks).
        for dtype, atol, rtol in self.DOT_DTYPES:
            with self.subTest(dtype=dtype):
                torch.manual_seed(0)
                A = torch.randn(70, 75, dtype=dtype) * 0.25
                B = torch.randn(75, 68, dtype=dtype) * 0.25
                out = mod.kernel_fn(A, B)
                self.assertEqual(out.dtype, dtype)
                torch.testing.assert_close(out, reference.matmul_ref(A, B), atol=atol, rtol=rtol)

    def test_root_kernel_py_cpu(self):
        import kernel as root_kernel

        for dtype, atol, rtol in self.DOT_DTYPES:
            with self.subTest(dtype=dtype):
                torch.manual_seed(0)
                A = torch.randn(70, 75, dtype=dtype) * 0.25
                B = torch.randn(75, 68, dtype=dtype) * 0.25
                out = root_kernel.kernel_fn(A, B)
                self.assertEqual(out.dtype, dtype)
                torch.testing.assert_close(out, reference.matmul_ref(A, B), atol=atol, rtol=rtol)

    def test_softmax_triton_cpu(self):
        from kernels import softmax as mod

        for dtype, atol, rtol in self.ALL_DTYPES:
            for shape in ((4, 37), (2, 3, 37)):
                with self.subTest(dtype=dtype, shape=shape):
                    torch.manual_seed(0)
                    x = torch.randn(*shape, dtype=dtype)
                    out = mod.kernel_fn(x)
                    self.assertEqual(out.dtype, dtype)
                    torch.testing.assert_close(out, reference.softmax_ref(x), atol=atol, rtol=rtol)

    def test_layernorm_triton_cpu(self):
        from kernels import layernorm as mod

        for dtype, atol, rtol in self.ALL_DTYPES:
            for shape in ((4, 37), (2, 3, 37)):
                with self.subTest(dtype=dtype, shape=shape):
                    torch.manual_seed(0)
                    x = torch.randn(*shape, dtype=dtype)
                    w = torch.randn(37, dtype=dtype)
                    b = torch.randn(37, dtype=dtype)
                    out = mod.kernel_fn(x, w, b)
                    self.assertEqual(out.dtype, dtype)
                    torch.testing.assert_close(out, reference.layernorm_ref(x, w, b), atol=atol, rtol=rtol)

    def test_rmsnorm_triton_cpu(self):
        from kernels import rmsnorm as mod

        for dtype, atol, rtol in self.ALL_DTYPES:
            with self.subTest(dtype=dtype):
                torch.manual_seed(0)
                x = torch.randn(4, 37, dtype=dtype)
                w = torch.randn(37, dtype=dtype)
                out = mod.kernel_fn(x, w)
                self.assertEqual(out.dtype, dtype)
                torch.testing.assert_close(out, reference.rmsnorm_ref(x, w), atol=atol, rtol=rtol)

    def test_flash_attention_triton_cpu(self):
        from kernels import flash_attention as mod

        # seq_len=130 exercises 3 query blocks and 3 KV loop iterations (BLOCK_M=64, BLOCK_N=64).
        for dtype, atol, rtol in self.DOT_DTYPES:
            torch.manual_seed(0)
            Q = torch.randn(1, 2, 130, 32, dtype=dtype) * 0.25
            K = torch.randn(1, 2, 130, 32, dtype=dtype) * 0.25
            V = torch.randn(1, 2, 130, 32, dtype=dtype) * 0.25
            for causal in (True, False):
                with self.subTest(dtype=dtype, causal=causal):
                    out = mod.kernel_fn(Q, K, V, causal=causal)
                    ref = reference.flash_attention_ref(Q, K, V, causal=causal)
                    self.assertEqual(out.dtype, dtype)
                    torch.testing.assert_close(out, ref, atol=atol, rtol=rtol)

    def test_fused_mlp_triton_cpu(self):
        from kernels import fused_mlp as mod

        # Multi-tile K=70 (>2*BLOCK_SIZE_K=32), M=70 (>64), N=68 (>64), covering 2D/3D and silu/gelu.
        for dtype, atol, rtol in self.DOT_DTYPES:
            torch.manual_seed(0)
            x_3d = torch.randn(2, 35, 70, dtype=dtype) * 0.2
            x_2d = x_3d.reshape(-1, 70)
            wg = torch.randn(68, 70, dtype=dtype) * 0.1
            wu = torch.randn(68, 70, dtype=dtype) * 0.1
            wd = torch.randn(70, 68, dtype=dtype) * 0.1
            for activation, x_in in (("silu", x_2d), ("gelu", x_3d)):
                with self.subTest(dtype=dtype, activation=activation, ndim=x_in.ndim):
                    out = mod.kernel_fn(x_in, wg, wu, wd, activation=activation)
                    ref = reference.fused_mlp_ref(x_in, wg, wu, wd, activation=activation)
                    self.assertEqual(out.shape, x_in.shape)
                    self.assertEqual(out.dtype, dtype)
                    torch.testing.assert_close(out, ref, atol=atol, rtol=rtol)

    def test_cross_entropy_triton_cpu(self):
        from kernels import cross_entropy as mod

        for dtype, atol, rtol in self.ALL_DTYPES:
            for shape in ((8, 37), (2, 4, 37)):
                with self.subTest(dtype=dtype, shape=shape):
                    torch.manual_seed(0)
                    logits = torch.randn(*shape, dtype=dtype)
                    targets = torch.randint(0, 37, shape[:-1], dtype=torch.long)
                    out = mod.kernel_fn(logits, targets)
                    ref = reference.cross_entropy_ref(logits, targets)
                    self.assertEqual(out.dtype, torch.float32)
                    torch.testing.assert_close(out.float(), ref.float(), atol=atol, rtol=rtol)

    def test_rotary_embedding_triton_cpu(self):
        from kernels import rotary_embedding as mod

        for dtype, atol, rtol in self.ALL_DTYPES:
            with self.subTest(dtype=dtype):
                torch.manual_seed(0)
                x = torch.randn(1, 2, 16, 32, dtype=dtype)
                cos = torch.randn(16, 16, dtype=dtype)
                sin = torch.randn(16, 16, dtype=dtype)
                out = mod.kernel_fn(x, cos, sin)
                ref = reference.rotary_embedding_ref(x, cos, sin)
                self.assertEqual(out.dtype, dtype)
                torch.testing.assert_close(out, ref, atol=atol, rtol=rtol)

    def test_reduce_triton_cpu(self):
        from kernels import reduce as mod

        for dtype, atol, rtol in self.ALL_DTYPES:
            # Multi-tile reduction along dim=-1: reduce_size=9000 > max BLOCK_SIZE=8192 (2 loop iterations).
            with self.subTest(dtype=dtype, case="multi_tile_last_dim"):
                torch.manual_seed(0)
                x_big = torch.randn(2, 9000, dtype=dtype) * 0.05
                out = mod.kernel_fn(x_big, dim=-1)
                ref = reference.reduce_sum_ref(x_big, dim=-1)
                self.assertEqual(out.dtype, dtype)
                torch.testing.assert_close(out, ref, atol=atol, rtol=rtol)

            # Non-last reduction dimensions (permute path): dim=0 and dim=1 on a 3D tensor.
            torch.manual_seed(0)
            x_3d = torch.randn(3, 7, 5, dtype=dtype) * 0.25
            for dim in (0, 1):
                with self.subTest(dtype=dtype, dim=dim):
                    out = mod.kernel_fn(x_3d, dim=dim)
                    ref = reference.reduce_sum_ref(x_3d, dim=dim)
                    self.assertEqual(out.shape, ref.shape)
                    self.assertEqual(out.dtype, dtype)
                    torch.testing.assert_close(out, ref, atol=atol, rtol=rtol)

    def test_gqa_prefill_attention_triton_cpu(self):
        from kernels import gqa_prefill_attention as mod

        # q_len=70, kv_len=140 crosses BLOCK_M=64 and BLOCK_N=64 (2 Q tiles, 3 KV tiles), contiguous & paged.
        for dtype, atol, rtol in self.DOT_DTYPES:
            for extra in ({}, {"page_size": 16}):
                with self.subTest(dtype=dtype, paged=bool(extra)):
                    size = {"batch": 1, "heads_q": 4, "heads_kv": 2, "q_len": 70, "kv_len": 140, "head_dim": 32, **extra}
                    inp = bench.gen_gqa_prefill_attention_inputs(size, dtype, "cpu", seed=1)
                    out = mod.kernel_fn(**inp)
                    ref = bench._ref_gqa_prefill_attention(inp)
                    self.assertEqual(out.dtype, dtype)
                    torch.testing.assert_close(out, ref, atol=atol, rtol=rtol)


# =========================================================================
# 2. All 4 models/ architectures CPU smoke tests
# =========================================================================

class ModelsSmokeTests(unittest.TestCase):
    def test_bert_base_forward_cpu(self):
        from models.bert_base import BertModel

        with redirect_stdout(io.StringIO()):
            model = BertModel(
                vocab_size=256, hidden_size=32, num_layers=1,
                num_heads=4, intermediate_size=64, max_seq_len=32,
            ).eval()
        ids = torch.randint(0, 256, (2, 12), dtype=torch.long)
        with torch.no_grad():
            out = model(ids)
        self.assertEqual(tuple(out.shape), (2, 32))
        self.assertTrue(torch.isfinite(out).all())

    def test_gpt2_forward_cpu(self):
        from models.gpt2 import GPT2

        with redirect_stdout(io.StringIO()):
            model = GPT2(
                vocab_size=256, block_size=32, n_layer=1, n_head=4, n_embd=32,
            ).eval()
        ids = torch.randint(0, 256, (2, 12), dtype=torch.long)
        with torch.no_grad():
            logits = model(ids)
        self.assertEqual(tuple(logits.shape), (2, 12, 256))
        self.assertTrue(torch.isfinite(logits).all())

    def test_llama_forward_cpu(self):
        from models.llama_7b import LlamaModel

        with redirect_stdout(io.StringIO()):
            model = LlamaModel(
                vocab_size=256, dim=32, n_layers=1,
                n_heads=4, n_kv_heads=2, hidden_dim=64, max_seq_len=32,
            ).eval()
        ids = torch.randint(0, 256, (2, 12), dtype=torch.long)
        with torch.no_grad():
            logits = model(ids)
        self.assertEqual(tuple(logits.shape), (2, 12, 256))
        self.assertTrue(torch.isfinite(logits).all())

    def test_custom_cnn_forward_cpu(self):
        from models.custom import MyModel

        with redirect_stdout(io.StringIO()):
            model = MyModel(in_channels=3, num_classes=10).eval()
        x = torch.randn(2, 3, 64, 64)
        with torch.no_grad():
            logits = model(x)
        self.assertEqual(tuple(logits.shape), (2, 10))
        self.assertTrue(torch.isfinite(logits).all())


# =========================================================================
# 3. Core pipeline CPU smoke tests
# =========================================================================

class CorePipelineSmokeTests(unittest.TestCase):
    def test_reference_and_bench_configs_cpu(self):
        for op_name, cfg in bench.KERNEL_CONFIGS.items():
            with self.subTest(op=op_name):
                _, tiny_sz = cfg["test_sizes"][0]
                inputs = cfg["input_generator"](tiny_sz, torch.float32, "cpu", seed=42)
                ref = cfg["reference_fn"](inputs)
                self.assertIsInstance(ref, torch.Tensor)
                self.assertTrue(torch.isfinite(ref).all())
                cmp = bench._compare(ref.clone(), ref, atol=1e-5, rtol=1e-5)
                self.assertTrue(cmp["match"])
                self.assertGreater(cfg["flops_fn"](tiny_sz), 0)
                self.assertGreater(cfg["bytes_fn"](tiny_sz, torch.float16), 0)

    def test_extract_end_to_end_cpu(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ws = Path(tmpdir)
            report_path = ws / "profile_report.json"
            report = {
                "model": "models/gpt2.py",
                "top_kernels": [
                    {
                        "rank": 1,
                        "name": "ampere_fp16_s16816gemm",
                        "op_type": "matmul",
                        "shape_info": "[[1024, 768], [768, 3072]]",
                        "gpu_time_ms": 10.0,
                        "pct_total": 65.0,
                        "autokernel_supported": True,
                    },
                    {
                        "rank": 2,
                        "name": "softmax_warp_forward",
                        "op_type": "softmax",
                        "shape_info": "[[128, 512]]",
                        "gpu_time_ms": 3.0,
                        "pct_total": 20.0,
                        "autokernel_supported": True,
                    },
                ],
            }
            report_path.write_text(json.dumps(report), encoding="utf-8")

            for backend in ("triton", "cuda"):
                sub_ws = ws / backend
                with patch.object(extract, "WORKSPACE_DIR", str(sub_ws)), \
                     patch.object(extract, "OPTIMIZATION_PLAN_PATH", str(sub_ws / "optimization_plan.json")), \
                     redirect_stdout(io.StringIO()):
                    extract.extract_kernels(str(report_path), backend=backend)

                plan_file = sub_ws / "optimization_plan.json"
                self.assertTrue(plan_file.is_file())
                plan = json.loads(plan_file.read_text(encoding="utf-8"))
                self.assertEqual(plan["total_optimization_targets"], 2)
                self.assertTrue((sub_ws / "kernel_matmul_1.py").is_file())
                self.assertTrue((sub_ws / "kernel_softmax_2.py").is_file())

    def test_orchestrate_lifecycle_cpu(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ws = Path(tmpdir)
            plan = {
                "kernels_to_optimize": [
                    {"rank": 1, "file": "workspace/kernel_matmul_1.py", "op_type": "matmul", "pct_total": 60.0},
                    {"rank": 2, "file": "workspace/kernel_softmax_2.py", "op_type": "softmax", "pct_total": 20.0},
                ]
            }
            (ws / "optimization_plan.json").write_text(json.dumps(plan), encoding="utf-8")

            with patch.object(orchestrate, "WORKSPACE", ws), \
                 patch.object(orchestrate, "PLAN_PATH", ws / "optimization_plan.json"), \
                 patch.object(orchestrate, "STATE_PATH", ws / "orchestration_state.json"), \
                 patch.object(orchestrate, "RESULTS_DIR", ws / "results"), \
                 patch.object(orchestrate, "REPORT_PATH", ws / "aggregate_report.md"), \
                 redirect_stdout(io.StringIO()):
                state = orchestrate.get_or_create_state()
                orchestrate.cmd_status(state)
                orchestrate.cmd_record(state, "workspace/kernel_matmul_1.py", 10.0, "kept", "baseline")
                orchestrate.cmd_record(state, "workspace/kernel_matmul_1.py", 25.0, "kept", "tuned")
                orchestrate.cmd_next(state)
                orchestrate.cmd_report(state)
                orchestrate.cmd_plan(state)

            self.assertEqual(state["kernels"][0]["status"], orchestrate.STATUS_DONE)
            self.assertEqual(state["kernels"][1]["status"], orchestrate.STATUS_OPTIMIZING)
            self.assertGreater(orchestrate.estimate_aggregate_speedup(state["kernels"]), 1.0)
            self.assertTrue((ws / "aggregate_report.md").is_file())

    def test_profile_and_verify_helpers_cpu(self):
        self.assertEqual(ak_profile.classify_kernel("ampere_fp16_s16816gemm"), "matmul")
        self.assertEqual(ak_profile.classify_kernel("flash_fwd_kernel"), "flash_attention")
        self.assertEqual(ak_profile.classify_kernel("vectorized_layer_norm"), "layernorm")
        self.assertEqual(ak_profile.classify_kernel("unknown_custom_op"), "other")

        # Verify wrappers & context manager on CPU
        class TinyNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.fc = nn.Linear(16, 16)
                self.ln = nn.LayerNorm(16)

            def forward(self, x):
                return self.ln(self.fc(x))

        with tempfile.TemporaryDirectory() as tmpdir:
            mm_path = os.path.join(tmpdir, "kernel_matmul_1_optimized.py")
            ln_path = os.path.join(tmpdir, "kernel_layernorm_2_optimized.py")
            Path(mm_path).write_text("def kernel_fn(a, b): return a @ b\n", encoding="utf-8")
            Path(ln_path).write_text(
                "import torch.nn.functional as F\n"
                "def kernel_fn(x, w, b, eps=1e-5): return F.layer_norm(x, x.shape[-1:], w, b, eps)\n",
                encoding="utf-8",
            )
            net = TinyNet().eval()
            x = torch.randn(2, 4, 16)
            with torch.no_grad():
                ref = net(x)
            repls = [
                verify.KernelReplacement("matmul", 1, 1.5, mm_path),
                verify.KernelReplacement("layernorm", 2, 1.3, ln_path),
            ]
            with verify.OptimizedModelContext(net, repls) as patched, torch.no_grad():
                opt = patched(x)
            comp = verify.compare_outputs(ref, opt, torch.float32)
            self.assertEqual(comp["correctness"], "PASS")

    def test_export_hf_detection_cpu(self):
        cuda_src = (PROJECT_ROOT / "kernels" / "cuda" / "matmul.py").read_text(encoding="utf-8")
        triton_src = (PROJECT_ROOT / "kernels" / "matmul.py").read_text(encoding="utf-8")
        self.assertEqual(export_hf.detect_backend(cuda_src), "cuda")
        self.assertEqual(export_hf.detect_backend(triton_src), "triton")
        self.assertEqual(export_hf.detect_kernel_type(cuda_src), "matmul")
        self.assertEqual(export_hf.detect_kernel_type(triton_src), "matmul")


if __name__ == "__main__":
    unittest.main()
