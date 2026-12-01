"""Offline regression tests for PR 3b (`profile.py`, `verify.py`).

Run:
    python -m unittest tests/test_profile_verify.py -v
"""

from __future__ import annotations

import importlib.util
import io
import json
import os
import sys
import tempfile
import unittest
import weakref
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import verify  # noqa: E402


def _load_autokernel_profile():
    """Load repo's profile.py directly without colliding with stdlib profile."""
    spec = importlib.util.spec_from_file_location("autokernel_profile", PROJECT_ROOT / "profile.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["autokernel_profile"] = mod
    spec.loader.exec_module(mod)
    return mod


ak_profile = _load_autokernel_profile()


def _rmsnorm_kernel(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Reference-equivalent 2D RMSNorm kernel mimicking Triton/CUDA starters."""
    assert x.dim() == 2, f"kernel expects 2D input, got {x.shape}"
    orig_dtype = x.dtype
    calc_dtype = torch.promote_types(orig_dtype, torch.float32)
    x_c = x.to(calc_dtype)
    rms = torch.sqrt(torch.mean(x_c ** 2, dim=-1, keepdim=True) + eps)
    return ((x_c / rms) * weight.to(calc_dtype)).to(orig_dtype)


def _matmul_kernel(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    assert a.dim() == 2 and b.dim() == 2
    return a @ b


# ---------------------------------------------------------------------------
# Dummy model fixtures (deliberately including class-name substring traps)
# ---------------------------------------------------------------------------

class ResNet50(nn.Module):
    """Class name contains 't5' -- must NOT be misdetected as a language model."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 8, kernel_size=3, padding=1)
        self.fc = nn.Linear(8, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.conv(x).mean(dim=(2, 3)))


class SmallMLP(nn.Module):
    """Class name contains 'lm' (smaLLMLP) -- must NOT be misdetected as LM."""

    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(16, 32)
        self.fc2 = nn.Linear(32, 8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.relu(self.fc1(x)))


class OpticalFlowNet(nn.Module):
    """Class name contains 'opt' -- must NOT be misdetected as LM."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(6, 8, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class PromptVisionNet(nn.Module):
    """Class name contains 'mpt' and has an auxiliary pos_embed -- NOT an LM."""

    def __init__(self):
        super().__init__()
        self.patch_proj = nn.Linear(16, 32)
        self.pos_embed = nn.Embedding(64, 32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.patch_proj(x)


class HilbertNet(nn.Module):
    """Class name contains 'bert' -- must NOT be misdetected as LM."""

    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(8, 8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


class GraphPhiNet(nn.Module):
    """Class name contains 'phi' -- must NOT be misdetected as LM."""

    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(8, 8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


class _NestedLM(nn.Module):
    """Language model with nested nn.Embedding and positional forward(self, x)."""

    def __init__(self, vocab_size: int = 1024, dim: int = 32):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Embedding(vocab_size, dim),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


class _BertLikeModel(nn.Module):
    """Matches models/bert_base.py embedding layout (vocab=30522 < 32000)."""

    def __init__(self):
        super().__init__()
        self.position_embeddings = nn.Embedding(512, 32)
        self.token_type_embeddings = nn.Embedding(2, 32)
        self.word_embeddings = nn.Embedding(30522, 32)
        self.fc = nn.Linear(32, 16)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        pos = torch.arange(input_ids.shape[1], device=input_ids.device).unsqueeze(0)
        tok_types = torch.zeros_like(input_ids)
        h = self.word_embeddings(input_ids) + self.position_embeddings(pos) + self.token_type_embeddings(tok_types)
        return self.fc(h)


class _HFStyleModel(nn.Module):
    """Exposes get_input_embeddings() taking priority over other embeddings."""

    def __init__(self):
        super().__init__()
        self.aux_embed = nn.Embedding(16, 16)
        self.shared_tok = nn.Embedding(2048, 16)

    def get_input_embeddings(self) -> nn.Embedding:
        return self.shared_tok

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.shared_tok(input_ids)


class _ComposedNameLM(nn.Module):
    """Token embedding name contains 'pos' inside 'composed' -- must NOT be filtered as aux."""

    def __init__(self):
        super().__init__()
        self.composed_embed = nn.Embedding(4096, 16)
        self.pos_emb = nn.Embedding(128, 16)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.composed_embed(input_ids)


# =========================================================================
# 1. Unified _infer_vocab_size and LM detection tests
# =========================================================================

class VocabAndLMDetectionTests(unittest.TestCase):
    def test_vocab_inference_bert_hf_and_aux_filtering_unified(self):
        bert = _BertLikeModel()
        hf = _HFStyleModel()
        nested = _NestedLM(vocab_size=1024)
        composed = _ComposedNameLM()

        for mod in (ak_profile, verify):
            self.assertEqual(mod._infer_vocab_size(bert), 30522)
            self.assertEqual(mod._infer_vocab_size(hf), 2048)
            self.assertEqual(mod._infer_vocab_size(nested), 1024)
            self.assertEqual(mod._infer_vocab_size(composed), 4096)

        # Generated token IDs for BertLikeModel must stay within [0, 30522) and run without OOB
        p_inp = ak_profile.generate_input(bert, [2, 16], torch.float32, "cpu")
        self.assertIn("input_ids", p_inp)
        self.assertLess(int(p_inp["input_ids"].max()), 30522)
        out_p = bert(**p_inp)
        self.assertEqual(tuple(out_p.shape), (2, 16, 16))

        v_inp = verify.make_model_input(bert, "2,16", torch.float32, device="cpu")
        self.assertIsInstance(v_inp, dict)
        self.assertLess(int(v_inp["input_ids"].max()), 30522)
        out_v = bert(**v_inp)
        self.assertEqual(tuple(out_v.shape), (2, 16, 16))

    def test_real_bert_base_model_no_vocab_oob(self):
        from models.bert_base import BertModel
        with redirect_stdout(io.StringIO()):
            model = BertModel(hidden_size=32, num_layers=1, num_heads=4, intermediate_size=64, max_seq_len=32)
        self.assertEqual(ak_profile._infer_vocab_size(model), 30522)
        self.assertEqual(verify._infer_vocab_size(model), 30522)
        p_inp = ak_profile.generate_input(model, [2, 16], torch.float32, "cpu")
        self.assertTrue(ak_profile._try_forward(model, p_inp))

    def test_lm_detection_unified_and_avoids_class_name_substring_traps(self):
        non_lms = [
            ResNet50(),
            SmallMLP(),
            OpticalFlowNet(),
            PromptVisionNet(),
            HilbertNet(),
            GraphPhiNet(),
        ]
        for m in non_lms:
            name = type(m).__name__
            self.assertFalse(ak_profile._is_language_model(m), f"profile false positive on {name}")
            self.assertEqual(verify.infer_input_type(m), "float", f"verify false positive on {name}")

        lms = [_NestedLM(), _BertLikeModel(), _HFStyleModel(), _ComposedNameLM()]
        for m in lms:
            name = type(m).__name__
            self.assertTrue(ak_profile._is_language_model(m), f"profile missed LM {name}")
            self.assertEqual(verify.infer_input_type(m), "token_ids", f"verify missed LM {name}")


# =========================================================================
# 2. profile.py _try_forward / _prepare_model_and_input tests
# =========================================================================

class ProfileForwardAndOOMTests(unittest.TestCase):
    def test_nested_lm_positional_forward_works_in_profile_and_verify(self):
        model = _NestedLM(vocab_size=512, dim=16)

        # profile.py: _try_forward, _run_forward, and _prepare_model_and_input all succeed
        inputs = ak_profile.generate_input(model, [2, 8], torch.float32, "cpu")
        self.assertIn("input_ids", inputs)
        self.assertLess(int(inputs["input_ids"].max()), 512)
        self.assertTrue(ak_profile._try_forward(model, inputs))
        out = ak_profile._run_forward(model, inputs)
        self.assertEqual(tuple(out.shape), (2, 8, 16))

        prepared_model, prepared_inputs = ak_profile._prepare_model_and_input(
            model, [2, 8], torch.float32, "cpu"
        )
        self.assertIs(prepared_model, model)
        self.assertEqual(tuple(prepared_inputs["input_ids"].shape), (2, 8))

        # verify.py: make_model_input returns positional tensor (not dict) for forward(self, x)
        v_inp = verify.make_model_input(model, "2,8", torch.float32, device="cpu")
        self.assertIsInstance(v_inp, torch.Tensor)
        self.assertEqual(tuple(model(v_inp).shape), (2, 8, 16))

    def test_try_forward_never_swallows_oom(self):
        class _OOMModel(nn.Module):
            def forward(self, x):
                raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")

        m = _OOMModel()
        with self.assertRaises(RuntimeError) as ctx:
            ak_profile._try_forward(m, {"x": torch.zeros(2, 4)})
        self.assertIn("out of memory", str(ctx.exception).lower())

        class _CudaOOMModel(nn.Module):
            def forward(self, x):
                raise torch.cuda.OutOfMemoryError("CUDA out of memory")

        with self.assertRaises(torch.cuda.OutOfMemoryError):
            ak_profile._try_forward(_CudaOOMModel(), {"x": torch.zeros(2, 4)})

    def test_prepare_model_releases_oom_refs_and_retries_smaller_batch(self):
        leaked_ref = None
        seen_batches = []

        class _Sentinel:
            pass

        class _BatchOOMModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.fc = nn.Linear(8, 8)

            def forward(self, x):
                nonlocal leaked_ref
                seen_batches.append(x.shape[0])
                if x.shape[0] > 2:
                    local_obj = _Sentinel()
                    leaked_ref = weakref.ref(local_obj)
                    raise RuntimeError("CUDA out of memory")
                return self.fc(x)

        m = _BatchOOMModel()
        with redirect_stdout(io.StringIO()):
            _, inputs = ak_profile._prepare_model_and_input(m, [4, 8], torch.float32, "cpu")

        self.assertEqual(seen_batches, [4, 2])
        self.assertEqual(inputs["x"].shape[0], 2)
        # Frame local from the OOMing forward call must have been freed before retry
        self.assertIsNotNone(leaked_ref)
        self.assertIsNone(leaked_ref())

    def test_prepare_model_batch1_oom_raises_without_redundant_retries(self):
        seen_batches = []

        class _AlwaysOOM(nn.Module):
            def forward(self, x):
                seen_batches.append(x.shape[0])
                raise RuntimeError("CUDA out of memory")

        with redirect_stdout(io.StringIO()), self.assertRaises(RuntimeError) as ctx:
            ak_profile._prepare_model_and_input(_AlwaysOOM(), [1, 8], torch.float32, "cpu")
        self.assertIn("batch_size=1", str(ctx.exception))
        self.assertEqual(seen_batches, [1])

    def test_prepare_model_fails_fast_on_non_oom_with_original_message(self):
        seen_batches = []

        class _ShapeMismatchModel(nn.Module):
            def forward(self, x):
                seen_batches.append(x.shape[0])
                raise ValueError("expected last dim 32, got 8")

        with self.assertRaises(RuntimeError) as ctx:
            ak_profile._prepare_model_and_input(_ShapeMismatchModel(), [4, 8], torch.float32, "cpu")
        self.assertEqual(seen_batches, [4])
        self.assertIn("expected last dim 32, got 8", str(ctx.exception))
        self.assertIsInstance(ctx.exception.__cause__, ValueError)


# =========================================================================
# 3. verify.py _LinearWrapper VRAM budget & OptimizedModelContext tests
# =========================================================================

class LinearBudgetAndContextTests(unittest.TestCase):
    def test_linear_wrapper_7b_style_vram_budget_fallback_and_lazy_init(self):
        # 6 linear layers x (128x128 float32 = 64 KiB each = 384 KiB total).
        # Set budget to 128 KiB -> at most 2 layers cache _weight_t, remaining 4 fall back on-the-fly.
        torch.manual_seed(0)
        model = nn.Sequential(*[nn.Linear(128, 128) for _ in range(6)])
        x = torch.randn(4, 128)
        ref_out = model(x)

        repl = verify.KernelReplacement(
            kernel_type="matmul",
            rank=1,
            speedup=1.5,
            optimized_path="fake_matmul.py",
            module_fn=_matmul_kernel,
        )
        budget_bytes = 2 * (128 * 128 * 4)  # fits exactly 2 layers

        with verify.OptimizedModelContext(
            model, [repl], weight_cache_budget_bytes=budget_bytes
        ) as patched:
            wrappers = [m for m in patched if isinstance(m, verify._LinearWrapper)]
            self.assertEqual(len(wrappers), 6)
            # Zero pre-allocation in __init__
            self.assertTrue(all(w._weight_t is None for w in wrappers))
            budget = wrappers[0]._cache_budget
            self.assertEqual(budget.used_bytes, 0)

            opt_out = patched(x)
            torch.testing.assert_close(opt_out, ref_out, atol=1e-5, rtol=1e-5)

            cached_wrappers = [w for w in wrappers if w._weight_t is not None]
            uncached_wrappers = [w for w in wrappers if w._weight_t is None]
            self.assertEqual(len(cached_wrappers), 2)
            self.assertEqual(len(uncached_wrappers), 4)
            self.assertEqual(budget.used_bytes, budget_bytes)

            # Cached layers hit cache on second pass (exact same tensor object)
            cached_ids_before = [id(w._weight_t) for w in cached_wrappers]
            opt_out_2 = patched(x)
            torch.testing.assert_close(opt_out_2, ref_out, atol=1e-5, rtol=1e-5)
            self.assertEqual([id(w._weight_t) for w in cached_wrappers], cached_ids_before)

            # In-place weight update invalidates cache properly
            with torch.no_grad():
                cached_wrappers[0].weight.mul_(2.0)
            updated_out = patched(x)
            self.assertFalse(torch.allclose(updated_out, opt_out))

        # After __exit__, all cached weights are evicted and original modules restored
        self.assertEqual(budget.used_bytes, 0)
        self.assertTrue(all(w._weight_t is None for w in wrappers))
        self.assertTrue(all(isinstance(m, nn.Linear) for m in model))

    def test_linear_wrapper_oom_falls_back_to_on_the_fly(self):
        torch.manual_seed(1)
        lin1 = nn.Linear(32, 32)
        lin2 = nn.Linear(32, 32)
        x = torch.randn(2, 32)
        expected2 = lin2(x)

        budget = verify._WeightCacheBudget(max_bytes=1024 * 1024)
        w1 = verify._LinearWrapper(lin1, _matmul_kernel, cache_budget=budget)
        w2 = verify._LinearWrapper(lin2, _matmul_kernel, cache_budget=budget)

        # Populate w1 cache first
        _ = w1(x)
        self.assertIsNotNone(w1._weight_t)

        # Inject OOM on first contiguous() call for w2, then succeed on fallback call
        real_contiguous = torch.Tensor.contiguous
        calls = {"n": 0}

        def flaky_contiguous(tensor, *args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("CUDA out of memory")
            return real_contiguous(tensor, *args, **kwargs)

        with patch.object(torch.Tensor, "contiguous", flaky_contiguous):
            out2 = w2(x)

        torch.testing.assert_close(out2, expected2, atol=1e-5, rtol=1e-5)
        self.assertTrue(w2._caching_disabled)
        self.assertTrue(budget.exhausted)
        # Prior caches evicted to reclaim VRAM
        self.assertIsNone(w1._weight_t)
        self.assertIsNone(w2._weight_t)
        self.assertEqual(budget.used_bytes, 0)

    def test_context_enter_rollback_on_midway_exception(self):
        class _TwoStageModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.fc1 = nn.Linear(16, 16)
                self.fc2 = nn.Linear(16, 16)
                self.ln = nn.LayerNorm(16)

        model = _TwoStageModel()
        orig_fc1, orig_fc2, orig_ln = model.fc1, model.fc2, model.ln

        repls = [
            verify.KernelReplacement("matmul", 1, 1.5, "m.py", module_fn=_matmul_kernel),
            verify.KernelReplacement("layernorm", 2, 1.2, "ln.py", module_fn=lambda x, w, b, e=1e-5: x),
        ]

        ctx = verify.OptimizedModelContext(model, repls)
        with patch.object(verify, "_LayerNormWrapper", side_effect=RuntimeError("boom midway")):
            with self.assertRaisesRegex(RuntimeError, "boom midway"):
                with ctx:
                    pass

        # Every already-replaced Linear layer MUST be rolled back cleanly
        self.assertIs(model.fc1, orig_fc1)
        self.assertIs(model.fc2, orig_fc2)
        self.assertIs(model.ln, orig_ln)
        self.assertEqual(ctx._original_modules, {})
        self.assertEqual(ctx._applied, [])

    def test_context_prevents_double_wrapping_original(self):
        class _Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.fc = nn.Linear(16, 16)
                self.ln = nn.LayerNorm(16)
                self.rms = nn.RMSNorm(16)

        model = _Model()
        orig_fc, orig_ln, orig_rms = model.fc, model.ln, model.rms

        # Duplicate replacements for every supported kernel type
        repls = [
            verify.KernelReplacement("matmul", 1, 1.5, "m1.py", module_fn=_matmul_kernel),
            verify.KernelReplacement("matmul", 2, 1.3, "m2.py", module_fn=_matmul_kernel),
            verify.KernelReplacement("layernorm", 3, 1.4, "ln1.py", module_fn=lambda x, w, b, e=1e-5: x),
            verify.KernelReplacement("layernorm", 4, 1.1, "ln2.py", module_fn=lambda x, w, b, e=1e-5: x),
            verify.KernelReplacement("rmsnorm", 5, 1.6, "r1.py", module_fn=_rmsnorm_kernel),
            verify.KernelReplacement("rmsnorm", 6, 1.2, "r2.py", module_fn=_rmsnorm_kernel),
        ]

        with verify.OptimizedModelContext(model, repls) as patched:
            self.assertIsInstance(patched.fc, verify._LinearWrapper)
            self.assertIs(patched.fc.original, orig_fc)
            self.assertNotIsInstance(patched.fc.original, verify._LinearWrapper)

            self.assertIsInstance(patched.ln, verify._LayerNormWrapper)
            self.assertIs(patched.ln.original, orig_ln)

            self.assertIsInstance(patched.rms, verify._RMSNormWrapper)
            self.assertIs(patched.rms.original, orig_rms)

        self.assertIs(model.fc, orig_fc)
        self.assertIs(model.ln, orig_ln)
        self.assertIs(model.rms, orig_rms)


# =========================================================================
# 4. verify.py _RMSNormWrapper & torch.nn.RMSNorm accuracy tests
# =========================================================================

class RMSNormWrapperTests(unittest.TestCase):
    def test_nn_rmsnorm_fp16_bf16_eps_none_numerical_accuracy(self):
        # Small-magnitude inputs expose the 65,536x eps bug if finfo(bf16/fp16).eps
        # were used instead of finfo(promote_types(x.dtype, float32)).eps.
        torch.manual_seed(42)
        for dtype, atol in (
            (torch.float16, 1e-3),
            (torch.bfloat16, 2e-3),
            (torch.float32, 1e-6),
            (torch.float64, 1e-12),
        ):
            for affine in (True, False):
                orig = nn.RMSNorm(16, eps=None, elementwise_affine=affine, dtype=dtype)
                if affine:
                    with torch.no_grad():
                        orig.weight.copy_(torch.randn(16, dtype=dtype))
                wrapper = verify._RMSNormWrapper(orig, _rmsnorm_kernel)

                # Test 1D, 2D, and 3D inputs with small magnitude (~1e-3)
                for shape in ((16,), (4, 16), (2, 5, 16)):
                    x = torch.randn(shape, dtype=dtype) * 1e-3
                    ref = orig(x)
                    got = wrapper(x)
                    self.assertEqual(got.shape, ref.shape)
                    self.assertEqual(got.dtype, ref.dtype)
                    torch.testing.assert_close(
                        got, ref, atol=atol, rtol=atol,
                        msg=f"Mismatch for dtype={dtype}, affine={affine}, shape={shape}",
                    )

    def test_rmsnorm_wrapper_caches_ones_weight_when_no_affine(self):
        orig = nn.RMSNorm(16, eps=None, elementwise_affine=False, dtype=torch.float16)
        seen_weights = []

        def spy_kernel(x, weight, eps):
            seen_weights.append(weight)
            return _rmsnorm_kernel(x, weight, eps)

        wrapper = verify._RMSNormWrapper(orig, spy_kernel)
        x = torch.randn(3, 16, dtype=torch.float16)
        _ = wrapper(x)
        _ = wrapper(x)
        self.assertEqual(len(seen_weights), 2)
        self.assertIs(seen_weights[0], seen_weights[1])

    def test_rmsnorm_multidim_normalized_shape_not_wrapped_and_safe_fallback(self):
        class _NormMix(nn.Module):
            def __init__(self):
                super().__init__()
                self.norm_1d = nn.RMSNorm(8)
                self.norm_2d = nn.RMSNorm((4, 8))

        model = _NormMix()
        orig_2d = model.norm_2d
        repl = verify.KernelReplacement("rmsnorm", 1, 1.5, "rms.py", module_fn=_rmsnorm_kernel)

        with verify.OptimizedModelContext(model, [repl]) as patched:
            self.assertIsInstance(patched.norm_1d, verify._RMSNormWrapper)
            self.assertIs(patched.norm_2d, orig_2d)

        # Direct instantiation with multi-dim normalized_shape delegates safely to original
        direct = verify._RMSNormWrapper(orig_2d, _rmsnorm_kernel)
        x = torch.randn(2, 4, 8)
        torch.testing.assert_close(direct(x), orig_2d(x), atol=0, rtol=0)

    def test_rmsnorm_custom_integer_normalized_shape_supported(self):
        class CustomRMSNorm(nn.Module):
            def __init__(self, dim: int):
                super().__init__()
                self.normalized_shape = dim  # integer instead of tuple
                self.weight = nn.Parameter(torch.ones(dim))
                self.eps = 1e-6

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return _rmsnorm_kernel(x, self.weight, self.eps)

        class _Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.norm = CustomRMSNorm(16)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.norm(x)

        model = _Model()
        x = torch.randn(3, 16)
        ref = model(x)
        repl = verify.KernelReplacement("rmsnorm", 1, 1.5, "rms.py", module_fn=_rmsnorm_kernel)
        with verify.OptimizedModelContext(model, [repl]) as patched:
            self.assertIsInstance(patched.norm, verify._RMSNormWrapper)
            torch.testing.assert_close(patched(x), ref, atol=1e-6, rtol=1e-6)


# =========================================================================
# 5. verify.py speedup is None guards
# =========================================================================

class VerifySpeedupNoneTests(unittest.TestCase):
    def test_speedup_none_guarded_across_discover_context_report_and_json(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ws = Path(tmpdir)
            opt_file = ws / "kernel_matmul_1_optimized.py"
            opt_file.write_text(
                "import torch\ndef kernel_fn(a, b):\n    return a @ b\n",
                encoding="utf-8",
            )
            state_file = ws / "orchestration_state.json"
            state_file.write_text(
                json.dumps({
                    "kernels": [
                        {
                            "rank": 1,
                            "op_type": "matmul",
                            "file": "workspace/kernel_matmul_1.py",
                            "speedup": None,
                            "best_speedup": None,
                        }
                    ]
                }),
                encoding="utf-8",
            )

            with patch.object(verify, "WORKSPACE_DIR", str(ws)), \
                 patch.object(verify, "ORCHESTRATION_STATE", str(state_file)):
                repls = verify.discover_optimized_kernels()
                # speedup is None -> treated as 0.0 (not > 1.0), does not raise TypeError
                self.assertEqual(repls, [])

            # Context __enter__ with speedup=None
            model = nn.Sequential(nn.Linear(8, 8))
            repl = verify.KernelReplacement("matmul", 1, None, str(opt_file))
            ctx = verify.OptimizedModelContext(model, [repl])
            with ctx:
                self.assertEqual(len(ctx.applied_summary), 1)
                self.assertIn("0.0x", ctx.applied_summary[0])

            # format_report and save_verification_json with speedup=None
            vr = verify.VerificationResult(
                model_name="Test",
                input_shape="1,8",
                dtype_str="float32",
                gpu_name="CPU",
                kernels_replaced=[{"type": "matmul", "rank": 1, "speedup": None, "path": str(opt_file)}],
                correctness="PASS",
                end_to_end_speedup=None,
            )
            report = verify.format_report(vr)
            self.assertIn("0.0x", report)
            self.assertIn("end_to_end_speedup: 0.00x", report)

            out_json = ws / "ver.json"
            verify.save_verification_json(vr, str(out_json))
            saved = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(saved["summary"]["end_to_end_speedup"], 0.0)


if __name__ == "__main__":
    unittest.main()
