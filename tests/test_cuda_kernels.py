"""Offline contract tests and GPU regression tests for all 9 CUDA C++ kernel templates.

Run offline (CPU-only):
    CUDA_VISIBLE_DEVICES="" python -m unittest tests/test_cuda_kernels.py -v

Run full (with GPU):
    python -m unittest tests/test_cuda_kernels.py -v
"""

from __future__ import annotations

import importlib
import sys
import unittest
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import reference  # noqa: E402
from kernels.cuda import _compile  # noqa: E402

ALL_CUDA_KERNELS = [
    ("matmul", "matmul_cuda"),
    ("flash_attention", "flash_attention_cuda"),
    ("softmax", "softmax_cuda"),
    ("layernorm", "layernorm_cuda"),
    ("rmsnorm", "rmsnorm_cuda"),
    ("fused_mlp", "fused_mlp_cuda"),
    ("cross_entropy", "cross_entropy_cuda"),
    ("rotary_embedding", "rotary_embedding_cuda"),
    ("reduce", "reduce_sum_cuda"),
]


def _bf16_large(shape, device: str = "cuda", seed: int = 123, scale: float = 1.0e5) -> torch.Tensor:
    """BF16 tensor with magnitudes > 65504 (FP16 max) to catch silent BF16->FP16 downcasts."""
    gen = torch.Generator(device=device).manual_seed(seed)
    return torch.randn(shape, generator=gen, device=device, dtype=torch.bfloat16) * scale


# =========================================================================
# Offline contract & structural tests (no GPU, no nvcc)
# =========================================================================

class CudaKernelOfflineContractTests(unittest.TestCase):
    def test_all_templates_exports_and_cuda_guards(self):
        for name, launcher in ALL_CUDA_KERNELS:
            with self.subTest(kernel=name):
                mod = importlib.import_module(f"kernels.cuda.{name}")
                self.assertEqual(mod.KERNEL_TYPE, name)
                self.assertEqual(mod.BACKEND, "cuda")
                self.assertTrue(callable(mod.kernel_fn))
                src = mod.CUDA_SRC
                self.assertIn("The agent can change anything in this file", mod.__doc__ or "")
                self.assertIn("c10::cuda::CUDAGuard", src)
                self.assertIn("C10_CUDA_KERNEL_LAUNCH_CHECK()", src)
                self.assertIn("getCurrentCUDAStream()", src)
                self.assertIn("AT_DISPATCH_FLOATING_TYPES_AND2", src)
                self.assertIn("int64_t", src)
                fwd = _compile._extract_forward_decl(src, launcher)
                self.assertTrue(fwd, f"Failed to extract forward declaration for {launcher}")

    def test_matmul_sm70_guard_alignment_and_no_kahan(self):
        from kernels.cuda import matmul
        src = matmul.CUDA_SRC
        self.assertIn("#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800", src)
        self.assertIn("union alignas(16)", src)
        self.assertNotIn("kahan", src.lower())

    def test_flash_attention_dynamic_smem_and_grid_x(self):
        from kernels.cuda import flash_attention
        src = flash_attention.CUDA_SRC
        self.assertIn("extern __shared__ float smem[];", src)
        self.assertIn("cudaDeviceGetAttribute", src)
        self.assertIn("cudaFuncSetAttribute", src)
        self.assertIn("cudaFuncAttributeMaxDynamicSharedMemorySize", src)
        self.assertNotIn("blockIdx.y", src)

    def test_alignment_guards_and_weight_dim_checks(self):
        for name in ("softmax", "layernorm", "rmsnorm"):
            with self.subTest(kernel=name):
                src = importlib.import_module(f"kernels.cuda.{name}").CUDA_SRC
                self.assertIn("uintptr_t", src)
                self.assertIn("alignof(", src)
        for name in ("layernorm", "rmsnorm"):
            with self.subTest(kernel=name):
                src = importlib.import_module(f"kernels.cuda.{name}").CUDA_SRC
                self.assertIn("weight.dim() == 1", src)

    def test_rotary_embedding_no_dead_code_or_intermediate_truncation(self):
        from kernels.cuda import rotary_embedding
        src = rotary_embedding.CUDA_SRC
        self.assertNotIn("precompute_freqs", src)
        self.assertFalse(hasattr(rotary_embedding, "_get_freqs"))
        self.assertFalse(hasattr(rotary_embedding, "_freq_cache"))
        self.assertNotIn("__fmul_rn", src)

    def test_cross_entropy_has_explicit_index_check(self):
        from kernels.cuda import cross_entropy
        self.assertIn("TORCH_CHECK_INDEX", cross_entropy.CUDA_SRC)

    def test_cpu_tensors_rejected_by_all_kernel_fns(self):
        x = torch.randn(4, 8)
        w = torch.randn(8)
        b = torch.randn(8)
        with self.assertRaises(AssertionError):
            importlib.import_module("kernels.cuda.matmul").kernel_fn(x, x.T)
        with self.assertRaises(AssertionError):
            importlib.import_module("kernels.cuda.softmax").kernel_fn(x)
        with self.assertRaises(AssertionError):
            importlib.import_module("kernels.cuda.layernorm").kernel_fn(x, w, b)
        with self.assertRaises(AssertionError):
            importlib.import_module("kernels.cuda.rmsnorm").kernel_fn(x, w)
        with self.assertRaises(AssertionError):
            importlib.import_module("kernels.cuda.reduce").kernel_fn(x)
        with self.assertRaises(AssertionError):
            importlib.import_module("kernels.cuda.cross_entropy").kernel_fn(x, torch.zeros(4, dtype=torch.long))
        with self.assertRaises(AssertionError):
            importlib.import_module("kernels.cuda.rotary_embedding").kernel_fn(
                torch.randn(1, 2, 4, 8), torch.randn(4, 4), torch.randn(4, 4)
            )
        with self.assertRaises(AssertionError):
            importlib.import_module("kernels.cuda.flash_attention").kernel_fn(
                torch.randn(1, 2, 4, 8), torch.randn(1, 2, 4, 8), torch.randn(1, 2, 4, 8)
            )
        with self.assertRaises(AssertionError):
            importlib.import_module("kernels.cuda.fused_mlp").kernel_fn(
                x, torch.randn(16, 8), torch.randn(16, 8), torch.randn(8, 16)
            )


# =========================================================================
# GPU regression tests against reference.py
# =========================================================================

@unittest.skipUnless(torch.cuda.is_available(), "CUDA GPU required")
class MatmulCUDATests(unittest.TestCase):
    def test_dtypes_and_non_16_multiple_shapes(self):
        from kernels.cuda.matmul import kernel_fn

        shapes = [(17, 33, 19), (129, 65, 131), (256, 256, 256), (1023, 513, 1025)]
        for dtype, tol in ((torch.float16, 1e-2), (torch.bfloat16, 2e-2), (torch.float32, 1e-4)):
            for M, K, N in shapes:
                with self.subTest(dtype=dtype, M=M, K=K, N=N):
                    torch.manual_seed(42)
                    A = torch.randn(M, K, device="cuda", dtype=dtype) * 0.25
                    B = torch.randn(K, N, device="cuda", dtype=dtype) * 0.25
                    out = kernel_fn(A, B)
                    ref = reference.matmul_ref(A, B)
                    self.assertEqual(out.dtype, dtype)
                    self.assertEqual(out.shape, ref.shape)
                    torch.testing.assert_close(out, ref, atol=tol, rtol=tol)

    def test_bf16_large_range_and_non_contiguous_and_empty(self):
        from kernels.cuda.matmul import kernel_fn

        # Positive large BF16 entries (> 65504) avoid catastrophic cancellation in cuBLAS
        # reduced-precision reduction while catching any silent BF16->FP16 downcast.
        gen = torch.Generator(device="cuda").manual_seed(1)
        A = (torch.rand((35, 37), generator=gen, device="cuda", dtype=torch.bfloat16) + 0.5) * 1.0e5
        B = (torch.rand((37, 29), generator=gen, device="cuda", dtype=torch.bfloat16) + 0.5) * 0.1
        out = kernel_fn(A, B)
        ref = reference.matmul_ref(A, B)
        ref_f32 = (A.float() @ B.float()).to(torch.bfloat16)
        self.assertTrue(torch.isfinite(out).all())
        torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(out, ref_f32, atol=2e-2, rtol=2e-2)

        # Non-contiguous transposed inputs
        torch.manual_seed(2)
        A_nc = torch.randn(40, 31, device="cuda", dtype=torch.float16).T
        B_nc = torch.randn(27, 40, device="cuda", dtype=torch.float16).T
        torch.testing.assert_close(kernel_fn(A_nc, B_nc), reference.matmul_ref(A_nc, B_nc), atol=1e-2, rtol=1e-2)

        # Empty shapes (including K == 0 -> zeros); use zeros (not empty) to avoid stale NaNs
        for shape_a, shape_b in [((0, 16), (16, 8)), ((8, 16), (16, 0)), ((8, 0), (0, 16))]:
            with self.subTest(shape_a=shape_a, shape_b=shape_b):
                a_e = torch.zeros(shape_a, device="cuda", dtype=torch.float16)
                b_e = torch.zeros(shape_b, device="cuda", dtype=torch.float16)
                out_e = kernel_fn(a_e, b_e)
                ref_e = reference.matmul_ref(a_e, b_e)
                self.assertEqual(out_e.shape, ref_e.shape)
                self.assertEqual(out_e.dtype, ref_e.dtype)
                if out_e.numel() > 0:
                    torch.testing.assert_close(out_e, ref_e, atol=0.0, rtol=0.0)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA GPU required")
class FlashAttentionCUDATests(unittest.TestCase):
    def test_causal_non_causal_and_dtypes(self):
        from kernels.cuda.flash_attention import kernel_fn

        for dtype, tol in ((torch.float16, 1e-2), (torch.bfloat16, 2e-2), (torch.float32, 1e-4)):
            for causal in (True, False):
                with self.subTest(dtype=dtype, causal=causal):
                    torch.manual_seed(42)
                    Q = torch.randn(2, 4, 37, 64, device="cuda", dtype=dtype)
                    K = torch.randn(2, 4, 37, 64, device="cuda", dtype=dtype)
                    V = torch.randn(2, 4, 37, 64, device="cuda", dtype=dtype)
                    out = kernel_fn(Q, K, V, causal=causal)
                    ref = reference.flash_attention_ref(Q, K, V, causal=causal)
                    self.assertEqual(out.dtype, dtype)
                    torch.testing.assert_close(out, ref, atol=tol, rtol=tol)

        # Verify causal flag actually changes output
        torch.manual_seed(7)
        Q = torch.randn(1, 2, 32, 64, device="cuda", dtype=torch.float16)
        K = torch.randn(1, 2, 32, 64, device="cuda", dtype=torch.float16)
        V = torch.randn(1, 2, 32, 64, device="cuda", dtype=torch.float16)
        self.assertFalse(torch.allclose(kernel_fn(Q, K, V, causal=True), kernel_fn(Q, K, V, causal=False), atol=1e-2, rtol=1e-2))

    def test_dynamic_smem_over_48kb_and_tile_fallback(self):
        from kernels.cuda.flash_attention import kernel_fn

        # D=128 requires >48KB dynamic smem (cudaFuncSetAttribute path);
        # D=256 exceeds 99KB for 32x32 tiles and exercises tile fallback.
        for head_dim in (128, 256):
            with self.subTest(head_dim=head_dim):
                torch.manual_seed(99)
                Q = torch.randn(1, 2, 45, head_dim, device="cuda", dtype=torch.float16)
                K = torch.randn(1, 2, 45, head_dim, device="cuda", dtype=torch.float16)
                V = torch.randn(1, 2, 45, head_dim, device="cuda", dtype=torch.float16)
                out = kernel_fn(Q, K, V, causal=True)
                ref = reference.flash_attention_ref(Q, K, V, causal=True)
                torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)

    def test_large_bh_above_65535_and_empty_and_custom_scale(self):
        from kernels.cuda.flash_attention import kernel_fn

        # B*H = 66560 > 65535 proves grid does not put B*H into grid.y
        torch.manual_seed(11)
        Q = torch.randn(1024, 65, 2, 8, device="cuda", dtype=torch.float16)
        K = torch.randn(1024, 65, 2, 8, device="cuda", dtype=torch.float16)
        V = torch.randn(1024, 65, 2, 8, device="cuda", dtype=torch.float16)
        out = kernel_fn(Q, K, V, causal=True, sm_scale=0.25)
        ref = reference.flash_attention_ref(Q, K, V, causal=True, sm_scale=0.25)
        torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)

        # Empty sequence
        q_e = torch.empty(1, 2, 0, 16, device="cuda", dtype=torch.float16)
        k_e = torch.empty(1, 2, 0, 16, device="cuda", dtype=torch.float16)
        v_e = torch.empty(1, 2, 0, 16, device="cuda", dtype=torch.float16)
        out_e = kernel_fn(q_e, k_e, v_e, causal=True)
        self.assertEqual(out_e.shape, q_e.shape)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA GPU required")
class SoftmaxCUDATests(unittest.TestCase):
    def test_dtypes_odd_unaligned_and_dims(self):
        from kernels.cuda.softmax import kernel_fn

        for dtype, tol in ((torch.float16, 1e-3), (torch.bfloat16, 2e-3), (torch.float32, 1e-5)):
            for shape in ((7, 1), (7, 3), (13, 17), (17, 1023), (8, 4097)):
                with self.subTest(dtype=dtype, shape=shape):
                    torch.manual_seed(42)
                    x = torch.randn(shape, device="cuda", dtype=dtype)
                    out = kernel_fn(x)
                    ref = reference.softmax_ref(x)
                    self.assertEqual(out.dtype, dtype)
                    torch.testing.assert_close(out, ref, atol=tol, rtol=tol)

        # Non-last dim and non-contiguous slice (unaligned offset)
        torch.manual_seed(5)
        x3 = torch.randn(3, 19, 17, device="cuda", dtype=torch.float16)
        for dim in (0, 1, -1, -2):
            torch.testing.assert_close(
                kernel_fn(x3, dim=dim), reference.softmax_ref(x3, dim=dim), atol=1e-3, rtol=1e-3
            )
        x_slice = torch.randn(8, 33, device="cuda", dtype=torch.float16)[:, 1:]
        torch.testing.assert_close(kernel_fn(x_slice), reference.softmax_ref(x_slice), atol=1e-3, rtol=1e-3)

    def test_0d_scalar_empty_and_bf16_large(self):
        from kernels.cuda.softmax import kernel_fn

        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            s = torch.tensor(3.5, device="cuda", dtype=dtype)
            for dim in (-1, 0):
                out = kernel_fn(s, dim=dim)
                ref = reference.softmax_ref(s, dim=dim)
                self.assertEqual(out.shape, ref.shape)
                self.assertEqual(out.dtype, ref.dtype)
                torch.testing.assert_close(out, ref, atol=1e-3, rtol=1e-3)
            with self.assertRaises(IndexError):
                kernel_fn(s, dim=1)

        # Empty tensors
        for shape in ((0, 16), (4, 0)):
            e = torch.empty(shape, device="cuda", dtype=torch.float16)
            out_e = kernel_fn(e)
            ref_e = reference.softmax_ref(e)
            self.assertEqual(out_e.shape, ref_e.shape)

        # BF16 dynamic range > FP16 max
        xb = _bf16_large((8, 33), seed=7, scale=1.0e5)
        out_b = kernel_fn(xb)
        ref_b = reference.softmax_ref(xb)
        self.assertTrue(torch.isfinite(out_b).all())
        torch.testing.assert_close(out_b, ref_b, atol=2e-3, rtol=2e-3)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA GPU required")
class LayerNormCUDATests(unittest.TestCase):
    def test_dtypes_unaligned_eps_and_validation(self):
        from kernels.cuda.layernorm import kernel_fn

        for dtype, tol in ((torch.float16, 1e-3), (torch.bfloat16, 2e-3), (torch.float32, 1e-5)):
            for shape in ((7,), (17, 1023), (3, 5, 131)):
                with self.subTest(dtype=dtype, shape=shape):
                    torch.manual_seed(42)
                    x = torch.randn(shape, device="cuda", dtype=dtype)
                    w = torch.randn(shape[-1], device="cuda", dtype=dtype)
                    b = torch.randn(shape[-1], device="cuda", dtype=dtype)
                    out = kernel_fn(x, w, b, eps=1e-5)
                    ref = reference.layernorm_ref(x, w, b, eps=1e-5)
                    self.assertEqual(out.dtype, dtype)
                    torch.testing.assert_close(out, ref, atol=tol, rtol=tol)

        # eps forwarding
        torch.manual_seed(9)
        x = torch.randn(8, 33, device="cuda", dtype=torch.float32) * 0.05
        w = torch.ones(33, device="cuda", dtype=torch.float32)
        b = torch.zeros(33, device="cuda", dtype=torch.float32)
        out_big_eps = kernel_fn(x, w, b, eps=1.0)
        ref_big_eps = reference.layernorm_ref(x, w, b, eps=1.0)
        torch.testing.assert_close(out_big_eps, ref_big_eps, atol=1e-5, rtol=1e-5)
        self.assertFalse(torch.allclose(out_big_eps, kernel_fn(x, w, b, eps=1e-5), atol=1e-2, rtol=1e-2))

        # weight.dim() != 1 and bias.dim() != 1 rejected
        with self.assertRaises(RuntimeError):
            kernel_fn(x, w.unsqueeze(0), b)
        with self.assertRaises(RuntimeError):
            kernel_fn(x, w, b.unsqueeze(0))

        # Unaligned slice & empty
        x_sl = torch.randn(8, 34, device="cuda", dtype=torch.float16)[:, 1:]
        w_sl = torch.randn(34, device="cuda", dtype=torch.float16)[1:]
        b_sl = torch.randn(34, device="cuda", dtype=torch.float16)[1:]
        torch.testing.assert_close(
            kernel_fn(x_sl, w_sl, b_sl), reference.layernorm_ref(x_sl, w_sl, b_sl), atol=1e-3, rtol=1e-3
        )
        for empty_shape in ((0, 16), (2, 3, 0)):
            xe = torch.empty(empty_shape, device="cuda", dtype=torch.float16)
            we = torch.ones(empty_shape[-1], device="cuda", dtype=torch.float16)
            be = torch.zeros(empty_shape[-1], device="cuda", dtype=torch.float16)
            self.assertEqual(kernel_fn(xe, we, be).shape, empty_shape)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA GPU required")
class RMSNormCUDATests(unittest.TestCase):
    def test_dtypes_unaligned_eps_and_validation(self):
        from kernels.cuda.rmsnorm import kernel_fn

        # Note: main's reference.rmsnorm_ref computes in input dtype without fp32
        # promotion, so fp16/bf16 tolerances allow for reference low-precision drift
        # while we also assert tight accuracy against fp32-promoted RMSNorm.
        for dtype, atol, rtol, f32_tol in (
            (torch.float16, 1e-2, 1e-2, 2e-3),
            (torch.bfloat16, 1e-1, 5e-2, 2e-2),
            (torch.float32, 1e-5, 1e-5, 1e-5),
        ):
            for shape in ((7,), (17, 1023), (3, 5, 131)):
                with self.subTest(dtype=dtype, shape=shape):
                    torch.manual_seed(42)
                    x = torch.randn(shape, device="cuda", dtype=dtype)
                    w = torch.randn(shape[-1], device="cuda", dtype=dtype)
                    out = kernel_fn(x, w, eps=1e-6)
                    ref = reference.rmsnorm_ref(x, w, eps=1e-6)
                    ref_f32 = reference.rmsnorm_ref(x.float(), w.float(), eps=1e-6).to(dtype)
                    self.assertEqual(out.dtype, dtype)
                    torch.testing.assert_close(out, ref, atol=atol, rtol=rtol)
                    torch.testing.assert_close(out, ref_f32, atol=f32_tol, rtol=f32_tol)

        # eps forwarding
        torch.manual_seed(13)
        x = torch.randn(8, 33, device="cuda", dtype=torch.float32) * 0.05
        w = torch.ones(33, device="cuda", dtype=torch.float32)
        out_big_eps = kernel_fn(x, w, eps=1.0)
        ref_big_eps = reference.rmsnorm_ref(x, w, eps=1.0)
        torch.testing.assert_close(out_big_eps, ref_big_eps, atol=1e-5, rtol=1e-5)
        self.assertFalse(torch.allclose(out_big_eps, kernel_fn(x, w, eps=1e-6), atol=1e-2, rtol=1e-2))

        # weight.dim() != 1 rejected
        with self.assertRaises(RuntimeError):
            kernel_fn(x, w.unsqueeze(0))

        # BF16 dynamic range > FP16 max
        xb = _bf16_large((8, 33), seed=21, scale=1.0e5)
        wb = torch.ones(33, device="cuda", dtype=torch.bfloat16)
        out_b = kernel_fn(xb, wb)
        ref_b = reference.rmsnorm_ref(xb, wb)
        ref_b_f32 = reference.rmsnorm_ref(xb.float(), wb.float()).to(torch.bfloat16)
        self.assertTrue(torch.isfinite(out_b).all())
        torch.testing.assert_close(out_b, ref_b, atol=1e-1, rtol=5e-2)
        torch.testing.assert_close(out_b, ref_b_f32, atol=2e-2, rtol=2e-2)

        # Empty tensors
        for empty_shape in ((0, 16), (2, 3, 0)):
            xe = torch.zeros(empty_shape, device="cuda", dtype=torch.float16)
            we = torch.ones(empty_shape[-1], device="cuda", dtype=torch.float16)
            self.assertEqual(kernel_fn(xe, we).shape, empty_shape)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA GPU required")
class FusedMLPCUDATests(unittest.TestCase):
    def test_activations_dtypes_and_shapes(self):
        from kernels.cuda.fused_mlp import kernel_fn

        outputs_by_act = {}
        for dtype, tol in ((torch.float16, 1e-2), (torch.bfloat16, 2e-2), (torch.float32, 1e-4)):
            for act in ("silu", "gelu", "relu2"):
                with self.subTest(dtype=dtype, activation=act):
                    torch.manual_seed(42)
                    x = torch.randn(37, 65, device="cuda", dtype=dtype)
                    wg = torch.randn(131, 65, device="cuda", dtype=dtype) * 0.05
                    wu = torch.randn(131, 65, device="cuda", dtype=dtype) * 0.05
                    wd = torch.randn(49, 131, device="cuda", dtype=dtype) * 0.05
                    out = kernel_fn(x, wg, wu, wd, activation=act)
                    ref = reference.fused_mlp_ref(x, wg, wu, wd, activation=act)
                    self.assertEqual(out.dtype, dtype)
                    self.assertEqual(out.shape, ref.shape)
                    torch.testing.assert_close(out, ref, atol=tol, rtol=tol)
                    if dtype == torch.float32:
                        outputs_by_act[act] = out

        self.assertFalse(torch.allclose(outputs_by_act["silu"], outputs_by_act["gelu"], atol=1e-4, rtol=1e-4))
        self.assertFalse(torch.allclose(outputs_by_act["silu"], outputs_by_act["relu2"], atol=1e-4, rtol=1e-4))

        # 3D input, empty shapes, invalid activation
        torch.manual_seed(3)
        x3 = torch.randn(2, 5, 32, device="cuda", dtype=torch.float16)
        wg = torch.randn(64, 32, device="cuda", dtype=torch.float16) * 0.05
        wu = torch.randn(64, 32, device="cuda", dtype=torch.float16) * 0.05
        wd = torch.randn(32, 64, device="cuda", dtype=torch.float16) * 0.05
        torch.testing.assert_close(
            kernel_fn(x3, wg, wu, wd, activation="gelu"),
            reference.fused_mlp_ref(x3, wg, wu, wd, activation="gelu"),
            atol=1e-2, rtol=1e-2,
        )
        with self.assertRaises(ValueError):
            kernel_fn(x3, wg, wu, wd, activation="tanh")

        for empty_x, empty_wg, empty_wu, empty_wd in [
            ((0, 16), (32, 16), (32, 16), (16, 32)),
            ((4, 0), (32, 0), (32, 0), (16, 32)),
            ((4, 16), (0, 16), (0, 16), (16, 0)),
        ]:
            xe = torch.zeros(empty_x, device="cuda", dtype=torch.float16)
            wge = torch.zeros(empty_wg, device="cuda", dtype=torch.float16)
            wue = torch.zeros(empty_wu, device="cuda", dtype=torch.float16)
            wde = torch.zeros(empty_wd, device="cuda", dtype=torch.float16)
            out_e = kernel_fn(xe, wge, wue, wde)
            ref_e = reference.fused_mlp_ref(xe, wge, wue, wde)
            self.assertEqual(out_e.shape, ref_e.shape)
            if out_e.numel() > 0:
                torch.testing.assert_close(out_e, ref_e, atol=0.0, rtol=0.0)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA GPU required")
class CrossEntropyCUDATests(unittest.TestCase):
    def test_dtypes_3d_ignore_index_and_oob_target_raises(self):
        from kernels.cuda.cross_entropy import kernel_fn

        for dtype, tol in ((torch.float16, 1e-2), (torch.bfloat16, 2e-2), (torch.float32, 1e-5)):
            with self.subTest(dtype=dtype):
                torch.manual_seed(42)
                logits = torch.randn(37, 1025, device="cuda", dtype=dtype)
                targets = torch.randint(0, 1025, (37,), device="cuda", dtype=torch.long)
                out = kernel_fn(logits, targets)
                # Compare against reference.cross_entropy_ref (.float() supports both main and fp32 ref)
                ref = reference.cross_entropy_ref(logits, targets).float()
                self.assertEqual(out.dtype, torch.float32)
                self.assertEqual(out.ndim, 0)
                torch.testing.assert_close(out, ref, atol=tol, rtol=tol)

        # 3D logits + ignore_index=-100
        torch.manual_seed(17)
        logits3 = torch.randn(3, 7, 131, device="cuda", dtype=torch.float32)
        targets3 = torch.randint(0, 131, (3, 7), device="cuda", dtype=torch.long)
        targets3[0, 2] = -100
        targets3[2, 5] = -100
        out3 = kernel_fn(logits3, targets3)
        ref3 = reference.cross_entropy_ref(logits3, targets3).float()
        torch.testing.assert_close(out3, ref3, atol=1e-5, rtol=1e-5)

        # All targets ignored and empty batch -> NaN float32 scalar
        all_ign = torch.full((4,), -100, device="cuda", dtype=torch.long)
        out_ign = kernel_fn(torch.randn(4, 16, device="cuda", dtype=torch.float16), all_ign)
        self.assertEqual(out_ign.dtype, torch.float32)
        self.assertTrue(torch.isnan(out_ign).item())

        out_empty = kernel_fn(
            torch.empty(0, 16, device="cuda", dtype=torch.float16),
            torch.empty(0, device="cuda", dtype=torch.long),
        )
        self.assertEqual(out_empty.dtype, torch.float32)
        self.assertTrue(torch.isnan(out_empty).item())

        # Out-of-range targets (!= ignore_index) MUST raise IndexError, not silently contribute 0
        logits_small = torch.randn(4, 10, device="cuda", dtype=torch.float32)
        for bad_target in (-1, 10, 999):
            with self.subTest(bad_target=bad_target):
                bad_targets = torch.tensor([0, bad_target, 2, -100], device="cuda", dtype=torch.long)
                with self.assertRaises(IndexError):
                    kernel_fn(logits_small, bad_targets)

        # Verify CUDA context stays healthy after out-of-range IndexError
        good_targets = torch.tensor([0, 1, 2, 3], device="cuda", dtype=torch.long)
        torch.testing.assert_close(
            kernel_fn(logits_small, good_targets),
            reference.cross_entropy_ref(logits_small, good_targets).float(),
            atol=1e-5, rtol=1e-5,
        )

        # BF16 dynamic range > FP16 max
        logits_bf16 = _bf16_large((16, 129), seed=31, scale=1.0e5)
        targets_bf16 = torch.randint(0, 129, (16,), device="cuda", dtype=torch.long)
        out_bf16 = kernel_fn(logits_bf16, targets_bf16)
        ref_bf16 = reference.cross_entropy_ref(logits_bf16, targets_bf16).float()
        self.assertTrue(torch.isfinite(out_bf16).item())
        torch.testing.assert_close(out_bf16, ref_bf16, atol=2e-2, rtol=2e-2)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA GPU required")
class RotaryEmbeddingCUDATests(unittest.TestCase):
    def test_dtypes_and_all_broadcast_shapes(self):
        from kernels.cuda.rotary_embedding import kernel_fn

        broadcast_cases = [
            ((2, 4, 19, 64), (19, 32), (19, 32)),
            ((2, 4, 19, 64), (2, 1, 19, 32), (2, 1, 19, 32)),
            ((2, 4, 19, 64), (1, 1, 19, 32), (1, 1, 19, 32)),
            ((2, 4, 19, 64), (2, 4, 19, 32), (2, 4, 19, 32)),
            ((2, 4, 19, 64), (1, 32), (1, 32)),
            ((2, 4, 19, 64), (32,), (32,)),
            ((2, 4, 19, 64), (), ()),
            ((2, 4, 19, 64), (2, 1, 19, 32), (19, 32)),  # asymmetric broadcast
            ((19, 64), (19, 32), (19, 32)),              # 2D x
            ((64,), (32,), (32,)),                       # 1D x
        ]
        # Pure fp32 CUDA math vs reference.rotary_embedding_ref (which truncates
        # intermediate x1*cos / x2*sin products in fp16/bf16) -> allow 1-2 ULP delta.
        for dtype, tol in ((torch.float16, 1e-2), (torch.bfloat16, 2e-2), (torch.float32, 1e-5)):
            for x_shape, cos_shape, sin_shape in broadcast_cases:
                with self.subTest(dtype=dtype, x_shape=x_shape, cos_shape=cos_shape, sin_shape=sin_shape):
                    torch.manual_seed(42)
                    x = torch.randn(x_shape, device="cuda", dtype=dtype)
                    cos = torch.randn(cos_shape, device="cuda", dtype=dtype)
                    sin = torch.randn(sin_shape, device="cuda", dtype=dtype)
                    out = kernel_fn(x, cos, sin)
                    ref = reference.rotary_embedding_ref(x, cos, sin)
                    self.assertEqual(out.dtype, ref.dtype)
                    self.assertEqual(out.shape, ref.shape)
                    torch.testing.assert_close(out, ref, atol=tol, rtol=tol)

    def test_non_contiguous_bf16_large_and_empty(self):
        from kernels.cuda.rotary_embedding import kernel_fn

        # Non-contiguous sliced cos/sin
        torch.manual_seed(11)
        x = torch.randn(2, 3, 17, 32, device="cuda", dtype=torch.float16).transpose(1, 2).transpose(1, 2)
        cos_full = torch.randn(40, 16, device="cuda", dtype=torch.float16)
        sin_full = torch.randn(40, 16, device="cuda", dtype=torch.float16)
        cos_sl = cos_full[3:37:2]  # length 17, strided & offset
        sin_sl = sin_full[3:37:2]
        torch.testing.assert_close(
            kernel_fn(x, cos_sl, sin_sl),
            reference.rotary_embedding_ref(x, cos_sl, sin_sl),
            atol=1e-2, rtol=1e-2,
        )

        # BF16 values > FP16 max (small angle + positive inputs avoid near-zero cancellation)
        gen = torch.Generator(device="cuda").manual_seed(5)
        xb = (torch.rand((2, 2, 13, 32), generator=gen, device="cuda", dtype=torch.bfloat16) + 0.5) * 1.0e5
        theta = torch.linspace(0.05, 0.2, 13 * 16, device="cuda").reshape(13, 16)
        cos_b = torch.cos(theta).to(torch.bfloat16)
        sin_b = torch.sin(theta).to(torch.bfloat16)
        out_b = kernel_fn(xb, cos_b, sin_b)
        ref_b = reference.rotary_embedding_ref(xb, cos_b, sin_b)
        self.assertTrue(torch.isfinite(out_b).all())
        torch.testing.assert_close(out_b, ref_b, atol=2e-2, rtol=2e-2)

        # Empty tensors
        for x_shape, c_shape in [((0, 4, 8, 16), (8, 8)), ((2, 4, 0, 16), (1, 8)), ((2, 4, 8, 0), (8, 0))]:
            xe = torch.zeros(x_shape, device="cuda", dtype=torch.float16)
            ce = torch.zeros(c_shape, device="cuda", dtype=torch.float16)
            se = torch.zeros(c_shape, device="cuda", dtype=torch.float16)
            self.assertEqual(kernel_fn(xe, ce, se).shape, reference.rotary_embedding_ref(xe, ce, se).shape)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA GPU required")
class ReduceCUDATests(unittest.TestCase):
    def test_dtypes_dims_keepdim_and_non_contiguous(self):
        from kernels.cuda.reduce import kernel_fn

        for dtype, tol in ((torch.float16, 1e-2), (torch.bfloat16, 2e-2), (torch.float32, 1e-4)):
            torch.manual_seed(42)
            x3 = torch.randn(4, 17, 33, device="cuda", dtype=dtype) * 0.25
            for dim in (-1, 0, 1, -2):
                with self.subTest(dtype=dtype, dim=dim, keepdim=False):
                    out = kernel_fn(x3, dim=dim)
                    ref = reference.reduce_sum_ref(x3, dim=dim)
                    self.assertEqual(out.dtype, dtype)
                    self.assertEqual(out.shape, ref.shape)
                    torch.testing.assert_close(out, ref, atol=tol, rtol=tol)

                with self.subTest(dtype=dtype, dim=dim, keepdim=True):
                    out_k = kernel_fn(x3, dim=dim, keepdim=True)
                    ref_k = x3.sum(dim=dim, keepdim=True)
                    self.assertEqual(out_k.shape, ref_k.shape)
                    torch.testing.assert_close(out_k, ref_k, atol=tol, rtol=tol)

        # 1D -> 0D scalar when keepdim=False, (1,) when keepdim=True
        x1 = torch.randn(37, device="cuda", dtype=torch.float16)
        out_1d = kernel_fn(x1, dim=-1)
        ref_1d = reference.reduce_sum_ref(x1, dim=-1)
        self.assertEqual(out_1d.shape, ())
        self.assertEqual(out_1d.shape, ref_1d.shape)
        torch.testing.assert_close(out_1d, ref_1d, atol=1e-2, rtol=1e-2)
        self.assertEqual(kernel_fn(x1, dim=-1, keepdim=True).shape, (1,))

        # Non-contiguous slices (dim == -1 AND dim != -1)
        x_nc = torch.randn(19, 34, device="cuda", dtype=torch.float16)[:, 1::2]
        torch.testing.assert_close(
            kernel_fn(x_nc, dim=-1), reference.reduce_sum_ref(x_nc, dim=-1), atol=1e-2, rtol=1e-2
        )
        torch.testing.assert_close(
            kernel_fn(x_nc.T, dim=-1), reference.reduce_sum_ref(x_nc.T, dim=-1), atol=1e-2, rtol=1e-2
        )

    def test_0d_scalar_empty_dims_and_bf16_large(self):
        from kernels.cuda.reduce import kernel_fn

        # 0-D scalar
        s = torch.tensor(3.5, device="cuda", dtype=torch.float16)
        for dim in (-1, 0):
            for keepdim in (False, True):
                out = kernel_fn(s, dim=dim, keepdim=keepdim)
                ref = s.sum(dim=dim, keepdim=keepdim)
                self.assertEqual(out.shape, ref.shape)
                self.assertEqual(out.dtype, ref.dtype)
                torch.testing.assert_close(out, ref, atol=0.0, rtol=0.0)
        with self.assertRaises(IndexError):
            kernel_fn(s, dim=1)

        # Empty dimensions (both reduced dim == 0 and non-reduced dim == 0)
        for shape, dim, keepdim in [
            ((2, 0), -1, False),
            ((2, 0), -1, True),
            ((2, 0), 0, False),
            ((0, 5), -1, False),
            ((2, 0, 3), 1, False),
            ((2, 0, 3), 1, True),
            ((0,), -1, False),
        ]:
            with self.subTest(shape=shape, dim=dim, keepdim=keepdim):
                xe = torch.empty(shape, device="cuda", dtype=torch.float16)
                out_e = kernel_fn(xe, dim=dim, keepdim=keepdim)
                ref_e = xe.sum(dim=dim, keepdim=keepdim)
                self.assertEqual(out_e.shape, ref_e.shape)
                self.assertEqual(out_e.dtype, ref_e.dtype)
                if out_e.numel() > 0:
                    torch.testing.assert_close(out_e, ref_e, atol=0.0, rtol=0.0)

        # BF16 dynamic range > FP16 max
        xb = _bf16_large((8, 17), seed=19, scale=1.0e5)
        out_b = kernel_fn(xb, dim=-1)
        ref_b = reference.reduce_sum_ref(xb, dim=-1)
        self.assertTrue(torch.isfinite(out_b).all())
        torch.testing.assert_close(out_b, ref_b, atol=2e-2, rtol=2e-2)


if __name__ == "__main__":
    unittest.main()
