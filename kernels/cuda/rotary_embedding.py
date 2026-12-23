"""
AutoKernel -- CUDA C++ Rotary Embedding (RoPE) kernel.

Current kernel: Interleaved sin/cos rotation with zero-copy broadcast indexing.
Target metric: throughput (higher is better)
Secondary: correctness must ALWAYS pass

Features:
  - Pure fp32 rotation math without intermediate low-precision truncation
  - Unified FP16/BF16/FP32 template via AT_DISPATCH_FLOATING_TYPES_AND2
  - Full PyTorch broadcast support for cos/sin (e.g. [N, D/2], [B, 1, N, D/2], [1, D/2], [D/2])
  - Grid-stride loop with 64-bit indexing and empty-tensor guards

The agent can change anything in this file:
  - Vectorized pair loads/stores, block sizes, grid-stride policy
  - Shared memory caching for cos/sin frequency tables
  - Any CUDA intrinsic or PTX instruction
"""

KERNEL_TYPE = "rotary_embedding"
BACKEND = "cuda"

import torch
from kernels.cuda._compile import compile_cuda

CUDA_SRC = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>

constexpr int BLOCK_SIZE = 256;
constexpr int MAX_BROADCAST_DIMS = 8;

struct BroadcastSpec {
    int ndim;
    int64_t sizes[MAX_BROADCAST_DIMS];
    int64_t cos_strides[MAX_BROADCAST_DIMS];
    int64_t sin_strides[MAX_BROADCAST_DIMS];
};

// Coalesce unit and contiguous/broadcast-compatible adjacent dims to keep
// per-element index decoding minimal while supporting arbitrary broadcast shapes.
static bool build_broadcast_spec(
    const torch::Tensor& cos_exp,
    const torch::Tensor& sin_exp,
    BroadcastSpec& spec
) {
    const int ndim = static_cast<int>(cos_exp.dim());
    int out_ndim = 0;
    int64_t sizes[64];
    int64_t cs[64];
    int64_t ss[64];

    for (int i = 0; i < ndim; i++) {
        int64_t sz = cos_exp.size(i);
        if (sz == 1) continue;
        int64_t c_st = cos_exp.stride(i);
        int64_t s_st = sin_exp.stride(i);
        if (out_ndim > 0 &&
            cs[out_ndim - 1] == c_st * sz &&
            ss[out_ndim - 1] == s_st * sz) {
            sizes[out_ndim - 1] *= sz;
            cs[out_ndim - 1] = c_st;
            ss[out_ndim - 1] = s_st;
        } else {
            if (out_ndim >= 64) return false;
            sizes[out_ndim] = sz;
            cs[out_ndim] = c_st;
            ss[out_ndim] = s_st;
            out_ndim++;
        }
    }

    if (out_ndim > MAX_BROADCAST_DIMS) {
        return false;
    }
    spec.ndim = out_ndim;
    for (int i = 0; i < out_ndim; i++) {
        spec.sizes[i] = sizes[i];
        spec.cos_strides[i] = cs[i];
        spec.sin_strides[i] = ss[i];
    }
    return true;
}

// Apply rotary embedding to interleaved pairs (x[2i], x[2i+1]) in pure fp32:
//   out[2i]   = x[2i] * cos - x[2i+1] * sin
//   out[2i+1] = x[2i] * sin + x[2i+1] * cos
template <typename scalar_t>
__global__ void __launch_bounds__(BLOCK_SIZE)
rotary_embedding_kernel(
    const scalar_t* __restrict__ x,
    scalar_t*       __restrict__ output,
    const scalar_t* __restrict__ cos_ptr,
    const scalar_t* __restrict__ sin_ptr,
    int64_t total_pairs,
    BroadcastSpec spec
) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total_pairs;
         idx += stride) {
        int64_t rem = idx;
        int64_t cos_off = 0;
        int64_t sin_off = 0;
        for (int dim = spec.ndim - 1; dim >= 0; --dim) {
            int64_t sz = spec.sizes[dim];
            int64_t coord = rem % sz;
            rem /= sz;
            cos_off += coord * spec.cos_strides[dim];
            sin_off += coord * spec.sin_strides[dim];
        }

        const int64_t base_idx = idx * 2;
        const float x0 = static_cast<float>(x[base_idx]);
        const float x1 = static_cast<float>(x[base_idx + 1]);
        const float c = static_cast<float>(cos_ptr[cos_off]);
        const float s = static_cast<float>(sin_ptr[sin_off]);

        output[base_idx]     = static_cast<scalar_t>(x0 * c - x1 * s);
        output[base_idx + 1] = static_cast<scalar_t>(x0 * s + x1 * c);
    }
}

torch::Tensor rotary_embedding_cuda(
    torch::Tensor x, torch::Tensor cos_exp, torch::Tensor sin_exp
) {
    TORCH_CHECK(x.is_cuda() && cos_exp.is_cuda() && sin_exp.is_cuda(),
                "x, cos, and sin must be CUDA tensors");
    TORCH_CHECK(x.device() == cos_exp.device() && x.device() == sin_exp.device(),
                "x, cos, and sin must be on the same CUDA device");
    TORCH_CHECK(x.is_contiguous(), "x must be contiguous");
    TORCH_CHECK(x.dim() >= 1, "x must have at least 1 dimension");
    TORCH_CHECK(x.size(x.dim() - 1) % 2 == 0, "head_dim (last dim) must be even");
    TORCH_CHECK(x.scalar_type() == cos_exp.scalar_type() &&
                x.scalar_type() == sin_exp.scalar_type(),
                "x, cos, and sin must have the same dtype");

    auto pair_sizes = x.sizes().vec();
    pair_sizes.back() /= 2;
    c10::IntArrayRef expected_pair_sizes(pair_sizes);
    TORCH_CHECK(cos_exp.sizes() == expected_pair_sizes && sin_exp.sizes() == expected_pair_sizes,
                "cos and sin must match x pair shape [..., D/2]");

    const c10::cuda::CUDAGuard device_guard(x.device());
    auto output = torch::empty_like(x);
    if (x.numel() == 0) {
        return output;
    }

    BroadcastSpec spec{};
    torch::Tensor cos_buf = cos_exp;
    torch::Tensor sin_buf = sin_exp;
    if (!build_broadcast_spec(cos_buf, sin_buf, spec)) {
        cos_buf = cos_buf.contiguous();
        sin_buf = sin_buf.contiguous();
        bool ok = build_broadcast_spec(cos_buf, sin_buf, spec);
        TORCH_CHECK(ok, "Failed to construct broadcast spec for rotary_embedding");
    }

    const int64_t total_pairs = x.numel() / 2;
    const int64_t blocks = (total_pairs + BLOCK_SIZE - 1) / BLOCK_SIZE;
    const unsigned int grid = static_cast<unsigned int>(std::min<int64_t>(blocks, 65535));
    auto stream = c10::cuda::getCurrentCUDAStream();

    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::ScalarType::Half, at::ScalarType::BFloat16, x.scalar_type(),
        "rotary_embedding_cuda", [&] {
            rotary_embedding_kernel<scalar_t><<<dim3(grid), dim3(BLOCK_SIZE), 0, stream>>>(
                x.data_ptr<scalar_t>(),
                output.data_ptr<scalar_t>(),
                cos_buf.data_ptr<scalar_t>(),
                sin_buf.data_ptr<scalar_t>(),
                total_pairs,
                spec);
        });

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
"""

_module = None


def _get_module():
    global _module
    if _module is None:
        _module = compile_cuda(CUDA_SRC, "rotary_embedding_cuda")
    return _module


def kernel_fn(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Entry point called by bench.py. Must match reference.rotary_embedding_ref signature."""
    assert x.is_cuda and cos.is_cuda and sin.is_cuda
    if x.ndim < 1:
        raise ValueError("rotary_embedding input x must have at least 1 dimension")
    if x.shape[-1] % 2 != 0:
        raise ValueError(f"rotary_embedding last dim must be even, got {x.shape[-1]}")

    x_pair_shape = (*x.shape[:-1], x.shape[-1] // 2)
    out_pair_shape = torch.broadcast_shapes(x_pair_shape, cos.shape, sin.shape)
    out_x_shape = (*out_pair_shape[:-1], out_pair_shape[-1] * 2)

    orig_dtype = torch.promote_types(x.dtype, torch.promote_types(cos.dtype, sin.dtype))
    needs_cast = orig_dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
    compute_dtype = torch.float32 if needs_cast else orig_dtype

    x_in = x.to(compute_dtype)
    if x_in.shape != out_x_shape:
        x_in = x_in.expand(out_x_shape)
    x_in = x_in.contiguous()

    # Zero-copy broadcast expansion for cos/sin
    cos_exp = cos.to(compute_dtype).expand(out_pair_shape)
    sin_exp = sin.to(compute_dtype).expand(out_pair_shape)

    out = _get_module().rotary_embedding_cuda(x_in, cos_exp, sin_exp)
    return out.to(orig_dtype) if needs_cast else out
