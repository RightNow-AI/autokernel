"""
AutoKernel -- CUDA C++ Softmax kernel.

Current kernel: Row-parallel numerically stable softmax with warp-level reductions.
Target metric: throughput (higher is better)
Secondary: correctness must ALWAYS pass

Features:
  - Numerically stable softmax (subtract row max before exp) in fp32
  - Warp-level tree reductions via __shfl_xor_sync for max and sum
  - Grid-stride loop over rows with 64-bit indexing for large row counts
  - Alignment-checked vectorized loads/stores with scalar fallback
  - Single-exp 2-input-read path across FP16, BF16, and FP32 (no 3-read/2-expf regression)
  - One warp per row; supports arbitrary dim, 0-D scalars, and odd row lengths
  - __expf / __fdividef for fast math intrinsics

The agent can change anything in this file:
  - Block size, warps per block, vectorization strategy
  - Reduction algorithm, memory access pattern
  - Any CUDA intrinsic or PTX instruction
"""

KERNEL_TYPE = "softmax"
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
#include <cmath>
#include <cstdint>

constexpr int WARPS_PER_BLOCK = 8;
constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * 32;

template <typename T, int N>
struct alignas(sizeof(T) * N) Vec {
    T val[N];
};

__device__ __forceinline__ float warp_reduce_max(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, offset));
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, offset);
    }
    return val;
}

// Unified row-parallel softmax (2 reads of input, 1 __expf per element).
// Vectorizes 2 elements for 16-bit types (half2/bf16x2 equivalent) and 4 for fp32
// when row pointers satisfy alignment, with automatic scalar fallback.
template <typename scalar_t>
__global__ void __launch_bounds__(THREADS_PER_BLOCK)
softmax_kernel(
    const scalar_t* __restrict__ input,
    scalar_t*       __restrict__ output,
    int64_t n_rows,
    int64_t n_cols
) {
    constexpr int VEC = (sizeof(scalar_t) <= 2) ? 2 : ((sizeof(scalar_t) == 4) ? 4 : 1);
    using VecT = Vec<scalar_t, VEC>;

    const int64_t warp_global = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
    const int lane            = threadIdx.x % 32;
    const int64_t total_warps = (static_cast<int64_t>(gridDim.x) * blockDim.x) / 32;

    const int64_t n_vec = n_cols / VEC;
    const int64_t tail_start = n_vec * VEC;

    for (int64_t row = warp_global; row < n_rows; row += total_warps) {
        const scalar_t* row_in  = input  + row * n_cols;
        scalar_t*       row_out = output + row * n_cols;

        const bool in_aligned = (VEC > 1) &&
            ((reinterpret_cast<uintptr_t>(row_in) % alignof(VecT)) == 0);
        const bool out_aligned = (VEC > 1) &&
            ((reinterpret_cast<uintptr_t>(row_out) % alignof(VecT)) == 0);

        // ---- Pass 1: find row max (1st read of row_in) ----
        float thread_max = -INFINITY;
        if (in_aligned) {
            const VecT* in_v = reinterpret_cast<const VecT*>(row_in);
            for (int64_t i = lane; i < n_vec; i += 32) {
                VecT v = in_v[i];
                #pragma unroll
                for (int j = 0; j < VEC; j++) {
                    thread_max = fmaxf(thread_max, static_cast<float>(v.val[j]));
                }
            }
            for (int64_t col = tail_start + lane; col < n_cols; col += 32) {
                thread_max = fmaxf(thread_max, static_cast<float>(row_in[col]));
            }
        } else {
            for (int64_t col = lane; col < n_cols; col += 32) {
                thread_max = fmaxf(thread_max, static_cast<float>(row_in[col]));
            }
        }
        const float row_max = warp_reduce_max(thread_max);

        // ---- Pass 2: exp(x - max), stash numerator, accumulate sum (2nd read of row_in, 1 expf) ----
        float thread_sum = 0.0f;
        if (in_aligned && out_aligned) {
            const VecT* in_v = reinterpret_cast<const VecT*>(row_in);
            VecT* out_v = reinterpret_cast<VecT*>(row_out);
            for (int64_t i = lane; i < n_vec; i += 32) {
                VecT v = in_v[i];
                VecT out_pack;
                #pragma unroll
                for (int j = 0; j < VEC; j++) {
                    float val = __expf(static_cast<float>(v.val[j]) - row_max);
                    out_pack.val[j] = static_cast<scalar_t>(val);
                    thread_sum += val;
                }
                out_v[i] = out_pack;
            }
            for (int64_t col = tail_start + lane; col < n_cols; col += 32) {
                float val = __expf(static_cast<float>(row_in[col]) - row_max);
                row_out[col] = static_cast<scalar_t>(val);
                thread_sum += val;
            }
        } else {
            for (int64_t col = lane; col < n_cols; col += 32) {
                float val = __expf(static_cast<float>(row_in[col]) - row_max);
                row_out[col] = static_cast<scalar_t>(val);
                thread_sum += val;
            }
        }
        const float row_sum = warp_reduce_sum(thread_sum);

        // ---- Normalize stashed numerators by row_sum ----
        const float inv_sum = __fdividef(1.0f, row_sum);
        if (out_aligned) {
            VecT* out_v = reinterpret_cast<VecT*>(row_out);
            for (int64_t i = lane; i < n_vec; i += 32) {
                VecT v = out_v[i];
                #pragma unroll
                for (int j = 0; j < VEC; j++) {
                    v.val[j] = static_cast<scalar_t>(static_cast<float>(v.val[j]) * inv_sum);
                }
                out_v[i] = v;
            }
            for (int64_t col = tail_start + lane; col < n_cols; col += 32) {
                row_out[col] = static_cast<scalar_t>(static_cast<float>(row_out[col]) * inv_sum);
            }
        } else {
            for (int64_t col = lane; col < n_cols; col += 32) {
                row_out[col] = static_cast<scalar_t>(static_cast<float>(row_out[col]) * inv_sum);
            }
        }
    }
}

torch::Tensor softmax_cuda(torch::Tensor input) {
    TORCH_CHECK(input.is_cuda(), "input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "input must be contiguous");
    TORCH_CHECK(input.dim() >= 1, "input must have at least 1 dimension");

    const c10::cuda::CUDAGuard device_guard(input.device());
    auto output = torch::empty_like(input);
    if (input.numel() == 0) {
        return output;
    }

    const int64_t n_cols = input.size(input.dim() - 1);
    const int64_t n_rows = input.numel() / n_cols;
    const int64_t blocks = (n_rows + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    const unsigned int grid = static_cast<unsigned int>(std::min<int64_t>(blocks, 65535));
    auto stream = c10::cuda::getCurrentCUDAStream();

    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::ScalarType::Half, at::ScalarType::BFloat16, input.scalar_type(),
        "softmax_cuda", [&] {
            softmax_kernel<scalar_t><<<grid, THREADS_PER_BLOCK, 0, stream>>>(
                input.data_ptr<scalar_t>(),
                output.data_ptr<scalar_t>(),
                n_rows, n_cols);
        });

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
"""

_module = None


def _get_module():
    global _module
    if _module is None:
        _module = compile_cuda(CUDA_SRC, "softmax_cuda")
    return _module


def kernel_fn(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Entry point called by bench.py. Must match reference.softmax_ref signature."""
    assert x.is_cuda

    if x.ndim == 0:
        if dim not in (0, -1):
            raise IndexError(f"Dimension out of range (expected to be in range of [-1, 0], but got {dim})")
        orig_dtype = x.dtype
        needs_cast = orig_dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
        x_2d = (x.to(torch.float32) if needs_cast else x).reshape(1, 1).contiguous()
        out = _get_module().softmax_cuda(x_2d).reshape(())
        return out.to(orig_dtype) if needs_cast else out

    if dim < 0:
        dim = x.ndim + dim
    if not (0 <= dim < x.ndim):
        raise IndexError(f"Dimension out of range (expected [0, {x.ndim}), got {dim})")

    if x.numel() == 0:
        return torch.empty_like(x)

    if dim != x.ndim - 1:
        return kernel_fn(x.transpose(dim, -1), dim=-1).transpose(dim, -1).contiguous()

    orig_shape = x.shape
    orig_dtype = x.dtype
    needs_cast = orig_dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
    x_c = (x.to(torch.float32) if needs_cast else x).contiguous()
    x_2d = x_c.unsqueeze(0) if x_c.ndim == 1 else x_c.reshape(-1, x_c.shape[-1])

    out = _get_module().softmax_cuda(x_2d)
    if needs_cast:
        out = out.to(orig_dtype)
    return out.reshape(orig_shape)
