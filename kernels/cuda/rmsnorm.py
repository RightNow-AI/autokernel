"""
AutoKernel -- CUDA C++ RMSNorm kernel.

Current kernel: Fused RMSNorm with warp-shuffle reduction and vectorized loads.
Target metric: throughput (higher is better)
Secondary: correctness must ALWAYS pass

Features:
  - Single-pass RMS computation in fp32: rms = sqrt(mean(x^2) + eps)
  - Warp shuffle cascade (__shfl_down_sync) for fast intra-warp sum reduction
  - Block-level reduction via shared memory across warps
  - rsqrtf() for fast inverse square root with runtime eps
  - Alignment-checked vectorized loads/stores with automatic scalar fallback
  - Unified FP16/BF16/FP32 template via AT_DISPATCH_FLOATING_TYPES_AND2
  - Fused normalize + scale in one output pass with 64-bit indexing

The agent can change anything in this file:
  - Block sizes, thread counts, vectorization width
  - Reduction strategy, shared memory layout
  - Any CUDA intrinsic or PTX instruction
"""

KERNEL_TYPE = "rmsnorm"
BACKEND = "cuda"

import math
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

template <typename T, int N>
struct alignas(sizeof(T) * N) Vec {
    T val[N];
};

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

template <typename scalar_t>
__global__ void __launch_bounds__(1024)
rmsnorm_kernel(
    const scalar_t* __restrict__ X,
    const scalar_t* __restrict__ W,
    scalar_t*       __restrict__ OUT,
    int64_t M, int64_t N, float eps
) {
    constexpr int VEC = (sizeof(scalar_t) <= 2) ? 8 : ((sizeof(scalar_t) == 4) ? 4 : 2);
    using VecT = Vec<scalar_t, VEC>;

    const int tid = threadIdx.x;
    const int blockSize = blockDim.x;
    const int warp_id = tid / 32;
    const int lane_id = tid % 32;
    const int num_warps = blockSize / 32;

    const int64_t n_vec = N / VEC;
    const int64_t tail_start = n_vec * VEC;
    const bool w_aligned = (reinterpret_cast<uintptr_t>(W) % alignof(VecT)) == 0;

    __shared__ float shared_sums[32];
    __shared__ float s_rms_inv;

    for (int64_t row = blockIdx.x; row < M; row += gridDim.x) {
        const scalar_t* x_row = X + row * N;
        scalar_t* out_row = OUT + row * N;

        const bool in_aligned = (reinterpret_cast<uintptr_t>(x_row) % alignof(VecT)) == 0;
        const bool out_aligned = (reinterpret_cast<uintptr_t>(out_row) % alignof(VecT)) == 0;

        // Phase 1: Sum of squares in fp32
        float local_sum_sq = 0.0f;
        if (in_aligned) {
            const VecT* x_v = reinterpret_cast<const VecT*>(x_row);
            for (int64_t i = tid; i < n_vec; i += blockSize) {
                VecT v = x_v[i];
                #pragma unroll
                for (int j = 0; j < VEC; j++) {
                    float val = static_cast<float>(v.val[j]);
                    local_sum_sq += val * val;
                }
            }
            for (int64_t i = tail_start + tid; i < N; i += blockSize) {
                float val = static_cast<float>(x_row[i]);
                local_sum_sq += val * val;
            }
        } else {
            for (int64_t i = tid; i < N; i += blockSize) {
                float val = static_cast<float>(x_row[i]);
                local_sum_sq += val * val;
            }
        }

        local_sum_sq = warp_reduce_sum(local_sum_sq);
        if (lane_id == 0) {
            shared_sums[warp_id] = local_sum_sq;
        }
        __syncthreads();

        if (warp_id == 0) {
            float block_sum = (lane_id < num_warps) ? shared_sums[lane_id] : 0.0f;
            block_sum = warp_reduce_sum(block_sum);
            if (lane_id == 0) {
                s_rms_inv = rsqrtf(block_sum / static_cast<float>(N) + eps);
            }
        }
        __syncthreads();

        const float rms_inv = s_rms_inv;

        // Phase 2: Fused normalize + scale
        if (in_aligned && out_aligned && w_aligned) {
            const VecT* x_v = reinterpret_cast<const VecT*>(x_row);
            const VecT* w_v = reinterpret_cast<const VecT*>(W);
            VecT* out_v     = reinterpret_cast<VecT*>(out_row);

            for (int64_t i = tid; i < n_vec; i += blockSize) {
                VecT xv = x_v[i];
                VecT wv = w_v[i];
                VecT ov;
                #pragma unroll
                for (int j = 0; j < VEC; j++) {
                    ov.val[j] = static_cast<scalar_t>(
                        static_cast<float>(xv.val[j]) * rms_inv * static_cast<float>(wv.val[j]));
                }
                out_v[i] = ov;
            }
            for (int64_t i = tail_start + tid; i < N; i += blockSize) {
                out_row[i] = static_cast<scalar_t>(
                    static_cast<float>(x_row[i]) * rms_inv * static_cast<float>(W[i]));
            }
        } else {
            for (int64_t i = tid; i < N; i += blockSize) {
                out_row[i] = static_cast<scalar_t>(
                    static_cast<float>(x_row[i]) * rms_inv * static_cast<float>(W[i]));
            }
        }
        __syncthreads();
    }
}

torch::Tensor rmsnorm_cuda(torch::Tensor x, torch::Tensor weight, double eps) {
    TORCH_CHECK(x.is_cuda() && weight.is_cuda(), "x and weight must be CUDA tensors");
    TORCH_CHECK(x.device() == weight.device(), "x and weight must be on the same CUDA device");
    TORCH_CHECK(x.is_contiguous() && weight.is_contiguous(), "x and weight must be contiguous");
    TORCH_CHECK(x.dim() == 2, "x must be 2D [M, N]");
    TORCH_CHECK(weight.dim() == 1, "weight must be 1D");
    TORCH_CHECK(weight.size(0) == x.size(1), "weight size must match x last dim");
    TORCH_CHECK(x.scalar_type() == weight.scalar_type(), "x and weight must have the same dtype");

    const c10::cuda::CUDAGuard device_guard(x.device());
    auto out = torch::empty_like(x);
    const int64_t M = x.size(0);
    const int64_t N = x.size(1);
    if (M == 0 || N == 0) {
        return out;
    }

    int threads = 256;
    if (N >= 2048) threads = 512;
    if (N >= 8192) threads = 1024;
    if (N < 512) {
        int64_t warps = ((N + 31) / 32);
        threads = static_cast<int>(std::min<int64_t>(256, std::max<int64_t>(32, warps * 32)));
    }

    const unsigned int grid = static_cast<unsigned int>(std::min<int64_t>(M, 2147483647LL));
    auto stream = c10::cuda::getCurrentCUDAStream();

    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::ScalarType::Half, at::ScalarType::BFloat16, x.scalar_type(),
        "rmsnorm_cuda", [&] {
            rmsnorm_kernel<scalar_t><<<dim3(grid), dim3(threads), 0, stream>>>(
                x.data_ptr<scalar_t>(),
                weight.data_ptr<scalar_t>(),
                out.data_ptr<scalar_t>(),
                M, N, static_cast<float>(eps));
        });

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""

_module = None


def _get_module():
    global _module
    if _module is None:
        _module = compile_cuda(CUDA_SRC, "rmsnorm_cuda")
    return _module


def kernel_fn(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Entry point called by bench.py. Must match reference.rmsnorm_ref signature."""
    assert x.is_cuda and weight.is_cuda

    orig_shape = x.shape
    orig_dtype = x.dtype
    needs_cast = orig_dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64)

    x_c = (x.to(torch.float32) if needs_cast else x).contiguous()
    w_c = weight.to(x_c.dtype).contiguous()

    if x_c.ndim == 0:
        raise ValueError("rmsnorm input must have at least 1 dimension")
    x_2d = x_c.reshape(math.prod(x_c.shape[:-1]), x_c.shape[-1])

    out = _get_module().rmsnorm_cuda(x_2d, w_c, float(eps))
    if needs_cast:
        out = out.to(orig_dtype)
    return out.reshape(orig_shape)
