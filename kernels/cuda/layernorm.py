"""
AutoKernel -- CUDA C++ Layer Normalization kernel.

Current kernel: LayerNorm with Welford's online algorithm and warp shuffle reductions.
Target metric: throughput (higher is better)
Secondary: correctness must ALWAYS pass

Features:
  - Welford's online algorithm for numerically stable single-pass mean/variance in fp32
  - Warp shuffle (__shfl_down_sync) reductions for partial statistics merging
  - Block-level cooperative reduction via shared memory across warps
  - Alignment-checked 128-bit vectorized loads/stores with automatic scalar fallback
  - Fused scale+bias epilogue with rsqrtf fast inverse square root and runtime eps
  - Unified FP16/BF16/FP32 template via AT_DISPATCH_FLOATING_TYPES_AND2
  - One block per row with grid-stride loop and 64-bit indexing

The agent can change anything in this file:
  - Block sizes, warp counts, vectorization width
  - Reduction strategy, shared memory layout
  - Precision handling, epilogue fusion
  - Any CUDA intrinsic or PTX instruction
"""

KERNEL_TYPE = "layernorm"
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

constexpr int MAX_WARPS = 32;

template <typename T, int N>
struct alignas(sizeof(T) * N) Vec {
    T val[N];
};

struct WelfordState {
    float mean;
    float m2;
    float count;
};

__device__ __forceinline__ WelfordState welford_merge(WelfordState a, WelfordState b) {
    float count = a.count + b.count;
    if (count == 0.0f) return {0.0f, 0.0f, 0.0f};
    float delta = b.mean - a.mean;
    return {
        a.mean + delta * (b.count / count),
        a.m2 + b.m2 + delta * delta * a.count * b.count / count,
        count
    };
}

__device__ __forceinline__ WelfordState welford_update(WelfordState state, float val) {
    state.count += 1.0f;
    float delta = val - state.mean;
    state.mean += delta / state.count;
    state.m2 += delta * (val - state.mean);
    return state;
}

__device__ __forceinline__ WelfordState welford_warp_reduce(WelfordState state) {
    #pragma unroll
    for (int offset = 16; offset >= 1; offset >>= 1) {
        WelfordState other;
        other.mean  = __shfl_down_sync(0xffffffff, state.mean,  offset);
        other.m2    = __shfl_down_sync(0xffffffff, state.m2,    offset);
        other.count = __shfl_down_sync(0xffffffff, state.count, offset);
        state = welford_merge(state, other);
    }
    return state;
}

__device__ __forceinline__ WelfordState welford_block_reduce(
    WelfordState state,
    float* __restrict__ smem_mean,
    float* __restrict__ smem_m2,
    float* __restrict__ smem_count,
    int warp_id, int lane_id, int num_warps
) {
    state = welford_warp_reduce(state);
    if (lane_id == 0) {
        smem_mean[warp_id]  = state.mean;
        smem_m2[warp_id]    = state.m2;
        smem_count[warp_id] = state.count;
    }
    __syncthreads();

    if (warp_id == 0) {
        state = (lane_id < num_warps)
            ? WelfordState{smem_mean[lane_id], smem_m2[lane_id], smem_count[lane_id]}
            : WelfordState{0.0f, 0.0f, 0.0f};
        state = welford_warp_reduce(state);
    }
    return state;
}

template <typename scalar_t>
__global__ void __launch_bounds__(1024)
layernorm_kernel(
    const scalar_t* __restrict__ X,
    const scalar_t* __restrict__ W,
    const scalar_t* __restrict__ B,
    scalar_t*       __restrict__ Y,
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
    const bool wb_aligned =
        ((reinterpret_cast<uintptr_t>(W) % alignof(VecT)) == 0) &&
        ((reinterpret_cast<uintptr_t>(B) % alignof(VecT)) == 0);

    __shared__ float smem_mean[MAX_WARPS];
    __shared__ float smem_m2[MAX_WARPS];
    __shared__ float smem_count[MAX_WARPS];
    __shared__ float s_mean;
    __shared__ float s_inv_std;

    for (int64_t row = blockIdx.x; row < M; row += gridDim.x) {
        const scalar_t* row_in = X + row * N;
        scalar_t* row_out = Y + row * N;

        const bool in_aligned = (reinterpret_cast<uintptr_t>(row_in) % alignof(VecT)) == 0;
        const bool out_aligned = (reinterpret_cast<uintptr_t>(row_out) % alignof(VecT)) == 0;

        // ---- Phase 1: Welford accumulation over the row ----
        WelfordState local_state{0.0f, 0.0f, 0.0f};
        if (in_aligned) {
            const VecT* in_v = reinterpret_cast<const VecT*>(row_in);
            for (int64_t i = tid; i < n_vec; i += blockSize) {
                VecT v = in_v[i];
                #pragma unroll
                for (int j = 0; j < VEC; j++) {
                    local_state = welford_update(local_state, static_cast<float>(v.val[j]));
                }
            }
            for (int64_t i = tail_start + tid; i < N; i += blockSize) {
                local_state = welford_update(local_state, static_cast<float>(row_in[i]));
            }
        } else {
            for (int64_t i = tid; i < N; i += blockSize) {
                local_state = welford_update(local_state, static_cast<float>(row_in[i]));
            }
        }

        // ---- Phase 2: Block-level reduction ----
        local_state = welford_block_reduce(
            local_state, smem_mean, smem_m2, smem_count, warp_id, lane_id, num_warps);
        if (tid == 0) {
            s_mean = local_state.mean;
            s_inv_std = rsqrtf(local_state.m2 / static_cast<float>(N) + eps);
        }
        __syncthreads();

        const float row_mean = s_mean;
        const float row_inv_std = s_inv_std;

        // ---- Phase 3: Normalize with fused scale + bias ----
        if (in_aligned && out_aligned && wb_aligned) {
            const VecT* in_v = reinterpret_cast<const VecT*>(row_in);
            const VecT* w_v  = reinterpret_cast<const VecT*>(W);
            const VecT* b_v  = reinterpret_cast<const VecT*>(B);
            VecT* out_v      = reinterpret_cast<VecT*>(row_out);

            for (int64_t i = tid; i < n_vec; i += blockSize) {
                VecT xv = in_v[i];
                VecT wv = w_v[i];
                VecT bv = b_v[i];
                VecT ov;
                #pragma unroll
                for (int j = 0; j < VEC; j++) {
                    float norm = (static_cast<float>(xv.val[j]) - row_mean) * row_inv_std;
                    ov.val[j] = static_cast<scalar_t>(
                        norm * static_cast<float>(wv.val[j]) + static_cast<float>(bv.val[j]));
                }
                out_v[i] = ov;
            }
            for (int64_t i = tail_start + tid; i < N; i += blockSize) {
                float norm = (static_cast<float>(row_in[i]) - row_mean) * row_inv_std;
                row_out[i] = static_cast<scalar_t>(
                    norm * static_cast<float>(W[i]) + static_cast<float>(B[i]));
            }
        } else {
            for (int64_t i = tid; i < N; i += blockSize) {
                float norm = (static_cast<float>(row_in[i]) - row_mean) * row_inv_std;
                row_out[i] = static_cast<scalar_t>(
                    norm * static_cast<float>(W[i]) + static_cast<float>(B[i]));
            }
        }
        __syncthreads();
    }
}

torch::Tensor layernorm_cuda(
    torch::Tensor x, torch::Tensor weight, torch::Tensor bias, double eps
) {
    TORCH_CHECK(x.is_cuda() && weight.is_cuda() && bias.is_cuda(),
                "x, weight, and bias must be CUDA tensors");
    TORCH_CHECK(x.device() == weight.device() && x.device() == bias.device(),
                "x, weight, and bias must be on the same CUDA device");
    TORCH_CHECK(x.is_contiguous() && weight.is_contiguous() && bias.is_contiguous(),
                "x, weight, and bias must be contiguous");
    TORCH_CHECK(x.dim() == 2, "x must be 2D [batch, dim]");
    TORCH_CHECK(weight.dim() == 1, "weight must be 1D");
    TORCH_CHECK(bias.dim() == 1, "bias must be 1D");
    TORCH_CHECK(weight.size(0) == x.size(1), "weight size must match x last dim");
    TORCH_CHECK(bias.size(0) == x.size(1), "bias size must match x last dim");
    TORCH_CHECK(x.scalar_type() == weight.scalar_type() && x.scalar_type() == bias.scalar_type(),
                "x, weight, and bias must have the same dtype");

    const c10::cuda::CUDAGuard device_guard(x.device());
    auto y = torch::empty_like(x);
    const int64_t batch = x.size(0);
    const int64_t dim = x.size(1);
    if (batch == 0 || dim == 0) {
        return y;
    }

    int threads = 256;
    if (dim >= 2048) threads = 512;
    if (dim >= 8192) threads = 1024;

    const unsigned int grid = static_cast<unsigned int>(std::min<int64_t>(batch, 2147483647LL));
    auto stream = c10::cuda::getCurrentCUDAStream();

    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::ScalarType::Half, at::ScalarType::BFloat16, x.scalar_type(),
        "layernorm_cuda", [&] {
            layernorm_kernel<scalar_t><<<dim3(grid), dim3(threads), 0, stream>>>(
                x.data_ptr<scalar_t>(),
                weight.data_ptr<scalar_t>(),
                bias.data_ptr<scalar_t>(),
                y.data_ptr<scalar_t>(),
                batch, dim, static_cast<float>(eps));
        });

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}
"""

_module = None


def _get_module():
    global _module
    if _module is None:
        _module = compile_cuda(CUDA_SRC, "layernorm_cuda")
    return _module


def kernel_fn(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Entry point called by bench.py. Must match reference.layernorm_ref signature."""
    assert x.is_cuda and weight.is_cuda and bias.is_cuda

    orig_shape = x.shape
    orig_dtype = x.dtype
    needs_cast = orig_dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64)

    x_c = (x.to(torch.float32) if needs_cast else x).contiguous()
    w_c = weight.to(x_c.dtype).contiguous()
    b_c = bias.to(x_c.dtype).contiguous()

    if x_c.ndim == 0:
        raise ValueError("layernorm input must have at least 1 dimension")
    x_2d = x_c.reshape(math.prod(x_c.shape[:-1]), x_c.shape[-1])

    y = _get_module().layernorm_cuda(x_2d, w_c, b_c, float(eps))
    if needs_cast:
        y = y.to(orig_dtype)
    return y.reshape(orig_shape)
