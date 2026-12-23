"""
AutoKernel -- CUDA C++ Reduce (sum along dim) kernel.

Current kernel: Hierarchical reduction with warp shuffle + shared memory.
Target metric: throughput (higher is better)
Secondary: correctness must ALWAYS pass

Features:
  - __shfl_down_sync cascade (5 steps) for intra-warp reduction in fp32
  - Shared memory for inter-warp reduction within a block
  - Unified FP16/BF16/FP32 template via AT_DISPATCH_FLOATING_TYPES_AND2
  - Grid-stride row loop with 64-bit indexing and CUDAGuard multi-GPU safety
  - Full support for 0-D scalars, non-contiguous slices, empty dims, and keepdim

The agent can change anything in this file:
  - Block sizes, multi-block split-K reduction for very long rows
  - Vectorized loads, warp/block reduction topology
  - Any CUDA intrinsic or PTX instruction
"""

KERNEL_TYPE = "reduce"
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

constexpr int BLOCK_SIZE = 256;

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

template <typename scalar_t>
__global__ void __launch_bounds__(BLOCK_SIZE)
reduce_sum_kernel(
    const scalar_t* __restrict__ input,  // [M, N]
    scalar_t*       __restrict__ output, // [M]
    int64_t M, int64_t N
) {
    const int tid = threadIdx.x;
    const int warp_id = tid / 32;
    const int lane_id = tid % 32;
    constexpr int num_warps = BLOCK_SIZE / 32;

    __shared__ float smem[32];

    for (int64_t row = blockIdx.x; row < M; row += gridDim.x) {
        const scalar_t* row_ptr = input + row * N;

        float local_sum = 0.0f;
        for (int64_t i = tid; i < N; i += BLOCK_SIZE) {
            local_sum += static_cast<float>(row_ptr[i]);
        }

        local_sum = warp_reduce_sum(local_sum);
        if (lane_id == 0) {
            smem[warp_id] = local_sum;
        }
        __syncthreads();

        if (warp_id == 0) {
            float val = (lane_id < num_warps) ? smem[lane_id] : 0.0f;
            val = warp_reduce_sum(val);
            if (lane_id == 0) {
                output[row] = static_cast<scalar_t>(val);
            }
        }
        __syncthreads();
    }
}

torch::Tensor reduce_sum_cuda(torch::Tensor input) {
    TORCH_CHECK(input.is_cuda(), "input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "input must be contiguous");
    TORCH_CHECK(input.dim() == 2, "input must be 2D [M, N]");

    const c10::cuda::CUDAGuard device_guard(input.device());
    const int64_t M = input.size(0);
    const int64_t N = input.size(1);

    if (M == 0) {
        return torch::empty({0}, input.options());
    }
    if (N == 0) {
        return torch::zeros({M}, input.options());
    }

    auto output = torch::empty({M}, input.options());
    const unsigned int grid = static_cast<unsigned int>(std::min<int64_t>(M, 2147483647LL));
    auto stream = c10::cuda::getCurrentCUDAStream();

    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::ScalarType::Half, at::ScalarType::BFloat16, input.scalar_type(),
        "reduce_sum_cuda", [&] {
            reduce_sum_kernel<scalar_t><<<dim3(grid), dim3(BLOCK_SIZE), 0, stream>>>(
                input.data_ptr<scalar_t>(),
                output.data_ptr<scalar_t>(),
                M, N);
        });

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
"""

_module = None


def _get_module():
    global _module
    if _module is None:
        _module = compile_cuda(CUDA_SRC, "reduce_sum_cuda")
    return _module


def kernel_fn(x: torch.Tensor, dim: int = -1, keepdim: bool = False) -> torch.Tensor:
    """Entry point called by bench.py. Must match reference.reduce_sum_ref signature."""
    assert x.is_cuda

    if x.ndim == 0:
        if dim not in (0, -1):
            raise IndexError(
                f"Dimension out of range (expected to be in range of [-1, 0], but got {dim})"
            )
        return x.clone()

    if dim < 0:
        dim = x.ndim + dim
    if not (0 <= dim < x.ndim):
        raise IndexError(f"Dimension out of range (expected [0, {x.ndim}), got {dim})")

    orig_shape = list(x.shape)
    if keepdim:
        out_shape = list(orig_shape)
        out_shape[dim] = 1
    else:
        out_shape = [s for i, s in enumerate(orig_shape) if i != dim]

    if dim != x.ndim - 1:
        x_last = x.movedim(dim, -1)
    else:
        x_last = x

    orig_dtype = x.dtype
    needs_cast = orig_dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
    x_c = (x_last.to(torch.float32) if needs_cast else x_last).contiguous()

    red_dim = x_c.shape[-1]
    x_2d = x_c.reshape(math.prod(x_c.shape[:-1]), red_dim)

    out = _get_module().reduce_sum_cuda(x_2d)
    if needs_cast:
        out = out.to(orig_dtype)
    return out.reshape(out_shape)
