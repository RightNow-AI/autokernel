"""
AutoKernel -- CUDA C++ Cross Entropy Loss kernel.

Current kernel: Fused log-sum-exp + NLL in a single kernel launch.
Target metric: throughput (higher is better)
Secondary: correctness must ALWAYS pass

Features:
  - Online log-sum-exp avoids materializing full softmax
  - Warp-level max and sum reductions via __shfl_down_sync
  - Block-level cooperative reduction via shared memory
  - Unified FP16/BF16/FP32 template via AT_DISPATCH_FLOATING_TYPES_AND2 (fp32 math)
  - Supports ignore_index, explicit out-of-range target validation, and 64-bit indexing
  - Grid-stride loop for arbitrary batch sizes

The agent can change anything in this file:
  - Block sizes, vectorization width, online single-pass log-sum-exp
  - Reduction strategy, shared memory layout
  - Any CUDA intrinsic or PTX instruction
"""

KERNEL_TYPE = "cross_entropy"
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
#include <cmath>
#include <cstdint>
#include <limits>

constexpr int BLOCK_SIZE = 256;

__device__ __forceinline__ float warp_reduce_max(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_down_sync(0xffffffff, val, offset));
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

// Each block handles rows via grid-stride loop.
// stats[0]: invalid target flag (nonzero if any target != ignore_index is out of [0, vocab))
// stats[1]: valid target count (targets != ignore_index)
template <typename scalar_t>
__global__ void __launch_bounds__(BLOCK_SIZE)
cross_entropy_kernel(
    const scalar_t* __restrict__ logits,    // [batch, vocab]
    const int64_t*  __restrict__ targets,   // [batch]
    float*          __restrict__ losses,    // [batch]
    unsigned long long* __restrict__ stats, // [2]
    int64_t batch, int64_t vocab, int64_t ignore_index
) {
    const int tid = threadIdx.x;
    const int warp_id = tid / 32;
    const int lane_id = tid % 32;
    constexpr int num_warps = BLOCK_SIZE / 32;

    __shared__ float smem[32];

    for (int64_t b = blockIdx.x; b < batch; b += gridDim.x) {
        const int64_t target = targets[b];
        if (target == ignore_index) {
            if (tid == 0) losses[b] = 0.0f;
            continue;
        }
        if (target < 0 || target >= vocab) {
            if (tid == 0) {
                atomicExch(&stats[0], 1ULL);
                losses[b] = 0.0f;
            }
            continue;
        }

        const scalar_t* row = logits + b * vocab;

        // Phase 1: Find row max
        float local_max = -INFINITY;
        for (int64_t v = tid; v < vocab; v += BLOCK_SIZE) {
            local_max = fmaxf(local_max, static_cast<float>(row[v]));
        }
        local_max = warp_reduce_max(local_max);
        if (lane_id == 0) smem[warp_id] = local_max;
        __syncthreads();

        if (warp_id == 0) {
            float val = (lane_id < num_warps) ? smem[lane_id] : -INFINITY;
            val = warp_reduce_max(val);
            if (lane_id == 0) smem[0] = val;
        }
        __syncthreads();
        const float row_max = smem[0];

        // Phase 2: Sum of exp(logits - max)
        float local_sum = 0.0f;
        for (int64_t v = tid; v < vocab; v += BLOCK_SIZE) {
            local_sum += __expf(static_cast<float>(row[v]) - row_max);
        }
        local_sum = warp_reduce_sum(local_sum);
        if (lane_id == 0) smem[warp_id] = local_sum;
        __syncthreads();

        if (warp_id == 0) {
            float val = (lane_id < num_warps) ? smem[lane_id] : 0.0f;
            val = warp_reduce_sum(val);
            if (lane_id == 0) smem[0] = val;
        }
        __syncthreads();
        const float row_sum = smem[0];

        // Phase 3: NLL = -logits[target] + max + log(sum)
        if (tid == 0) {
            float target_logit = static_cast<float>(row[target]);
            losses[b] = -target_logit + row_max + logf(row_sum);
            atomicAdd(&stats[1], 1ULL);
        }
        __syncthreads();
    }
}

torch::Tensor cross_entropy_cuda(
    torch::Tensor logits, torch::Tensor targets, int64_t ignore_index
) {
    TORCH_CHECK(logits.is_cuda() && targets.is_cuda(), "logits and targets must be CUDA tensors");
    TORCH_CHECK(logits.device() == targets.device(), "logits and targets must be on the same CUDA device");
    TORCH_CHECK(logits.is_contiguous() && targets.is_contiguous(), "logits and targets must be contiguous");
    TORCH_CHECK(logits.dim() == 2, "logits must be 2D [batch, vocab]");
    TORCH_CHECK(targets.dim() == 1, "targets must be 1D [batch]");
    TORCH_CHECK(targets.size(0) == logits.size(0), "targets length must match logits batch size");
    TORCH_CHECK(targets.scalar_type() == torch::kInt64, "targets must have dtype int64 (torch.long)");

    const c10::cuda::CUDAGuard device_guard(logits.device());
    const int64_t batch = logits.size(0);
    const int64_t vocab = logits.size(1);
    auto f32_opts = logits.options().dtype(torch::kFloat32);

    if (batch == 0) {
        return torch::full({}, std::numeric_limits<float>::quiet_NaN(), f32_opts);
    }

    auto losses = torch::empty({batch}, f32_opts);
    auto stats = torch::zeros({2}, logits.options().dtype(torch::kInt64));
    const unsigned int grid = static_cast<unsigned int>(std::min<int64_t>(batch, 2147483647LL));
    auto stream = c10::cuda::getCurrentCUDAStream();

    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::ScalarType::Half, at::ScalarType::BFloat16, logits.scalar_type(),
        "cross_entropy_cuda", [&] {
            cross_entropy_kernel<scalar_t><<<dim3(grid), dim3(BLOCK_SIZE), 0, stream>>>(
                logits.data_ptr<scalar_t>(),
                targets.data_ptr<int64_t>(),
                losses.data_ptr<float>(),
                reinterpret_cast<unsigned long long*>(stats.data_ptr<int64_t>()),
                batch, vocab, ignore_index);
        });

    C10_CUDA_KERNEL_LAUNCH_CHECK();

    auto stats_cpu = stats.cpu();
    const int64_t invalid_flag = stats_cpu[0].item<int64_t>();
    const int64_t valid_count = stats_cpu[1].item<int64_t>();

    TORCH_CHECK_INDEX(
        invalid_flag == 0,
        "Target index out of bounds for cross_entropy (expected [0, ", vocab,
        ") or ignore_index=", ignore_index, ")");

    if (valid_count == 0) {
        return torch::full({}, std::numeric_limits<float>::quiet_NaN(), f32_opts);
    }
    return losses.sum() / static_cast<float>(valid_count);
}
"""

_module = None


def _get_module():
    global _module
    if _module is None:
        _module = compile_cuda(CUDA_SRC, "cross_entropy_cuda")
    return _module


def kernel_fn(
    logits: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Entry point called by bench.py. Must match reference.cross_entropy_ref signature."""
    assert logits.is_cuda and targets.is_cuda
    if logits.ndim < 2:
        raise ValueError(f"logits must have at least 2 dimensions, got {logits.ndim}")

    logits_2d = logits.reshape(math.prod(logits.shape[:-1]), logits.shape[-1]).contiguous()
    targets_1d = targets.reshape(targets.numel()).contiguous()
    if logits_2d.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        logits_2d = logits_2d.to(torch.float32)

    loss = _get_module().cross_entropy_cuda(logits_2d, targets_1d, int(ignore_index))
    return loss.to(torch.float32)
