"""
AutoKernel -- CUDA C++ Fused MLP (SwiGLU / GeGLU / ReLU2) kernel.

Current kernel: Shared-memory tiled fused gate_proj + up_proj + activation + mul,
followed by shared-memory tiled down_proj.
Target metric: throughput (higher is better)
Secondary: correctness must ALWAYS pass

Features:
  - Fuses gate and up projections with selectable activation (silu / gelu / relu2)
  - Coalesced shared-memory tiling for both projection stages
  - Unified FP16/BF16/FP32 template via AT_DISPATCH_FLOATING_TYPES_AND2 (fp32 math)
  - 64-bit indexing, empty-tensor guards, and CUDAGuard multi-GPU safety
  - Supports 1D/2D/3D+ inputs and arbitrary down-projection output dimensions

The agent can change anything in this file:
  - Tile sizes, warp layout, Tensor Core WMMA / MMA acceleration
  - Memory layout, vectorized loads, double buffering
  - Epilogue fusion, activation intrinsics, or PTX instructions
"""

KERNEL_TYPE = "fused_mlp"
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
#include <cmath>
#include <cstdint>

constexpr int TILE = 16;

// activation_id: 0 = silu, 1 = gelu, 2 = relu2
__device__ __forceinline__ float apply_activation(float x, int activation_id) {
    if (activation_id == 0) {
        // Overflow-safe SiLU: x * sigmoid(x)
        if (x >= 0.0f) {
            return x / (1.0f + expf(-x));
        }
        if (x < -88.0f) {
            return 0.0f;
        }
        float ex = expf(x);
        return (x * ex) / (1.0f + ex);
    }
    if (activation_id == 1) {
        // Exact GELU matching torch.nn.functional.gelu(x, approximate='none')
        return 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f));
    }
    // relu2: relu(x)^2
    float r = fmaxf(x, 0.0f);
    return r * r;
}

// Stage 1: hidden[M, N] = act(x[M, K] @ gate_w[N, K]^T) * (x[M, K] @ up_w[N, K]^T)
template <typename scalar_t>
__global__ void __launch_bounds__(256)
fused_gate_up_kernel(
    const scalar_t* __restrict__ x,
    const scalar_t* __restrict__ gate_w,
    const scalar_t* __restrict__ up_w,
    scalar_t*       __restrict__ hidden,
    int64_t M, int64_t K, int64_t N,
    int activation_id
) {
    __shared__ float sX[TILE][TILE + 1];
    __shared__ float sG[TILE][TILE + 1];
    __shared__ float sU[TILE][TILE + 1];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int64_t row_base = static_cast<int64_t>(blockIdx.x) * TILE;
    const int64_t col_base = static_cast<int64_t>(blockIdx.y) * TILE;
    const int64_t row = row_base + ty;
    const int64_t col = col_base + tx;

    float gate_val = 0.0f;
    float up_val = 0.0f;

    for (int64_t k0 = 0; k0 < K; k0 += TILE) {
        int64_t k_idx = k0 + tx;
        int64_t w_row = col_base + ty;
        sX[ty][tx] = (row < M && k_idx < K) ? static_cast<float>(x[row * K + k_idx]) : 0.0f;
        sG[ty][tx] = (w_row < N && k_idx < K) ? static_cast<float>(gate_w[w_row * K + k_idx]) : 0.0f;
        sU[ty][tx] = (w_row < N && k_idx < K) ? static_cast<float>(up_w[w_row * K + k_idx]) : 0.0f;
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < TILE; kk++) {
            float xv = sX[ty][kk];
            gate_val += xv * sG[tx][kk];
            up_val   += xv * sU[tx][kk];
        }
        __syncthreads();
    }

    if (row < M && col < N) {
        float res = apply_activation(gate_val, activation_id) * up_val;
        hidden[row * N + col] = static_cast<scalar_t>(res);
    }
}

// Stage 2: output[M, D_out] = hidden[M, N] @ down_w[D_out, N]^T
template <typename scalar_t>
__global__ void __launch_bounds__(256)
down_proj_kernel(
    const scalar_t* __restrict__ hidden,
    const scalar_t* __restrict__ down_w,
    scalar_t*       __restrict__ output,
    int64_t M, int64_t N, int64_t D_out
) {
    __shared__ float sH[TILE][TILE + 1];
    __shared__ float sW[TILE][TILE + 1];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int64_t row_base = static_cast<int64_t>(blockIdx.x) * TILE;
    const int64_t col_base = static_cast<int64_t>(blockIdx.y) * TILE;
    const int64_t row = row_base + ty;
    const int64_t col = col_base + tx;

    float acc = 0.0f;
    for (int64_t n0 = 0; n0 < N; n0 += TILE) {
        int64_t n_idx = n0 + tx;
        int64_t w_row = col_base + ty;
        sH[ty][tx] = (row < M && n_idx < N) ? static_cast<float>(hidden[row * N + n_idx]) : 0.0f;
        sW[ty][tx] = (w_row < D_out && n_idx < N) ? static_cast<float>(down_w[w_row * N + n_idx]) : 0.0f;
        __syncthreads();

        #pragma unroll
        for (int nn = 0; nn < TILE; nn++) {
            acc += sH[ty][nn] * sW[tx][nn];
        }
        __syncthreads();
    }

    if (row < M && col < D_out) {
        output[row * D_out + col] = static_cast<scalar_t>(acc);
    }
}

torch::Tensor fused_mlp_cuda(
    torch::Tensor x,
    torch::Tensor gate_w,
    torch::Tensor up_w,
    torch::Tensor down_w,
    int64_t activation_id
) {
    TORCH_CHECK(x.is_cuda() && gate_w.is_cuda() && up_w.is_cuda() && down_w.is_cuda(),
                "All inputs must be CUDA tensors");
    TORCH_CHECK(x.device() == gate_w.device() && x.device() == up_w.device() &&
                x.device() == down_w.device(),
                "All inputs must be on the same CUDA device");
    TORCH_CHECK(x.is_contiguous() && gate_w.is_contiguous() &&
                up_w.is_contiguous() && down_w.is_contiguous(),
                "All inputs must be contiguous");
    TORCH_CHECK(x.dim() == 2 && gate_w.dim() == 2 && up_w.dim() == 2 && down_w.dim() == 2,
                "Inputs must be 2D matrices");
    TORCH_CHECK(activation_id >= 0 && activation_id <= 2,
                "activation_id must be 0 (silu), 1 (gelu), or 2 (relu2)");

    const int64_t M = x.size(0);
    const int64_t K = x.size(1);
    const int64_t N = gate_w.size(0);
    const int64_t D_out = down_w.size(0);

    TORCH_CHECK(gate_w.size(1) == K && up_w.size(0) == N && up_w.size(1) == K && down_w.size(1) == N,
                "Weight shapes must match [hidden, dim], [hidden, dim], [out_dim, hidden]");
    TORCH_CHECK(x.scalar_type() == gate_w.scalar_type() &&
                x.scalar_type() == up_w.scalar_type() &&
                x.scalar_type() == down_w.scalar_type(),
                "All inputs must have the same dtype");

    const c10::cuda::CUDAGuard device_guard(x.device());

    if (M == 0 || D_out == 0) {
        return torch::empty({M, D_out}, x.options());
    }
    if (K == 0 || N == 0) {
        return torch::zeros({M, D_out}, x.options());
    }

    auto hidden = torch::empty({M, N}, x.options());
    auto output = torch::empty({M, D_out}, x.options());
    auto stream = c10::cuda::getCurrentCUDAStream();

    dim3 block(TILE, TILE);
    dim3 grid1(
        static_cast<unsigned int>((M + TILE - 1) / TILE),
        static_cast<unsigned int>((N + TILE - 1) / TILE));
    dim3 grid2(
        static_cast<unsigned int>((M + TILE - 1) / TILE),
        static_cast<unsigned int>((D_out + TILE - 1) / TILE));

    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::ScalarType::Half, at::ScalarType::BFloat16, x.scalar_type(),
        "fused_mlp_cuda", [&] {
            fused_gate_up_kernel<scalar_t><<<grid1, block, 0, stream>>>(
                x.data_ptr<scalar_t>(),
                gate_w.data_ptr<scalar_t>(),
                up_w.data_ptr<scalar_t>(),
                hidden.data_ptr<scalar_t>(),
                M, K, N, static_cast<int>(activation_id));
            C10_CUDA_KERNEL_LAUNCH_CHECK();

            down_proj_kernel<scalar_t><<<grid2, block, 0, stream>>>(
                hidden.data_ptr<scalar_t>(),
                down_w.data_ptr<scalar_t>(),
                output.data_ptr<scalar_t>(),
                M, N, D_out);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        });

    return output;
}
"""

_ACTIVATION_IDS = {"silu": 0, "gelu": 1, "relu2": 2}
_module = None


def _get_module():
    global _module
    if _module is None:
        _module = compile_cuda(CUDA_SRC, "fused_mlp_cuda")
    return _module


def kernel_fn(
    x: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    activation: str = "silu",
) -> torch.Tensor:
    """Entry point called by bench.py. Must match reference.fused_mlp_ref signature."""
    assert x.is_cuda and w_gate.is_cuda and w_up.is_cuda and w_down.is_cuda

    if activation not in _ACTIVATION_IDS:
        raise ValueError(
            f"Unsupported activation {activation!r}; expected one of {tuple(_ACTIVATION_IDS)}"
        )
    if x.ndim == 0:
        raise ValueError("fused_mlp input x must have at least 1 dimension")

    orig_shape = x.shape
    orig_dtype = x.dtype
    needs_cast = orig_dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64)

    x_c = (x.to(torch.float32) if needs_cast else x).contiguous()
    x_2d = x_c.reshape(math.prod(x_c.shape[:-1]), x_c.shape[-1])
    wg_c = (w_gate.to(torch.float32) if needs_cast else w_gate).contiguous()
    wu_c = (w_up.to(torch.float32) if needs_cast else w_up).contiguous()
    wd_c = (w_down.to(torch.float32) if needs_cast else w_down).contiguous()

    out = _get_module().fused_mlp_cuda(x_2d, wg_c, wu_c, wd_c, _ACTIVATION_IDS[activation])
    if needs_cast:
        out = out.to(orig_dtype)
    return out.reshape(*orig_shape[:-1], w_down.shape[0])
