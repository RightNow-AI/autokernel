"""
AutoKernel -- CUDA C++ Flash Attention kernel.

Current kernel: Tiled online softmax with dynamic SRAM Q/K/V blocking.
Target metric: throughput (higher is better)
Secondary: correctness must ALWAYS pass

Features:
  - Block-wise online softmax with running max and sum statistics in fp32
  - Dynamic shared memory (>48KB via cudaFuncSetAttribute) with tile-size fallback
  - Causal and non-causal attention with early KV-tile termination
  - Unified FP16/BF16/FP32 template via AT_DISPATCH_FLOATING_TYPES_AND2
  - 1D flattened grid.x launch (avoids grid.y 65535 limit) & 64-bit indexing
  - __launch_bounds__ for register pressure control

The agent can change anything in this file:
  - Tile sizes (Br, Bc), warp layout, shared memory staging
  - Tensor Core WMMA / MMA acceleration for Q@K^T and P@V
  - Memory layout, swizzling, asynchronous copy (cp.async / TMA)
  - Any CUDA intrinsic or PTX instruction
"""

KERNEL_TYPE = "flash_attention"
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

template <typename scalar_t>
__global__ void __launch_bounds__(256)
flash_attention_kernel(
    const scalar_t* __restrict__ Q,  // [B, H, N_q, D]
    const scalar_t* __restrict__ K,  // [B, H, N_k, D]
    const scalar_t* __restrict__ V,  // [B, H, N_k, D]
    scalar_t* __restrict__ O,        // [B, H, N_q, D]
    int64_t BH, int64_t N_q, int64_t N_k, int64_t D,
    int Br, int Bc,
    float sm_scale,
    bool causal
) {
    extern __shared__ float smem[];
    float* smem_Q    = smem;                           // [Br, D]
    float* smem_V    = smem_Q + Br * D;                // [Bc, D]
    float* smem_O    = smem_V + Bc * D;                // [Br, D]
    float* smem_S    = smem_O + Br * D;                // [Br, Bc]
    float* row_max   = smem_S + Br * Bc;               // [Br]
    float* row_sum   = row_max + Br;                   // [Br]
    float* row_alpha = row_sum + Br;                   // [Br]

    const int tid = threadIdx.x;
    const int64_t num_q_tiles = (N_q + Br - 1) / Br;
    const int64_t total_tiles = BH * num_q_tiles;

    for (int64_t block_idx = blockIdx.x; block_idx < total_tiles; block_idx += gridDim.x) {
        const int64_t bh = block_idx / num_q_tiles;
        const int64_t tile_q = block_idx % num_q_tiles;

        const scalar_t* Q_bh = Q + bh * N_q * D;
        const scalar_t* K_bh = K + bh * N_k * D;
        const scalar_t* V_bh = V + bh * N_k * D;
        scalar_t*       O_bh = O + bh * N_q * D;

        const int64_t q_start = tile_q * Br;
        const int64_t q_end = (q_start + Br < N_q) ? (q_start + Br) : N_q;
        const int q_len = static_cast<int>(q_end - q_start);

        if (tid < Br) {
            row_max[tid] = -INFINITY;
            row_sum[tid] = 0.0f;
            row_alpha[tid] = -1.0f;
        }
        for (int idx = tid; idx < q_len * D; idx += blockDim.x) {
            int qi = idx / static_cast<int>(D);
            int d  = idx % static_cast<int>(D);
            smem_Q[idx] = static_cast<float>(Q_bh[(q_start + qi) * D + d]);
            smem_O[idx] = 0.0f;
        }
        __syncthreads();

        int64_t max_k = N_k;
        if (causal) {
            int64_t causal_end = q_end;  // keys > q_end - 1 are masked for every row in tile
            if (causal_end < max_k) max_k = causal_end;
        }
        const int64_t num_kv_tiles = (max_k + Bc - 1) / Bc;

        for (int64_t tile_kv = 0; tile_kv < num_kv_tiles; tile_kv++) {
            const int64_t kv_start = tile_kv * Bc;
            const int64_t kv_end = (kv_start + Bc < max_k) ? (kv_start + Bc) : max_k;
            const int kv_len = static_cast<int>(kv_end - kv_start);

            // Cooperative load of V tile
            for (int idx = tid; idx < kv_len * D; idx += blockDim.x) {
                int ki = idx / static_cast<int>(D);
                int d  = idx % static_cast<int>(D);
                smem_V[idx] = static_cast<float>(V_bh[(kv_start + ki) * D + d]);
            }
            __syncthreads();

            // Compute S = Q @ K^T * sm_scale
            for (int idx = tid; idx < q_len * kv_len; idx += blockDim.x) {
                int qi = idx / kv_len;
                int ki = idx % kv_len;
                int64_t global_q = q_start + qi;
                int64_t global_k = kv_start + ki;

                float score = -INFINITY;
                if (!causal || global_q >= global_k) {
                    const float* q_ptr = smem_Q + qi * D;
                    const scalar_t* k_ptr = K_bh + global_k * D;
                    float dot = 0.0f;
                    for (int64_t d = 0; d < D; d++) {
                        dot += q_ptr[d] * static_cast<float>(k_ptr[d]);
                    }
                    score = dot * sm_scale;
                }
                smem_S[qi * Bc + ki] = score;
            }
            __syncthreads();

            // Online softmax statistics per query row
            if (tid < q_len) {
                int qi = tid;
                float* s_row = smem_S + qi * Bc;
                float tile_max = -INFINITY;
                for (int ki = 0; ki < kv_len; ki++) {
                    tile_max = fmaxf(tile_max, s_row[ki]);
                }

                if (tile_max == -INFINITY) {
                    row_alpha[qi] = -1.0f;
                } else {
                    float prev_max = row_max[qi];
                    float new_max = fmaxf(prev_max, tile_max);
                    float alpha = (prev_max == -INFINITY) ? 0.0f : expf(prev_max - new_max);

                    float tile_sum = 0.0f;
                    for (int ki = 0; ki < kv_len; ki++) {
                        float s = s_row[ki];
                        float p = (s == -INFINITY) ? 0.0f : expf(s - new_max);
                        s_row[ki] = p;
                        tile_sum += p;
                    }
                    row_sum[qi] = row_sum[qi] * alpha + tile_sum;
                    row_max[qi] = new_max;
                    row_alpha[qi] = alpha;
                }
            }
            __syncthreads();

            // Parallel O = O * alpha + P @ V across all threads
            for (int idx = tid; idx < q_len * D; idx += blockDim.x) {
                int qi = idx / static_cast<int>(D);
                int d  = idx % static_cast<int>(D);
                float alpha = row_alpha[qi];
                if (alpha < 0.0f) continue;

                float acc = smem_O[idx] * alpha;
                const float* s_row = smem_S + qi * Bc;
                for (int ki = 0; ki < kv_len; ki++) {
                    acc += s_row[ki] * smem_V[ki * D + d];
                }
                smem_O[idx] = acc;
            }
            __syncthreads();
        }

        // Final normalization and writeback
        for (int idx = tid; idx < q_len * D; idx += blockDim.x) {
            int qi = idx / static_cast<int>(D);
            int d  = idx % static_cast<int>(D);
            float denom = row_sum[qi];
            float val = (denom > 0.0f) ? (smem_O[idx] / denom) : NAN;
            O_bh[(q_start + qi) * D + d] = static_cast<scalar_t>(val);
        }
        __syncthreads();
    }
}

static size_t compute_smem_bytes(int Br, int Bc, int64_t D) {
    return (static_cast<size_t>(2 * Br + Bc) * static_cast<size_t>(D) +
            static_cast<size_t>(Br) * static_cast<size_t>(Bc) +
            static_cast<size_t>(3 * Br)) * sizeof(float);
}

template <typename KernelFn>
static void select_tile_and_configure_smem(
    KernelFn kernel_ptr, int device_index, int64_t D,
    int& out_Br, int& out_Bc, size_t& out_smem
) {
    constexpr int DEFAULT_SMEM_LIMIT = 49152;
    int max_optin_smem = DEFAULT_SMEM_LIMIT;
    cudaError_t attr_err = cudaDeviceGetAttribute(
        &max_optin_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, device_index);
    if (attr_err != cudaSuccess || max_optin_smem < DEFAULT_SMEM_LIMIT) {
        if (attr_err != cudaSuccess) cudaGetLastError();
        max_optin_smem = DEFAULT_SMEM_LIMIT;
    }

    static constexpr int kTileCandidates[][2] = {
        {32, 32}, {16, 32}, {16, 16}, {8, 16}, {8, 8},
        {4, 8}, {4, 4}, {1, 16}, {1, 8}, {1, 1}
    };

    for (const auto& cand : kTileCandidates) {
        int br = cand[0];
        int bc = cand[1];
        size_t smem = compute_smem_bytes(br, bc, D);
        if (smem > static_cast<size_t>(max_optin_smem)) {
            continue;
        }
        if (smem > static_cast<size_t>(DEFAULT_SMEM_LIMIT)) {
            cudaError_t set_err = cudaFuncSetAttribute(
                kernel_ptr,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(smem));
            if (set_err != cudaSuccess) {
                cudaGetLastError();
                continue;  // Fall back to a smaller tile within 48KB
            }
        }
        out_Br = br;
        out_Bc = bc;
        out_smem = smem;
        return;
    }
    TORCH_CHECK(
        false,
        "head_dim=", D, " requires more dynamic shared memory than device max (",
        max_optin_smem, " bytes)");
}

torch::Tensor flash_attention_cuda(
    torch::Tensor Q, torch::Tensor K, torch::Tensor V, double sm_scale, bool causal
) {
    TORCH_CHECK(Q.is_cuda() && K.is_cuda() && V.is_cuda(), "Q, K, V must be CUDA tensors");
    TORCH_CHECK(Q.device() == K.device() && Q.device() == V.device(),
                "Q, K, V must be on the same CUDA device");
    TORCH_CHECK(Q.dim() == 4 && K.dim() == 4 && V.dim() == 4, "Q, K, V must be 4D [B, H, N, D]");
    TORCH_CHECK(Q.size(0) == K.size(0) && Q.size(0) == V.size(0), "Batch size mismatch");
    TORCH_CHECK(Q.size(1) == K.size(1) && Q.size(1) == V.size(1), "Head count mismatch");
    TORCH_CHECK(K.size(2) == V.size(2), "K and V sequence lengths must match");
    TORCH_CHECK(Q.size(3) == K.size(3) && Q.size(3) == V.size(3), "head_dim mismatch");
    TORCH_CHECK(Q.scalar_type() == K.scalar_type() && Q.scalar_type() == V.scalar_type(),
                "Q, K, V must have the same dtype");
    TORCH_CHECK(Q.is_contiguous() && K.is_contiguous() && V.is_contiguous(),
                "Q, K, V must be contiguous");

    const c10::cuda::CUDAGuard device_guard(Q.device());

    const int64_t B = Q.size(0);
    const int64_t H = Q.size(1);
    const int64_t N_q = Q.size(2);
    const int64_t N_k = K.size(2);
    const int64_t D = Q.size(3);

    auto O = torch::empty_like(Q);
    if (B == 0 || H == 0 || N_q == 0 || D == 0) {
        return O;
    }
    if (N_k == 0) {
        O.fill_(NAN);
        return O;
    }

    const int64_t BH = B * H;
    auto stream = c10::cuda::getCurrentCUDAStream();

    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::ScalarType::Half, at::ScalarType::BFloat16, Q.scalar_type(),
        "flash_attention_cuda", [&] {
            int Br = 32, Bc = 32;
            size_t smem_bytes = 0;
            select_tile_and_configure_smem(
                flash_attention_kernel<scalar_t>, Q.device().index(), D, Br, Bc, smem_bytes);

            const int64_t num_q_tiles = (N_q + Br - 1) / Br;
            const int64_t total_tiles = BH * num_q_tiles;
            const unsigned int grid_x = static_cast<unsigned int>(
                std::min<int64_t>(total_tiles, 2147483647LL));

            flash_attention_kernel<scalar_t><<<dim3(grid_x), dim3(256), smem_bytes, stream>>>(
                Q.data_ptr<scalar_t>(),
                K.data_ptr<scalar_t>(),
                V.data_ptr<scalar_t>(),
                O.data_ptr<scalar_t>(),
                BH, N_q, N_k, D, Br, Bc, static_cast<float>(sm_scale), causal);
        });

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return O;
}
"""

_module = None


def _get_module():
    global _module
    if _module is None:
        _module = compile_cuda(CUDA_SRC, "flash_attention_cuda")
    return _module


def kernel_fn(
    Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor,
    causal: bool = True, sm_scale: float = None,
) -> torch.Tensor:
    """Entry point called by bench.py. Must match reference.flash_attention_ref signature."""
    assert Q.is_cuda and K.is_cuda and V.is_cuda

    if sm_scale is None:
        sm_scale = Q.shape[-1] ** -0.5 if Q.shape[-1] > 0 else 1.0

    orig_dtype = Q.dtype
    needs_cast = orig_dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
    Q_c = Q.to(torch.float32).contiguous() if needs_cast else Q.contiguous()
    K_c = K.to(torch.float32).contiguous() if needs_cast else K.contiguous()
    V_c = V.to(torch.float32).contiguous() if needs_cast else V.contiguous()

    mod = _get_module()
    O = mod.flash_attention_cuda(Q_c, K_c, V_c, float(sm_scale), bool(causal))
    return O.to(orig_dtype) if needs_cast else O
