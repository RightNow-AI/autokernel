"""
AutoKernel -- CUDA C++ Matrix Multiplication kernel.

Current kernel: Tensor Core GEMM via wmma API with double-buffered shared memory
(FP16 / BF16) plus register-tiled shared-memory GEMM (FP32 / fallback).
Target metric: throughput_tflops (higher is better)
Secondary: correctness must ALWAYS pass

Features:
  - nvcuda::wmma::mma_sync for tensor core acceleration (16x16x16 tiles, FP16 & BF16)
  - Double-buffered shared memory to overlap loads with compute
  - Bank-conflict-free shared memory layout (padding) & aligned epilogue staging
  - Safe bounds-checked writeback for arbitrary non-16-multiple shapes
  - __launch_bounds__ for register pressure control

The agent can change anything in this file:
  - Tile sizes, warp counts, buffer stages
  - Memory layout, swizzling, prefetch strategy
  - Accumulation precision, epilogue fusion
  - Any CUDA intrinsic or PTX instruction
"""

KERNEL_TYPE = "matmul"
BACKEND = "cuda"

import torch
from kernels.cuda._compile import compile_cuda

CUDA_SRC = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <mma.h>
#include <cstdint>

using namespace nvcuda;

// WMMA block and warp tile dimensions
constexpr int BLOCK_M = 128;
constexpr int BLOCK_N = 128;
constexpr int BLOCK_K = 32;
constexpr int WMMA_M = 16;
constexpr int WMMA_N = 16;
constexpr int WMMA_K = 16;
constexpr int WARP_LAYOUT_M = 4;
constexpr int WARP_LAYOUT_N = 2;
constexpr int SMEM_PAD = 8;  // 16 bytes for 16-bit elements (preserves alignment)

// Register-tiled GEMM dimensions for FP32 / pre-Ampere BF16 / FP64
constexpr int TILE_M = 64;
constexpr int TILE_N = 64;
constexpr int TILE_K = 16;
constexpr int THREAD_TILE = 4;  // 16x16 threads, each computes 4x4 outputs

template <typename ElemT>
__device__ __forceinline__ ElemT to_elem(float v);

template <>
__device__ __forceinline__ half to_elem<half>(float v) {
    return __float2half(v);
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
template <>
__device__ __forceinline__ __nv_bfloat16 to_elem<__nv_bfloat16>(float v) {
    return __float2bfloat16(v);
}
#endif

template <typename ElemT>
union alignas(16) WmmaSharedStorage {
    struct alignas(16) ABTiles {
        ElemT A[2][BLOCK_M][BLOCK_K + SMEM_PAD];
        ElemT B[2][BLOCK_K][BLOCK_N + SMEM_PAD];
    } ab;
    float C_stage[8][WMMA_M][WMMA_N];
};

template <typename ElemT>
__device__ __forceinline__ void matmul_wmma_body(
    const ElemT* __restrict__ A,
    const ElemT* __restrict__ B,
    ElemT* __restrict__ C,
    int64_t M, int64_t N, int64_t K
) {
    const int64_t block_row = static_cast<int64_t>(blockIdx.x) * BLOCK_M;
    const int64_t block_col = static_cast<int64_t>(blockIdx.y) * BLOCK_N;

    const int tid = threadIdx.x;
    const int warp_id = tid / 32;
    const int lane_id = tid % 32;
    const int warp_m = warp_id / WARP_LAYOUT_N;  // 0..3
    const int warp_n = warp_id % WARP_LAYOUT_N;  // 0..1

    __shared__ WmmaSharedStorage<ElemT> smem;

    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> acc[2][4];
    #pragma unroll
    for (int i = 0; i < 2; i++) {
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            wmma::fill_fragment(acc[i][j], 0.0f);
        }
    }

    wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, ElemT, wmma::row_major> frag_A;
    wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, ElemT, wmma::row_major> frag_B;

    const ElemT zero_val = to_elem<ElemT>(0.0f);
    const int64_t k_tiles = (K + BLOCK_K - 1) / BLOCK_K;

    auto load_A_tile = [&](int buf, int64_t k_start) {
        #pragma unroll
        for (int i = 0; i < 16; i++) {
            int idx = tid * 16 + i;
            int row = idx / BLOCK_K;
            int col = idx % BLOCK_K;
            int64_t g_row = block_row + row;
            int64_t g_col = k_start + col;
            smem.ab.A[buf][row][col] = (g_row < M && g_col < K)
                ? A[g_row * K + g_col] : zero_val;
        }
    };

    auto load_B_tile = [&](int buf, int64_t k_start) {
        #pragma unroll
        for (int i = 0; i < 16; i++) {
            int idx = tid * 16 + i;
            int row = idx / BLOCK_N;
            int col = idx % BLOCK_N;
            int64_t g_row = k_start + row;
            int64_t g_col = block_col + col;
            smem.ab.B[buf][row][col] = (g_row < K && g_col < N)
                ? B[g_row * N + g_col] : zero_val;
        }
    };

    load_A_tile(0, 0);
    load_B_tile(0, 0);
    __syncthreads();

    for (int64_t k = 0; k < k_tiles; k++) {
        int cur_buf = static_cast<int>(k & 1);
        int next_buf = 1 - cur_buf;

        if (k + 1 < k_tiles) {
            load_A_tile(next_buf, (k + 1) * BLOCK_K);
            load_B_tile(next_buf, (k + 1) * BLOCK_K);
        }

        #pragma unroll
        for (int kk = 0; kk < BLOCK_K / WMMA_K; kk++) {
            #pragma unroll
            for (int wm = 0; wm < 2; wm++) {
                int a_row = warp_m * 32 + wm * WMMA_M;
                int a_col = kk * WMMA_K;
                wmma::load_matrix_sync(
                    frag_A, &smem.ab.A[cur_buf][a_row][a_col], BLOCK_K + SMEM_PAD);

                #pragma unroll
                for (int wn = 0; wn < 4; wn++) {
                    int b_row = kk * WMMA_K;
                    int b_col = warp_n * 64 + wn * WMMA_N;
                    wmma::load_matrix_sync(
                        frag_B, &smem.ab.B[cur_buf][b_row][b_col], BLOCK_N + SMEM_PAD);
                    wmma::mma_sync(acc[wm][wn], frag_A, frag_B, acc[wm][wn]);
                }
            }
        }
        __syncthreads();
    }

    // Stage each warp's 16x16 fp32 accumulator through aligned shared memory
    // so non-16-multiple and unaligned output shapes are safely bounds-checked.
    float* warp_stage = &smem.C_stage[warp_id][0][0];
    #pragma unroll
    for (int wm = 0; wm < 2; wm++) {
        #pragma unroll
        for (int wn = 0; wn < 4; wn++) {
            int64_t c_row = block_row + warp_m * 32 + wm * WMMA_M;
            int64_t c_col = block_col + warp_n * 64 + wn * WMMA_N;
            if (c_row >= M || c_col >= N) continue;

            wmma::store_matrix_sync(warp_stage, acc[wm][wn], WMMA_N, wmma::mem_row_major);
            __syncwarp();

            #pragma unroll
            for (int idx = lane_id; idx < WMMA_M * WMMA_N; idx += 32) {
                int r = idx / WMMA_N;
                int c = idx % WMMA_N;
                if (c_row + r < M && c_col + c < N) {
                    C[(c_row + r) * N + (c_col + c)] = to_elem<ElemT>(warp_stage[idx]);
                }
            }
            __syncwarp();
        }
    }
}

__global__ void __launch_bounds__(256)
matmul_kernel_wmma_fp16(
    const half* __restrict__ A,
    const half* __restrict__ B,
    half* __restrict__ C,
    int64_t M, int64_t N, int64_t K
) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
    matmul_wmma_body<half>(A, B, C, M, N, K);
#endif
}

__global__ void __launch_bounds__(256)
matmul_kernel_wmma_bf16(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    __nv_bfloat16* __restrict__ C,
    int64_t M, int64_t N, int64_t K
) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    matmul_wmma_body<__nv_bfloat16>(A, B, C, M, N, K);
#endif
}

// Unified register-tiled GEMM with standard fp32 FMA accumulation
template <typename scalar_t>
__global__ void __launch_bounds__(256)
matmul_kernel_tiled(
    const scalar_t* __restrict__ A,
    const scalar_t* __restrict__ B,
    scalar_t* __restrict__ C,
    int64_t M, int64_t N, int64_t K
) {
    __shared__ float sA[TILE_M][TILE_K + 1];
    __shared__ float sB[TILE_K][TILE_N + 1];

    const int tx = threadIdx.x;  // 0..15
    const int ty = threadIdx.y;  // 0..15
    const int tid = ty * 16 + tx;
    const int64_t block_row = static_cast<int64_t>(blockIdx.y) * TILE_M;
    const int64_t block_col = static_cast<int64_t>(blockIdx.x) * TILE_N;

    float acc[THREAD_TILE][THREAD_TILE] = {{0.0f}};

    for (int64_t k0 = 0; k0 < K; k0 += TILE_K) {
        // 256 threads load 64x16 = 1024 elements of A (4 per thread)
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            int idx = tid + i * 256;
            int r = idx / TILE_K;
            int c = idx % TILE_K;
            int64_t g_r = block_row + r;
            int64_t g_c = k0 + c;
            sA[r][c] = (g_r < M && g_c < K) ? static_cast<float>(A[g_r * K + g_c]) : 0.0f;
        }
        // 256 threads load 16x64 = 1024 elements of B (4 per thread)
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            int idx = tid + i * 256;
            int r = idx / TILE_N;
            int c = idx % TILE_N;
            int64_t g_r = k0 + r;
            int64_t g_c = block_col + c;
            sB[r][c] = (g_r < K && g_c < N) ? static_cast<float>(B[g_r * N + g_c]) : 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < TILE_K; kk++) {
            float a_reg[THREAD_TILE];
            float b_reg[THREAD_TILE];
            #pragma unroll
            for (int i = 0; i < THREAD_TILE; i++) a_reg[i] = sA[ty * THREAD_TILE + i][kk];
            #pragma unroll
            for (int j = 0; j < THREAD_TILE; j++) b_reg[j] = sB[kk][tx * THREAD_TILE + j];
            #pragma unroll
            for (int i = 0; i < THREAD_TILE; i++) {
                #pragma unroll
                for (int j = 0; j < THREAD_TILE; j++) {
                    acc[i][j] += a_reg[i] * b_reg[j];
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < THREAD_TILE; i++) {
        int64_t g_r = block_row + ty * THREAD_TILE + i;
        if (g_r >= M) continue;
        #pragma unroll
        for (int j = 0; j < THREAD_TILE; j++) {
            int64_t g_c = block_col + tx * THREAD_TILE + j;
            if (g_c < N) {
                C[g_r * N + g_c] = static_cast<scalar_t>(acc[i][j]);
            }
        }
    }
}

torch::Tensor matmul_cuda(torch::Tensor A, torch::Tensor B) {
    TORCH_CHECK(A.is_cuda() && B.is_cuda(), "A and B must be CUDA tensors");
    TORCH_CHECK(A.device() == B.device(), "A and B must be on the same CUDA device");
    TORCH_CHECK(A.dim() == 2 && B.dim() == 2, "A and B must be 2D matrices");
    TORCH_CHECK(A.size(1) == B.size(0), "Inner dimensions must match");
    TORCH_CHECK(A.scalar_type() == B.scalar_type(), "A and B must have the same dtype");
    TORCH_CHECK(A.is_contiguous() && B.is_contiguous(), "A and B must be contiguous");

    const c10::cuda::CUDAGuard device_guard(A.device());

    const int64_t M = A.size(0);
    const int64_t K = A.size(1);
    const int64_t N = B.size(1);

    if (M == 0 || N == 0) {
        return torch::empty({M, N}, A.options());
    }
    if (K == 0) {
        return torch::zeros({M, N}, A.options());
    }

    auto C = torch::empty({M, N}, A.options());
    auto stream = c10::cuda::getCurrentCUDAStream();

    int cc_major = 0;
    cudaError_t attr_err = cudaDeviceGetAttribute(
        &cc_major, cudaDevAttrComputeCapabilityMajor, A.device().index());
    if (attr_err != cudaSuccess) {
        cudaGetLastError();
        cc_major = 0;
    }

    if (A.scalar_type() == torch::kFloat16 && cc_major >= 7) {
        dim3 grid(
            static_cast<unsigned int>((M + BLOCK_M - 1) / BLOCK_M),
            static_cast<unsigned int>((N + BLOCK_N - 1) / BLOCK_N));
        dim3 block(256);
        matmul_kernel_wmma_fp16<<<grid, block, 0, stream>>>(
            reinterpret_cast<const half*>(A.data_ptr<at::Half>()),
            reinterpret_cast<const half*>(B.data_ptr<at::Half>()),
            reinterpret_cast<half*>(C.data_ptr<at::Half>()),
            M, N, K);
    } else if (A.scalar_type() == torch::kBFloat16 && cc_major >= 8) {
        dim3 grid(
            static_cast<unsigned int>((M + BLOCK_M - 1) / BLOCK_M),
            static_cast<unsigned int>((N + BLOCK_N - 1) / BLOCK_N));
        dim3 block(256);
        matmul_kernel_wmma_bf16<<<grid, block, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(A.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(B.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(C.data_ptr<at::BFloat16>()),
            M, N, K);
    } else {
        dim3 grid(
            static_cast<unsigned int>((N + TILE_N - 1) / TILE_N),
            static_cast<unsigned int>((M + TILE_M - 1) / TILE_M));
        dim3 block(16, 16);
        AT_DISPATCH_FLOATING_TYPES_AND2(
            at::ScalarType::Half, at::ScalarType::BFloat16, A.scalar_type(), "matmul_cuda", [&] {
                matmul_kernel_tiled<scalar_t><<<grid, block, 0, stream>>>(
                    A.data_ptr<scalar_t>(),
                    B.data_ptr<scalar_t>(),
                    C.data_ptr<scalar_t>(),
                    M, N, K);
            });
    }

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return C;
}
"""

_module = None


def _get_module():
    global _module
    if _module is None:
        _module = compile_cuda(CUDA_SRC, "matmul_cuda")
    return _module


def kernel_fn(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """Entry point called by bench.py. Must match reference.matmul_ref signature."""
    assert A.is_cuda and B.is_cuda

    orig_dtype = A.dtype
    needs_cast = orig_dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
    A_c = A.to(torch.float32).contiguous() if needs_cast else A.contiguous()
    B_c = B.to(torch.float32).contiguous() if needs_cast else B.contiguous()

    mod = _get_module()
    C = mod.matmul_cuda(A_c, B_c)
    return C.to(orig_dtype) if needs_cast else C
