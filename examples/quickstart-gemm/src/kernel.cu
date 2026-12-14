#include <cuda_runtime.h>
#include <cstdint>
#include <vector>

constexpr int BM = 64, BN = 64, BK = 32, TM = 4, TN = 4;
constexpr int STAGE_TILES = 8;
constexpr int STAGE_K = BK * STAGE_TILES;
constexpr int NTHREADS = (BM / TM) * (BN / TN);

__global__ void tiled_gemm(const float* A, const float* B, float* C, int M, int N, int K) {
    __shared__ float sA[BM][BK + 1];
    __shared__ float sB[BK][BN + 1];

    const int block_row = blockIdx.y * BM;
    const int block_col = blockIdx.x * BN;
    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    float acc[TM][TN];

    #pragma unroll
    for (int tm = 0; tm < TM; ++tm) {
        #pragma unroll
        for (int tn = 0; tn < TN; ++tn) {
            acc[tm][tn] = 0.0f;
        }
    }

    for (int k_stage = 0; k_stage < K; k_stage += STAGE_K) {
        for (int k_base = k_stage; k_base < k_stage + STAGE_K && k_base < K; k_base += BK) {
            for (int idx = tid; idx < BM * BK; idx += NTHREADS) {
                int r = idx / BK, c = idx % BK;
                int g_row = block_row + r, g_col = k_base + c;
                sA[r][c] = (g_row < M && g_col < K) ? A[g_row * K + g_col] : 0.0f;
            }
            for (int idx = tid; idx < BK * BN; idx += NTHREADS) {
                int r = idx / BN, c = idx % BN;
                int g_row = k_base + r, g_col = block_col + c;
                sB[r][c] = (g_row < K && g_col < N) ? B[g_row * N + g_col] : 0.0f;
            }

            __syncthreads();

            for (int k = 0; k < BK; ++k) {
                float a_reg[TM], b_reg[TN];
                #pragma unroll
                for (int tm = 0; tm < TM; ++tm) {
                    a_reg[tm] = sA[threadIdx.y + tm * (BM / TM)][k];
                }
                #pragma unroll
                for (int tn = 0; tn < TN; ++tn) {
                    b_reg[tn] = sB[k][threadIdx.x + tn * (BN / TN)];
                }
                #pragma unroll
                for (int tm = 0; tm < TM; ++tm) {
                    #pragma unroll
                    for (int tn = 0; tn < TN; ++tn) {
                        acc[tm][tn] += a_reg[tm] * b_reg[tn];
                    }
                }
            }

            __syncthreads();
        }
    }

    #pragma unroll
    for (int tm = 0; tm < TM; ++tm) {
        int row = block_row + threadIdx.y + tm * (BM / TM);
        #pragma unroll
        for (int tn = 0; tn < TN; ++tn) {
            int col = block_col + threadIdx.x + tn * (BN / TN);
            if (row < M && col < N) {
                C[row * N + col] = acc[tm][tn];
            }
        }
    }
}

extern "C" uint64_t gemm_alloc_pattern(int count, int seed) {
    std::vector<float> host(count);
    for (int i = 0; i < count; ++i) {
        host[i] = static_cast<float>(((i * 31 + seed) % 97) - 48) * 0.01f;
    }
    void* device = nullptr;
    size_t nbytes = static_cast<size_t>(count) * sizeof(float);
    if (cudaMalloc(&device, nbytes) != cudaSuccess) {
        return 0;
    }
    if (cudaMemcpy(device, host.data(), nbytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(device);
        return 0;
    }
    return reinterpret_cast<uint64_t>(device);
}

extern "C" uint64_t gemm_alloc_zero(int count) {
    void* device = nullptr;
    size_t nbytes = static_cast<size_t>(count) * sizeof(float);
    if (cudaMalloc(&device, nbytes) != cudaSuccess) {
        return 0;
    }
    if (cudaMemset(device, 0, nbytes) != cudaSuccess) {
        cudaFree(device);
        return 0;
    }
    return reinterpret_cast<uint64_t>(device);
}

extern "C" void gemm_free(uint64_t ptr) {
    if (ptr != 0) {
        cudaFree(reinterpret_cast<void*>(ptr));
    }
}

extern "C" void gemm_launch(
    uint64_t a_ptr, uint64_t b_ptr, uint64_t c_ptr, int M, int N, int K
) {
    dim3 block(BN / TN, BM / TM);
    dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
    tiled_gemm<<<grid, block>>>(
        reinterpret_cast<const float*>(a_ptr),
        reinterpret_cast<const float*>(b_ptr),
        reinterpret_cast<float*>(c_ptr),
        M,
        N,
        K
    );
}
