#include <cuda_pipeline.h>

// V1：行主序 A[M, K] × B[K, N] = C[M, N]，每个线程计算一个输出元素。
extern "C" __global__ void naive_gemm(
    const float* A, const float* B, float* C, int M, int N, int K
) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M || col >= N) return;

    // 用 64 位计算行偏移，避免行号乘以列数时发生 int 溢出。
    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        sum += A[1LL * row * K + k] * B[1LL * k * N + col];
    }
    C[1LL * row * N + col] = sum;
}

// V2：一个 Block 计算 C 的一个方块，沿 K 方向逐块累加。
template<int TILE_SIZE>
__device__ __forceinline__ void tiled_gemm(
    const float* A, const float* B, float* C, int M, int N, int K
) {
    __shared__ float As[TILE_SIZE][TILE_SIZE];
    __shared__ float Bs[TILE_SIZE][TILE_SIZE];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int row = blockIdx.y * TILE_SIZE + ty;
    const int col = blockIdx.x * TILE_SIZE + tx;
    const int tiles = (K - 1) / TILE_SIZE + 1;  // K > 0，向上取整
    float sum = 0.0f;

    for (int tile = 0; tile < tiles; ++tile) {
        // A 向右移动，B 向下移动。即使 C 越界，也可能要为其他线程搬数据。
        const int a_col = tile * TILE_SIZE + tx;
        const int b_row = tile * TILE_SIZE + ty;
        As[ty][tx] = (row < M && a_col < K) ? A[1LL * row * K + a_col] : 0.0f;
        Bs[ty][tx] = (b_row < K && col < N) ? B[1LL * b_row * N + col] : 0.0f;
        __syncthreads();  // 全部写完后，才能读当前块。

        #pragma unroll
        for (int k = 0; k < TILE_SIZE; ++k) {
            sum += As[ty][k] * Bs[k][tx];
        }
        __syncthreads();  // 全部读完后，才能用下一块覆盖共享内存。
    }

    if (row < M && col < N) {
        C[1LL * row * N + col] = sum;
    }
}

// 给驱动提供固定的入口名。Block 的两个维度都必须等于对应的模板参数。
#define DEFINE_TILED_GEMM(SIZE) \
    extern "C" __global__ void __launch_bounds__(SIZE * SIZE) tiled_gemm_##SIZE( \
        const float* A, const float* B, float* C, int M, int N, int K \
    ) { tiled_gemm<SIZE>(A, B, C, M, N, K); }

DEFINE_TILED_GEMM(8)
DEFINE_TILED_GEMM(16)
DEFINE_TILED_GEMM(32)

// V4、V6 按相同的线程布局搬运 float4，WIDTH 是共享内存分块的列数。
template<bool ASYNC = false, int WIDTH>
__device__ __forceinline__ void copy_float4(
    const float* src, float dst[][WIDTH], int rows, int cols,
    int base_row, int base_col, int vector_id
) {
    constexpr int vectors_per_row = WIDTH / 4;
    const int local_row = vector_id / vectors_per_row;
    const int local_col = (vector_id % vectors_per_row) * 4;
    const int row = base_row + local_row;
    const int col = base_col + local_col;

    // Python 已检查首地址对齐和行宽。col 和 cols 都是 4 的倍数，整组读或整组补零。
    const bool valid = row < rows && col < cols;
    float* to = &dst[local_row][local_col];
    if constexpr (ASYNC) {
        // 第四个参数是补零字节数。越界时使用合法的基址并将整组 16 字节清零。
        if (valid) {
            __pipeline_memcpy_async(to, src + 1LL * row * cols + col, 16);
        } else {
            __pipeline_memcpy_async(to, src, 16, 16);
        }
    } else {
        float4 value = make_float4(0.f, 0.f, 0.f, 0.f);
        if (valid) {
            value = *reinterpret_cast<const float4*>(src + 1LL * row * cols + col);
        }
        *reinterpret_cast<float4*>(to) = value;
    }
}

// V3、V4、V6 共用 2 × 2 寄存器分块，每个线程计算四个象限中相同位置的元素。
struct Accumulator2x2 {
    float sum00, sum01, sum10, sum11;

    template<int BK>
    __device__ __forceinline__ void accumulate(const float As[][BK], const float Bs[][32]) {
        const int tx = threadIdx.x;
        const int ty = threadIdx.y;
        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            // 从共享内存读四个数，每个数在寄存器中复用两次。
            const float a0 = As[ty][k];
            const float a1 = As[ty + 16][k];
            const float b0 = Bs[k][tx];
            const float b1 = Bs[k][tx + 16];
            sum00 += a0 * b0;
            sum01 += a0 * b1;
            sum10 += a1 * b0;
            sum11 += a1 * b1;
        }
    }

    __device__ __forceinline__ void store(float* C, int M, int N, int row0, int col0) const {
        // 右侧和底部的 Block 可能只有部分结果有效。
        const int row1 = row0 + 16;
        const int col1 = col0 + 16;
        if (row0 < M && col0 < N) C[1LL * row0 * N + col0] = sum00;
        if (row0 < M && col1 < N) C[1LL * row0 * N + col1] = sum01;
        if (row1 < M && col0 < N) C[1LL * row1 * N + col0] = sum10;
        if (row1 < M && col1 < N) C[1LL * row1 * N + col1] = sum11;
    }
};

template<int BK, bool VECTORIZED>
__device__ __forceinline__ void register_tiled_gemm(
    const float* A, const float* B, float* C, int M, int N, int K
) {
    constexpr int BM = 32, BN = 32;
    __shared__ __align__(16) float As[BM][BK];
    __shared__ __align__(16) float Bs[BK][BN];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * 16 + tx;
    const int block_row = blockIdx.y * BM;
    const int block_col = blockIdx.x * BN;
    const int row0 = block_row + ty;
    const int col0 = block_col + tx;
    const int row1 = row0 + BM / 2;
    const int col1 = col0 + BN / 2;
    const int tiles = (K - 1) / BK + 1;
    Accumulator2x2 sums{};

    for (int tile = 0; tile < tiles; ++tile) {
        const int base_k = tile * BK;
        if constexpr (!VECTORIZED) {
            // V3：每个线程搬 A 的两行、B 的两列各一个元素。
            const int a_col = base_k + tx;
            const int b_row = base_k + ty;
            As[ty][tx] = (row0 < M && a_col < K) ? A[1LL * row0 * K + a_col] : 0.0f;
            As[ty + BM / 2][tx] = (row1 < M && a_col < K) ? A[1LL * row1 * K + a_col] : 0.0f;
            Bs[ty][tx] = (b_row < K && col0 < N) ? B[1LL * b_row * N + col0] : 0.0f;
            Bs[ty][tx + BN / 2] = (b_row < K && col1 < N) ? B[1LL * b_row * N + col1] : 0.0f;
        } else if constexpr (BK == 16) {
            // V4.1：A 和 B 各有 128 组 float4，前后各 4 个 warp 分工搬运。
            if (tid < 128) {
                copy_float4(A, As, M, K, block_row, base_k, tid);
            } else {
                copy_float4(B, Bs, K, N, base_k, block_col, tid - 128);
            }
        } else {
            // V4.2：A 和 B 各有 256 组 float4，每个线程各搬一组。
            copy_float4(A, As, M, K, block_row, base_k, tid);
            copy_float4(B, Bs, K, N, base_k, block_col, tid);
        }
        __syncthreads();

        sums.accumulate(As, Bs);
        __syncthreads();
    }

    sums.store(C, M, N, row0, col0);
}

#define DEFINE_REGISTER_GEMM(NAME, BK, VECTORIZED) \
    extern "C" __global__ void __launch_bounds__(16 * 16) NAME( \
        const float* A, const float* B, float* C, int M, int N, int K \
    ) { register_tiled_gemm<BK, VECTORIZED>(A, B, C, M, N, K); }

DEFINE_REGISTER_GEMM(register_gemm, 16, false)
DEFINE_REGISTER_GEMM(vectorized_gemm_16, 16, true)
DEFINE_REGISTER_GEMM(vectorized_gemm_32, 32, true)

// V6：每个线程异步搬 A、B 各 16 字节，再在同一位置提交这两次拷贝。
__device__ __forceinline__ void prefetch_tile(
    const float* A, const float* B, float As[][32], float Bs[][32],
    int M, int N, int K, int base_k
) {
    const int tid = threadIdx.y * 16 + threadIdx.x;
    copy_float4<true>(A, As, M, K, blockIdx.y * 32, base_k, tid);
    copy_float4<true>(B, Bs, K, N, base_k, blockIdx.x * 32, tid);
    __pipeline_commit();
}

extern "C" __global__ void __launch_bounds__(16 * 16) double_buffered_gemm(
    const float* A, const float* B, float* C, int M, int N, int K
) {
    constexpr int BK = 32;
    __shared__ __align__(16) float As[2][32][BK];
    __shared__ __align__(16) float Bs[2][BK][32];
    const int tiles = (K - 1) / BK + 1;
    Accumulator2x2 sums{};

    // K > 0，第一块先装入 0 号缓冲区。
    prefetch_tile(A, B, As[0], Bs[0], M, N, K, 0);
    for (int tile = 0; tile < tiles; ++tile) {
        const int cur = tile & 1;
        const int next = cur ^ 1;
        // 等本线程的拷贝完成，再让整个 Block 会合。此时上一轮的读也都已结束。
        __pipeline_wait_prior(0);
        __syncthreads();

        if (tile + 1 < tiles) {
            prefetch_tile(A, B, As[next], Bs[next], M, N, K, (tile + 1) * BK);
        }
        // 下一块正在搬运，本轮只读当前缓冲区。
        sums.accumulate(As[cur], Bs[cur]);
    }
    sums.store(C, M, N, blockIdx.y * 32 + threadIdx.y, blockIdx.x * 32 + threadIdx.x);
}
