// V8  保留 V7.4 的 INT8 MMA，让寄存器中的 INT32 结果直接变成 BF16 输出。
// 编译选项 ACC_ONLY 和 SCALAR_STORE 仅用于对照实验。
#include <cuda_bf16.h>
using BF16 = __nv_bfloat16;

#ifdef ACC_ONLY
using Output = int;
#else
using Output = BF16;
#endif

// 对同一行中相邻的两个输出做一次写回。奇数列可能使下一行首地址错开两个字节。
__device__ __forceinline__ void store_pair(BF16* dst, float y0, float y1, bool has_next) {
#ifndef SCALAR_STORE
    if (has_next && (reinterpret_cast<unsigned long long>(dst) & 3) == 0) {
        *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(y0, y1);
        return;
    }
#endif
    dst[0] = __float2bfloat16_rn(y0);
    if (has_next) dst[1] = __float2bfloat16_rn(y1);
}

// 与项目的 FP32 分步乘加保持同样的舍入顺序，包括 bias 接近抵消乘积时。
__device__ __forceinline__ float rescale(int d, float sx, float sw, float b, bool has_bias) {
    float y = __fmul_rn(__fmul_rn(float(d), sx), sw);
    return has_bias ? __fadd_rn(y, b) : y;
}

// 四个 INT8 按从低到高的顺序装进一个 32 位操作数。
__device__ __forceinline__ unsigned pack4(const signed char* x, int rows, int K,
                                          int row, int k) {
    if (row >= rows) return 0;  // M=1 时也要给其他行补零
#ifdef ALIGNED_K
    // 快速路径由 Python 保证 K 是 32 的倍数，且矩阵首地址按 4 字节对齐。
    return *reinterpret_cast<const unsigned*>(x + (long long)row * K + k);
#else
    if (k >= K) return 0;
    const signed char* p = x + (long long)row * K + k;
    // 对齐且一行还剩至少 4 个数时，一条 32 位读取就足够。
    if (k + 4 <= K && (reinterpret_cast<unsigned long long>(p) & 3) == 0)
        return *reinterpret_cast<const unsigned*>(p);

    // 末尾不足 4 个数时补零。先转成无符号字节，避免负数扩展到高位。
    unsigned bits = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        if (k + i < K)
            bits |= unsigned(static_cast<unsigned char>(p[i])) << (8 * i);
    return bits;
#endif
}

// 每个线程为一个 m16n8k32 准备 4 个 A 寄存器、2 个 W 寄存器。
__device__ __forceinline__ uint4 load_a(const signed char* A, int M, int K, int r, int p) {
    return make_uint4(pack4(A, M, K, r, p),      pack4(A, M, K, r + 8, p),
                      pack4(A, M, K, r, p + 16), pack4(A, M, K, r + 8, p + 16));
}

__device__ __forceinline__ void accumulate(uint4 a, unsigned b0, unsigned b1,
                                          int& d0, int& d1, int& d2, int& d3) {
    // 累加器 +r 同时读写。下一轮在上一次的结果上继续加。
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

// A[M,K] 和 W[N,K] 是行主序。每个 Warp 计算一个 16×8 的输出块。
extern "C" __global__ void mma_fused(
    const signed char* A, const signed char* W, Output* D, int M, int N, int K,
    const float* scale_x, const float* scale_w, const float* bias
) {
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
#ifdef TILE_32X16
    // 0、1 计算上半块，2、3 计算下半块。0 和 2 用同一组权重，1 和 3 也一样。
    const int tile_n = blockIdx.x * 16;
    const int m0 = blockIdx.y * 32 + (warp / 2) * 16;
    const int n0 = tile_n + (warp % 2) * 8;
#else
    const int m0 = blockIdx.y * 16;
    const int n0 = blockIdx.x * 32 + warp * 8;
#endif

    const int g = lane / 4;
    const int t = lane % 4;
    const int r = m0 + g;
    const int col = n0 + t * 2;  // 每个线程每行负责相邻两列
    int d0 = 0, d1 = 0, d2 = 0, d3 = 0;

#ifdef SHARED_STEPS
    // 每组 16×32 个 INT8，128 个线程各搬 4 字节。没有有效输出的 Warp 也要参与。
    constexpr int steps = SHARED_STEPS;
    __shared__ unsigned weights[steps][16][8];
    const int wr = threadIdx.x / 8;
    const int wc = threadIdx.x % 8;
    const int sr = (warp % 2) * 8 + g;
    // 每 8 行的后 4 行交换左右半行。一个 Warp 读 8 行时，32 个线程各用一个 bank。
    const int sc = t ^ (sr & 4);

    for (int base = 0; base < K; base += steps * 32) {
        // 成批发出独立的读取，再同步一次。多组路径由启动器保证 K 是 steps*32 的倍数。
        uint4 a[steps];
        #pragma unroll
        for (int s = 0; s < steps; ++s) {
            const int k = base + s * 32;
            weights[s][wr][wc ^ (wr & 4)] = pack4(W, N, K, tile_n + wr, k + wc * 4);
            a[s] = load_a(A, M, K, r, k + t * 4);
        }
        __syncthreads();  // 全部写完，才能由上下两个 Warp 读取相同的权重。
        #pragma unroll
        for (int s = 0; s < steps; ++s) {
            accumulate(a[s], weights[s][sr][sc], weights[s][sr][sc ^ 4], d0, d1, d2, d3);
        }
        if (base + steps * 32 < K) __syncthreads();  // 覆盖缓冲区前等所有 Warp 读完。
    }
#else
    if (n0 >= N) return;  // 直接读权重时，整个 Warp 可以一起退出。
    for (int k = 0; k < K; k += 32) {
        const int p = k + t * 4;
        const uint4 a = load_a(A, M, K, r, p);
        const unsigned b0 = pack4(W, N, K, n0 + g, p);
        const unsigned b1 = pack4(W, N, K, n0 + g, p + 16);
        accumulate(a, b0, b1, d0, d1, d2, d3);
    }
#endif

    // MMA 已完成，后续没有 Warp 或 Block 同步。这里才能按线程退出。
    if (r >= M || col >= N) return;
    const bool right = col + 1 < N;
    const bool bottom = r + 8 < M;
    const long long idx = (long long)r * N + col;

#ifdef ACC_ONLY
    // 对照组保留 INT32 中间矩阵，交给 PyTorch 反量化。
    D[idx] = d0;
    if (right) D[idx + 1] = d1;
    if (bottom) {
        D[idx + 8LL*N] = d2;
        if (right) D[idx + 8LL*N + 1] = d3;
    }
#else
    // 同列复用权重 scale 和偏置，同一行复用激活 scale。
    const float sw0 = scale_w[col];
    const float sw1 = right ? scale_w[col + 1] : 0.f;
    const float b0 = bias ? bias[col] : 0.f;
    const float b1 = (bias && right) ? bias[col + 1] : 0.f;

    const float sx0 = scale_x[r];
    const float y0 = rescale(d0, sx0, sw0, b0, bias != nullptr);
    const float y1 = rescale(d1, sx0, sw1, b1, bias != nullptr);
    store_pair(D + idx, y0, y1, right);

    if (bottom) {
        const float sx1 = scale_x[r + 8];
        const float y2 = rescale(d2, sx1, sw0, b0, bias != nullptr);
        const float y3 = rescale(d3, sx1, sw1, b1, bias != nullptr);
        store_pair(D + idx + 8LL*N, y2, y3, right);
    }
#endif
}
