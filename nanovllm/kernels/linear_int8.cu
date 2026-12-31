// 一个 256 线程的 Block 量化一个 token。INPUT_TYPE 由 Python 按输入精度指定。
#include <cuda_fp16.h>
#include <cuda_bf16.h>

using Input = INPUT_TYPE;
constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;
// 在 [-127, 127] 内为倒数、乘法和直接除法的 FP32 舍入差留出余量。
constexpr float HALF_MARGIN = 0x1p-15f;

// 归约后只有 lane 0 持有整个 Warp 的最大值。
__device__ __forceinline__ float warp_max(float value) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2)
        value = fmaxf(value, __shfl_down_sync(0xffffffffu, value, offset));
    return value;
}

template<int ITEMS>
__device__ __forceinline__ void quantize_row(
    const Input* x, signed char* q, float* scales, int hidden_size
) {
    const int tid = threadIdx.x;
    const int lane = tid % 32;
    const int warp = tid / 32;
    const long long base = 1LL * blockIdx.x * hidden_size;
    __shared__ float warp_peaks[WARPS];
    __shared__ float scale, inv_scale;

    // 展开循环，缓存本线程的输入。桶尾补零，所有线程仍参与两次块同步。
    float values[ITEMS];
    float peak = 0.0f;
    bool has_nan = false;
    #pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
        const int col = tid + i * THREADS;
        values[i] = col < hidden_size ? float(x[base + col]) : 0.0f;
        has_nan |= isnan(values[i]);
        peak = fmaxf(peak, fabsf(values[i]));
    }

    // 先将 256 个局部最大值归约为 8 个，再由第一个 Warp 归约为 1 个。
    peak = warp_max(peak);
    if (lane == 0) warp_peaks[warp] = peak;
    // fmaxf 会忽略单侧 NaN。同步时另外收集标记，使 scale 与 PyTorch amax 的处理一致。
    const bool row_has_nan = __syncthreads_or(has_nan);
    if (warp == 0) {
        peak = warp_max(lane < WARPS ? warp_peaks[lane] : 0.0f);
        if (lane == 0) {
            scale = !row_has_nan && peak > 0.0f ? peak * (1.0f / 127.0f) : 1.0f;
            inv_scale = 1.0f / scale;
            scales[blockIdx.x] = scale;
        }
    }
    __syncthreads();

    #pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
        const int col = tid + i * THREADS;
        if (col < hidden_size) {
            float scaled = values[i] * inv_scale;
            // 乘倒数的舍入误差可能跨过半整数。仅在分界附近或倒数溢出时精确相除。
            if (fabsf(scaled - rintf(scaled)) >= 0.5f - HALF_MARGIN || !isfinite(inv_scale))
                scaled = __fdiv_rn(values[i], scale);
            scaled = isnan(scaled) ? 0.0f : fmaxf(-127.0f, fminf(127.0f, scaled));
            q[base + col] = static_cast<signed char>(__float2int_rn(scaled));
        }
    }
}

// 最后一档覆盖 Qwen3-4B 的 down_proj 输入宽度 9728。
#define DEFINE_QUANTIZE(N) \
    extern "C" __global__ void quantize_##N( \
        const Input* x, signed char* q, float* scales, int hidden_size \
    ) { quantize_row<N>(x, q, scales, hidden_size); }

DEFINE_QUANTIZE(4)
DEFINE_QUANTIZE(8)
DEFINE_QUANTIZE(16)
DEFINE_QUANTIZE(32)
DEFINE_QUANTIZE(40)

// 逐行读取 INT32 累加结果，只写一次最终精度的输出。保持两次 FP32 乘法顺序。
extern "C" __global__ void dequantize_rows(
    const int* acc, const float* scale_x, const float* scale_w, Input* out, int cols
) {
    const int col = blockIdx.y * THREADS + threadIdx.x;
    if (col >= cols) return;
    const long long offset = 1LL * blockIdx.x * cols + col;
    out[offset] = Input(float(acc[offset]) * scale_x[blockIdx.x] * scale_w[col]);
}
