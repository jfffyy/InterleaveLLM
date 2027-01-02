// g++ 构建 ctypes 入口，NVRTC 按需编译各个 .cu 文件。
#include <cuda.h>
#include <nvrtc.h>
#include <exception>
#include <string>
#include <vector>

namespace {
// ctypes 收到空指针表示成功。失败时把错误信息交回 Python。
const char* driver_error(CUresult result) {
    if (result == CUDA_SUCCESS) return nullptr;
    const char* message = nullptr;
    cuGetErrorString(result, &message);
    return message ? message : "CUDA driver error";
}

struct Program {
    nvrtcProgram ptr = nullptr;
    ~Program() { if (ptr) nvrtcDestroyProgram(&ptr); }
};
}  // namespace

// 一个源码只编译一次，Split-KV 的两个入口从同一个模块取出。
extern "C" const char* load_kernels(
    const char* source, const char* filename, const char* arch, const char* include,
    int count, const char* const* names, CUfunction* functions
) {
    static thread_local std::string error;
    try {
        Program program;
        auto rc = nvrtcCreateProgram(&program.ptr, source, filename, 0, nullptr, nullptr);
        if (rc != NVRTC_SUCCESS) return nvrtcGetErrorString(rc);
        const char* options[] = {arch, include};
        rc = nvrtcCompileProgram(program.ptr, 2, options);
        size_t size = 0;
        if (rc != NVRTC_SUCCESS) {
            if (nvrtcGetProgramLogSize(program.ptr, &size) != NVRTC_SUCCESS || size <= 1)
                return nvrtcGetErrorString(rc);
            error.resize(size);
            if (nvrtcGetProgramLog(program.ptr, error.data()) != NVRTC_SUCCESS)
                return nvrtcGetErrorString(rc);
            return error.c_str();
        }
        rc = nvrtcGetCUBINSize(program.ptr, &size);
        if (rc != NVRTC_SUCCESS) return nvrtcGetErrorString(rc);
        std::vector<char> binary(size);
        rc = nvrtcGetCUBIN(program.ptr, binary.data());
        if (rc != NVRTC_SUCCESS) return nvrtcGetErrorString(rc);
        CUmodule module;
        auto status = cuModuleLoadData(&module, binary.data());
        if (status != CUDA_SUCCESS) return driver_error(status);
        for (int i = 0; i < count; ++i) {
            status = cuModuleGetFunction(&functions[i], module, names[i]);
            if (status != CUDA_SUCCESS) {
                cuModuleUnload(module);
                return driver_error(status);
            }
        }
        return nullptr;
    } catch (const std::exception& e) {
        error = e.what();
        return error.c_str();
    }
}

// block_size 是线程块边长，output_tile 是它覆盖的输出边长。V3 分别为 16 和 32。
extern "C" const char* launch_gemm(
    CUfunction fn, const float* A, const float* B, float* C, int M, int N, int K,
    unsigned block_size, unsigned output_tile, CUstream stream
) {
    const unsigned grid_x = (N + output_tile - 1) / output_tile;
    const unsigned grid_y = (M + output_tile - 1) / output_tile;
    void* args[] = {&A, &B, &C, &M, &N, &K};
    return driver_error(cuLaunchKernel(fn, grid_x, grid_y, 1, block_size, block_size, 1,
                                       0, stream, args, nullptr));
}

extern "C" const char* launch_speculative_accept(
    CUfunction fn, const long long* draft, const float* target_probs, const float* draft_probs,
    const float* uniforms, int* accepted, int batch, int k, int vocab, CUstream stream
) {
    if (k < 1 || k > 32 || batch < 1) return "invalid speculative batch";
    constexpr int warps = 4;
    const int per_block = warps * (32 / k);
    void* args[] = {&draft, &target_probs, &draft_probs, &uniforms, &accepted, &batch, &k, &vocab};
    return driver_error(cuLaunchKernel(fn, (batch - 1) / per_block + 1, 1, 1,
                                       32 * warps, 1, 1, 0, stream, args, nullptr));
}

// 每个 Block 处理一行，线程数与 linear_int8.cu 中的 THREADS 一致。
extern "C" const char* launch_quantize_activation(
    CUfunction fn, const void* x, signed char* q, float* scales, int rows, int hidden_size, CUstream stream
) {
    void* args[] = {&x, &q, &scales, &hidden_size};
    return driver_error(cuLaunchKernel(fn, rows, 1, 1, 256, 1, 1, 0, stream, args, nullptr));
}

extern "C" const char* launch_dequantize_rows(
    CUfunction fn, const int* acc, const float* sx, const float* sw, void* out,
    int rows, int cols, CUstream stream
) {
    void* args[] = {&acc, &sx, &sw, &out, &cols};
    return driver_error(cuLaunchKernel(fn, rows, (cols + 255) / 256, 1, 256, 1, 1,
                                       0, stream, args, nullptr));
}

// CPU 已按目标下标去重。每个线程只写入一个 Split 的映射。
extern "C" const char* launch_split_scatter(
    CUfunction fn, void* table, const void* updates, int count, CUstream stream
) {
    constexpr int threads = 256;
    void* args[] = {&table, &updates, &count};
    return driver_error(cuLaunchKernel(fn, (count - 1) / threads + 1, 1, 1, threads, 1, 1,
                                       0, stream, args, nullptr));
}

// 两个 kernel 在同一条 PyTorch 流上依次运行，工作区由调用方持有。
extern "C" const char* launch_kv_attention(
    CUfunction split, CUfunction merge, const void* q, const void* k, const void* v,
    const void* k_scale, const void* v_scale, const int* table, float* workspace, void* output,
    int num_pages, int page_size, int kv_heads, int group, int length, int split_size,
    float scale, int fp32_output, const void* tasks, const int* metadata,
    const void* requests, int table_width, int batch_size, int splits, CUstream stream
) {
    // 单请求的三个映射指针为空。多请求的 Grid 使用桶容量，有效范围从 metadata 读取。
    void* first[] = {&q, &k, &v, &k_scale, &v_scale, &table, &workspace,
                     &num_pages, &page_size, &length, &split_size, &scale,
                     &tasks, &metadata, &requests, &table_width};
    auto status = cuLaunchKernel(split, kv_heads, splits, 1, 32 * group, 1, 1,
                                 0, stream, first, nullptr);
    if (status != CUDA_SUCCESS) return driver_error(status);
    void* second[] = {&workspace, &output, &splits, &fp32_output, &requests, &metadata};
    return driver_error(cuLaunchKernel(merge, kv_heads * group, batch_size, 1, 32, 1, 1,
                                       0, stream, second, nullptr));
}

// Python 调用这个 CPU 函数。缓存池和 tasks 的显存都由 PyTorch 管理。
extern "C" const char* launch_copy_kv(
    CUfunction fn, void* cache, void* scales, const void* tasks, int scale_units_per_token,
    int block_size, int units_per_token, int num_blocks,
    int max_count, int num_layers, int num_tasks,
    int prefix_blocks, int threads, CUstream stream
) {
    // 空批已在 Python 返回。prefix_blocks 为 0 时沿用原来的三维 Grid。
    const int grid_x = prefix_blocks > 0 ? prefix_blocks
        : (1LL * max_count * units_per_token + threads - 1) / threads;
    const int grid_y = 2 * num_layers;
    const int grid_z = prefix_blocks > 0 ? 1 : num_tasks;
    // 每个线程块分担一段连续的 scale。向上取整保证整批线程块能覆盖所有 scale。
    int scale_units_per_block =
        (1LL * threads * scale_units_per_token + units_per_token - 1) / units_per_token;
    // 驱动从各参数的地址读取参数值，顺序与 copy_kv 的形参一致。
    void* args[] = {&cache, &tasks, &block_size, &units_per_token, &num_blocks, &num_tasks,
                    &scales, &scale_units_per_token, &scale_units_per_block};
    return driver_error(cuLaunchKernel(fn, grid_x, grid_y, grid_z, threads, 1, 1,
                                       0, stream, args, nullptr));
}
