// 一个 Warp 同时验证 floor(32 / k) 条请求。每组最低位对应第一个候选。
extern "C" __global__ void speculative_accept(
    const long long* draft, const float* target_probs, const float* draft_probs,
    const float* uniforms, int* accepted, int batch, int k, int vocab
) {
    const int lane = threadIdx.x % 32;
    const long long warp = (1LL * blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int groups = 32 / k;
    const int group = lane / k;
    const int pos = lane % k;
    const long long request = warp * groups + group;
    const bool valid = group < groups && request < batch;

    // 尾部空闲线程不读显存，但仍要参加整个 Warp 的投票。
    bool reject = false;
    if (valid) {
        const long long i = request * k + pos;
        const long long token = draft[i];
        reject = token < 0 || token >= vocab;
        if (!reject) {
            // 目标模型每组多一行，用于全接受时的额外采样。
            const long long target_row = request * (k + 1) + pos;
            const float p = target_probs[target_row * vocab + token];
            const float q = draft_probs[i * vocab + token];
            reject = q <= 0.0f || (p < q && uniforms[i] >= p / q);
        }
    }
    const unsigned mask = __ballot_sync(0xffffffffu, reject);
    if (valid && pos == 0) {
        const unsigned bits = (mask >> lane) & (0xffffffffu >> (32 - k));
        accepted[request] = bits ? __ffs(bits) - 1 : k;
    }
}
