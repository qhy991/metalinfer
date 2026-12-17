// Top 8 (Qwen4) or 16 (MiniCPM5) rows of width 2048, followed by
// the shared expert. Preserve MLX's short-column FP32 reduction order.
#pragma clang fp contract(off)
    const uint row = thread_position_in_grid.y;
    const uint j = thread_position_in_grid.x * 4;
    const size_t first = size_t(row) * K;
    float sum[4] = {};
    for (uint i = 0; i < 8; ++i) {
        const size_t pair = first + i;
        const size_t base = pair * 2048 + j;
        for (uint v = 0; v < 4; ++v) {
            float part = float(experts[base + v]) * float(scores[pair]);
            if (K == 16)
                part += float(experts[base + 8 * 2048 + v]) * float(scores[pair + 8]);
            sum[v] += part;
        }
    }
    const bfloat gate = GATED ? mi_bf16_sigmoid(logits[row]) : bfloat(1);
    const size_t dest = size_t(row) * 2048 + j;
    for (uint v = 0; v < 4; ++v) {
        const bfloat branch = shared[dest + v] * gate;
        out[dest + v] = bfloat(sum[v]) + branch;
    }
