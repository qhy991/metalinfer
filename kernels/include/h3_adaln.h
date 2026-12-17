// H3 BF16 residual gate, AdaLN and row quantization. Adapted from h3-metal
// (MIT, Copyright (c) 2026 Salvatore Sanfilippo, see NOTICE).
// Each row uses exactly eight SIMD groups. Keep the original order of the
// 256-way binary tree by computing its first three levels in every group.
static inline float mi_h3_sum(float partial, threadgroup float* scratch, uint tid, uint lane) {
    scratch[tid] = partial;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float a = scratch[lane] + scratch[lane + 128];
    float b = scratch[lane + 32] + scratch[lane + 160];
    float c = scratch[lane + 64] + scratch[lane + 192];
    float d = scratch[lane + 96] + scratch[lane + 224];
    float sum = (a + c) + (b + d);
    for (ushort stride = 16; stride; stride >>= 1) sum += simd_shuffle_down(sum, stride);
    return simd_broadcast_first(sum);
}

// MLX binds small inputs through the constant address space.
template <uint W, typename Residual, typename Branch, typename Gate, typename Weight, typename Mod>
static inline void mi_h3_adaln(
        Residual residual, Branch branch, Gate gate, Weight weight, Mod shift, Mod scale,
        device bfloat* gated_out, thread bfloat* values, threadgroup float* scratch,
        float eps, uint tid, uint lane) {
    float partial = 0.0f;
    #pragma unroll
    for (uint i = 0; i < (W + 255) / 256; ++i) {
        const uint col = tid + i * 256;
        if (col < W) {
            const bfloat y = bfloat(float(residual[col]) + float(branch[col]) * float(gate[col]));
            values[i] = y;
            gated_out[col] = y;
            partial = fma(float(y), float(y), partial);
        }
    }
    const float inv = rsqrt(mi_h3_sum(partial, scratch, tid, lane) / float(W) + eps);
    #pragma unroll
    for (uint i = 0; i < (W + 255) / 256; ++i) {
        const uint col = tid + i * 256;
        if (col < W) {
            const float norm = float(values[i]) * inv * float(weight[col]);
            values[i] = bfloat(norm * (1.0f + float(scale[col])) + float(shift[col]));
        }
    }
}
