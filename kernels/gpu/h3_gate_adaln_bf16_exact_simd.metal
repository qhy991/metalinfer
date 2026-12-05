// Adapted from h3-metal (MIT), Copyright (c) 2026 Salvatore Sanfilippo; see NOTICE.
// Fused BF16 residual gate + exact 256-way SIMD-shuffle RMSNorm + AdaLN modulation.
// Preserves the gate's BF16 rounding boundary in threadgroup memory (no global round-trip).
    const uint row = threadgroup_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x;
    const uint threads = threads_per_threadgroup.x;
    if (row >= uint(ROWS)) return;
    threadgroup float reductions[256];
    threadgroup bfloat gated_values[WIDTH];
    const uint base = row_map[row] * uint(SLOTS) * uint(WIDTH);
    const float eps_v = eps[0];
    float local_sum = 0.0f;
    for (uint column = tid; column < uint(WIDTH); column += threads) {
        const uint index = row * uint(WIDTH) + column;
        const float gate = static_cast<float>(
            gate_modulation[base + uint(GATE_SLOT) * uint(WIDTH) + column]);
        const bfloat gated = static_cast<bfloat>(
            static_cast<float>(residual[index]) +
            static_cast<float>(branch[index]) * gate);
        gated_residual[index] = gated;
        gated_values[column] = gated;
        const float value = static_cast<float>(gated);
        local_sum = fma(value, value, local_sum);
    }
    reductions[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = threads / 2; stride >= 32; stride >>= 1) {
        if (tid < stride) reductions[tid] += reductions[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid < 32) {
        float sum = reductions[tid];
        for (uint stride = 16; stride; stride >>= 1) {
            float partner = simd_shuffle_down(sum, stride);
            if (tid < stride) sum += partner;
        }
        if (tid == 0)
            reductions[0] = rsqrt(sum / float(WIDTH) + eps_v);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inverse = reductions[0];
    for (uint column = tid; column < uint(WIDTH); column += threads) {
        const float normalized = static_cast<float>(gated_values[column]) * inverse *
            static_cast<float>(weight[column]);
        const float shift = static_cast<float>(
            norm_modulation[base + uint(SHIFT_SLOT) * uint(WIDTH) + column]);
        const float scale = static_cast<float>(
            norm_modulation[base + uint(SCALE_SLOT) * uint(WIDTH) + column]);
        output[row * uint(WIDTH) + column] =
            static_cast<bfloat>(normalized * (1.0f + scale) + shift);
    }
