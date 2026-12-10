
    constexpr int N_READS = 4;
    constexpr int SIMD_SIZE = 32;
    const uint g = threadgroup_position_in_grid.y;
    const uint lid = thread_index_in_threadgroup;
    const uint simd_lane_id = thread_index_in_simdgroup;
    const uint simd_group_id = simdgroup_index_in_threadgroup;

    threadgroup float local_inv_mean[1];
    threadgroup float local_sums[SIMD_SIZE];

    float acc = 0.0f;
    float thread_x[N_READS];
    const size_t row_base = (size_t)g * HH;
    const uint k0 = lid * N_READS;
    const float gt = float(gte[g]);

    #pragma unroll
    for (int i = 0; i < N_READS; ++i) {
        const uint k = k0 + i;
        const float hf = float(hin[row_base + k]);
        const bfloat16_t prod = bfloat16_t(float(brn[k]) * gt);
        const bfloat16_t wr = bfloat16_t(hf + float(prod));
        won[row_base + k] = wr;
        thread_x[i] = float(wr);
        acc += thread_x[i] * thread_x[i];
    }
    acc = simd_sum(acc);
    if (simd_group_id == 0) {
        local_sums[simd_lane_id] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_lane_id == 0) {
        local_sums[simd_group_id] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_group_id == 0) {
        acc = simd_sum(local_sums[simd_lane_id]);
        if (simd_lane_id == 0) {
            local_inv_mean[0] = metal::precise::rsqrt(acc / uint(HH) + eps[0]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv = local_inv_mean[0];
    #pragma unroll
    for (int i = 0; i < N_READS; ++i) {
        const uint k = k0 + i;
        const float r = 1.0f * (thread_x[i] * inv);
        normed[row_base + k] = bfloat16_t(r * scl[row_base + k]);
    }
