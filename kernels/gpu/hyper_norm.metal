// The hyper-connection read's grouped RMSNorm, one threadgroup per stream.
//
// Exact transcription of MLX rms_single_row<float, 4> (NT=512, 16 simdgroups,
// 4 consecutive elements per thread, default FP contraction):
//
//   let f32x = x.cast(F32).reshape([1, 1, groups, width])?;
//   let normalized = f32x.fast_rms_norm_unweighted(eps)?;
//   let scale = weight.reshape([groups, width])?;
//   normalized.mul(&scale)?.reshape(x.shape())?.cast(x.dtype())?
//
// `weight` arrives already carrying `1 + w` in FP32, so it is a plain FP32
// multiply here and rounds to BF16 once at the end.
//
// MI_HYPER_INJECT adds branch [rows,2048] and gates [rows,4]. It
// also returns the updated BF16 residual for the next sublayer.
    constexpr int SIMD_SIZE = 32;
    constexpr int N_READS = 4;
    constexpr int STREAM = 2048;
    const uint stream = threadgroup_position_in_grid.x;
    const uint lid = thread_index_in_threadgroup;
    const uint simd_lane_id = thread_index_in_simdgroup;
    const uint simd_group_id = simdgroup_index_in_threadgroup;
    threadgroup float local_inv_rms[1];
    threadgroup float local_sums[16];
    const size_t param = size_t(stream) * STREAM + size_t(lid) * N_READS;
    const uint row = threadgroup_position_in_grid.y;
    const size_t base = size_t(row) * threadgroups_per_grid.x * STREAM + param;
#ifdef MI_HYPER_INJECT
    const size_t src = size_t(row) * STREAM + size_t(lid) * N_READS;
    const T gate = gates[row * 4 + stream];
#endif
    float values[N_READS];
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < N_READS; ++i) {
#ifdef MI_HYPER_INJECT
        {
            #pragma clang fp contract(off)
            const T delta = gate * branch[src + i];
            const T sum = x[base + i] + delta;
            residual[base + i] = sum;
            values[i] = float(sum);
        }
#else
        values[i] = float(x[base + i]);
#endif
        acc += values[i] * values[i];
    }
    acc = simd_sum(acc);
    if (simd_lane_id == 0u) local_sums[simd_group_id] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_group_id == 0u) {
        acc = simd_sum(simd_lane_id < 16u ? local_sums[simd_lane_id] : 0.0f);
        if (simd_lane_id == 0u) {
            local_inv_rms[0] = metal::precise::rsqrt(acc / uint(STREAM) + eps[0]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = local_inv_rms[0];
#pragma unroll
    for (int i = 0; i < N_READS; ++i) {
        const float r = 1.0f * (values[i] * inv);
        normed[base + i] = static_cast<T>(r * scale[param + i]);
    }
