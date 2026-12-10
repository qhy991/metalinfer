
    constexpr int SIMD_SIZE = 32;
    constexpr int N_READS = 4;
    const uint axis_size = D;
    const uint lid = thread_position_in_threadgroup.x;
    const uint simd_lane_id = thread_index_in_simdgroup;
    const uint simd_group_id = simdgroup_index_in_threadgroup;
    const int h = threadgroup_position_in_grid.x;
    const int t = threadgroup_position_in_grid.y;
    const int q_len = threadgroups_per_grid.y;
    const bool is_q = h < QH;

    threadgroup float local_inv_mean[1];
    threadgroup float local_sums[SIMD_SIZE];
    threadgroup T normed[D];

    const device T* x = is_q
        ? q_proj + (size_t)t * (QH * 2 * D) + h * 2 * D
        : k_proj + (size_t)t * (KH * D) + (h - QH) * D;
    const device float* w = is_q ? q_scale : k_scale;

    // mx.fast.rms_norm on the FP32 cast of the projection.
    float acc = 0;
    float thread_x[N_READS];
    x += lid * N_READS;
    w += lid * N_READS;
    for (int i = 0; i < N_READS; i++) {
        thread_x[i] = static_cast<float>(x[i]);
        acc += thread_x[i] * thread_x[i];
    }
    acc = simd_sum(acc);
    if (simd_group_id == 0) {
        local_sums[simd_lane_id] = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_lane_id == 0) {
        local_sums[simd_group_id] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_group_id == 0) {
        acc = simd_sum(local_sums[simd_lane_id]);
        if (simd_lane_id == 0) {
            local_inv_mean[0] = metal::precise::rsqrt(acc / axis_size + eps[0]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = 0; i < N_READS; i++) {
        // The FP32 norm output, then its cast back to the activation dtype.
        const float y = w[i] * static_cast<float>(thread_x[i] * local_inv_mean[0]);
        normed[lid * N_READS + i] = static_cast<T>(y);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // mlx-vlm's MRoPE kernel over [1, heads, q_len, D].
    const int half_dim = ROT / 2;
    device T* x_out = is_q
        ? queries + ((size_t)h * q_len + t) * D
        : keys + ((size_t)(h - QH) * q_len + t) * D;
    for (int slot = int(lid); slot < half_dim + D - ROT; slot += 64) {
        if (slot >= half_dim) {
            const int pass_d = ROT + slot - half_dim;
            x_out[pass_d] = normed[pass_d];
            continue;
        }
        int freq_idx = slot;
        int d = freq_idx;
        int pair_d = d + half_dim;
        // POS_NDIM is a template argument, not a macro, so #if cannot test it.
        const int axis = POS_NDIM == 3 ? int(position_selector[freq_idx]) : 0;
        float pos = static_cast<float>(position_ids[axis * q_len + t]);
        float angle = pos * static_cast<float>(inv_freq[freq_idx]);
        if (rope_scale[0] != 1.0f) {
            // YaRN runs mlx-vlm's eager MRoPE instead: precise cos/sin times
            // the attention scaling, rounded to T, then T arithmetic with
            // each product rounded (MLX does not contract it into an fma).
#pragma clang fp contract(off)
            const T c = static_cast<T>(metal::precise::cos(angle) * rope_scale[0]);
            const T s = static_cast<T>(metal::precise::sin(angle) * rope_scale[0]);
            const T xv = normed[d];
            const T xp = normed[pair_d];
            x_out[d] = xv * c + (-xp) * s;
            x_out[pair_d] = xp * c + xv * s;
            continue;
        }
        float c = metal::cos(angle);
        float s = metal::sin(angle);
        float xv = static_cast<float>(normed[d]);
        float xp = static_cast<float>(normed[pair_d]);
        x_out[d] = static_cast<T>(xv * c - xp * s);
        x_out[pair_d] = static_cast<T>(xp * c + xv * s);
    }
