// Four SIMD groups prepare a head each and share the rotated queries.
// Each then scores a complete compressed key using all four query heads.
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint b = threadgroup_position_in_grid.x * 4 + sg;
    threadgroup float4 query[4][32];
    bfloat y[4];
    mi_qsa_rotate<128>(q_raw + sg * 128, q_scale, positions[0], inv_freq, eps[0], lane, y);
    query[sg][lane] = float4(y[0], y[1], y[2], y[3]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (b >= uint(pooled_keys_shape[0])) return;
    const auto src = pooled_keys + size_t(b) * 128 + lane * 4;
    const float4 key = float4(src[0], src[1], src[2], src[3]);
    float total = 0.0f;
    for (uint h = 0; h < 4; ++h) {
        const float value = simd_sum(dot(query[h][lane], key));
        total += max(value, 0.0f);
    }
    if (lane == 0) scores[b] = total / sqrt(128.0f);
