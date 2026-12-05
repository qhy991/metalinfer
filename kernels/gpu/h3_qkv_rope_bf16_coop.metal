// Adapted from h3-metal (MIT), Copyright (c) 2026 Salvatore Sanfilippo; see NOTICE.
// Cooperative BF16 QKV split + per-head Q/K RMSNorm + split-half RoPE (4 heads/TG, D=128).
    constexpr uint WIDTH = 128;
    constexpr uint HEADS_PER_GROUP = 4;
    const uint lane = thread_index_in_simdgroup;
    const uint simdgroup = simdgroup_index_in_threadgroup;
    const uint head = threadgroup_position_in_grid.x * HEADS_PER_GROUP + simdgroup;
    const uint row = threadgroup_position_in_grid.y;
    if (head >= uint(HEADS) || row >= uint(SEQ)) return;
    const float eps_v = eps[0];
    const uint inner = uint(HEADS) * WIDTH;
    const uint row_base = row * inner * 3u;
    uint q_base = row_base + head * WIDTH;
    uint k_base = q_base + inner;
    uint v_base = q_base + inner * 2u;
    if (GROUPED) {
        q_base = row_base + head * WIDTH * 3u;
        k_base = q_base + WIDTH;
        v_base = k_base + WIDTH;
    }

    threadgroup bfloat q_values[HEADS_PER_GROUP * WIDTH];
    threadgroup bfloat k_values[HEADS_PER_GROUP * WIDTH];
    const uint cache_base = simdgroup * WIDTH;
    for (uint dimension = lane; dimension < WIDTH; dimension += 32u) {
        q_values[cache_base + dimension] = qkv[q_base + dimension];
        k_values[cache_base + dimension] = qkv[k_base + dimension];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float q_inverse[HEADS_PER_GROUP];
    threadgroup float k_inverse[HEADS_PER_GROUP];
    if (lane == 0u) {
        float q_sum = 0.0f;
        float k_sum = 0.0f;
        for (uint dimension = 0u; dimension < WIDTH; dimension++) {
            const float q_element = static_cast<float>(q_values[cache_base + dimension]);
            const float k_element = static_cast<float>(k_values[cache_base + dimension]);
            q_sum = fma(q_element, q_element, q_sum);
            k_sum = fma(k_element, k_element, k_sum);
        }
        q_inverse[simdgroup] = rsqrt(q_sum / float(WIDTH) + eps_v);
        k_inverse[simdgroup] = rsqrt(k_sum / float(WIDTH) + eps_v);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint dimension = lane; dimension < WIDTH; dimension += 32u) {
        float q0 = static_cast<float>(q_values[cache_base + dimension]) *
                   q_inverse[simdgroup] *
                   static_cast<float>(q_weight[dimension]);
        float k0 = static_cast<float>(k_values[cache_base + dimension]) *
                   k_inverse[simdgroup] *
                   static_cast<float>(k_weight[dimension]);
        if (dimension < uint(ROPE_HALF)) {
            const uint pair = dimension + uint(ROPE_HALF);
            const float q1 = static_cast<float>(q_values[cache_base + pair]) *
                             q_inverse[simdgroup] *
                             static_cast<float>(q_weight[pair]);
            const float k1 = static_cast<float>(k_values[cache_base + pair]) *
                             k_inverse[simdgroup] *
                             static_cast<float>(k_weight[pair]);
            const float c = static_cast<float>(rope_cos[row * uint(ROPE_HALF) + dimension]);
            const float s = static_cast<float>(rope_sin[row * uint(ROPE_HALF) + dimension]);
            q0 = q0 * c - q1 * s;
            k0 = k0 * c - k1 * s;
        } else if (dimension < uint(ROPE_HALF) * 2u) {
            const uint pair = dimension - uint(ROPE_HALF);
            const float q1 = static_cast<float>(q_values[cache_base + pair]) *
                             q_inverse[simdgroup] *
                             static_cast<float>(q_weight[pair]);
            const float k1 = static_cast<float>(k_values[cache_base + pair]) *
                             k_inverse[simdgroup] *
                             static_cast<float>(k_weight[pair]);
            const float c = static_cast<float>(rope_cos[row * uint(ROPE_HALF) + pair]);
            const float s = static_cast<float>(rope_sin[row * uint(ROPE_HALF) + pair]);
            q0 = q0 * c + q1 * s;
            k0 = k0 * c + k1 * s;
        }
        const uint output_index = (row * uint(HEADS) + head) * WIDTH + dimension;
        query[output_index] = static_cast<bfloat>(q0);
        key[output_index] = static_cast<bfloat>(k0);
        value[output_index] = qkv[v_base + dimension];
    }
