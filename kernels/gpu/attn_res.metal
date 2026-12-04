    constexpr uint NS = 3;
    uint row = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    size_t base = (size_t)row * H;
    float acc[NS * Q];
    for (uint i = 0; i < NS * Q; ++i) acc[i] = 0.0f;
    for (uint h = tid; h < H; h += TG) {
        float s0 = b0[base + h];
        float s1 = b1[base + h];
        float s2 = p[base + h];
        for (uint qi = 0; qi < Q; ++qi) {
            float qv = query[qi * H + h];
        acc[0 * Q + qi] += s0 * qv;
        acc[1 * Q + qi] += s1 * qv;
        acc[2 * Q + qi] += s2 * qv;
        }
    }
    threadgroup float red[NS * Q][TG / 32];
    for (uint i = 0; i < NS * Q; ++i) {
        float v = simd_sum(acc[i]);
        if (lane == 0) red[i][sg] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float w[NS * Q];
    for (uint i = 0; i < NS * Q; ++i) {
        float t = 0.0f;
        for (uint j = 0; j < TG / 32; ++j) t += red[i][j];
        w[i] = t * scale[0];
    }
    for (uint qi = 0; qi < Q; ++qi) {
        float m = -INFINITY;
        for (uint n = 0; n < NS; ++n) m = max(m, w[n * Q + qi]);
        float z = 0.0f;
        for (uint n = 0; n < NS; ++n) {
            w[n * Q + qi] = metal::exp(w[n * Q + qi] - m);
            z += w[n * Q + qi];
        }
        for (uint n = 0; n < NS; ++n) w[n * Q + qi] /= z;
    }
    for (uint h = tid; h < H; h += TG) {
        float s0 = b0[base + h];
        float s1 = b1[base + h];
        float s2 = p[base + h];
        for (uint qi = 0; qi < Q; ++qi) {
            out[((size_t)row * Q + qi) * H + h] = w[0 * Q + qi] * s0 + w[1 * Q + qi] * s1 + w[2 * Q + qi] * s2;
        }
    }
