#ifndef MI_ATTN_BLOCKS
#define MI_ATTN_BLOCKS 2
#endif
#if MI_ATTN_BLOCKS == 1
#define MI_ATTN_VALUES(index) {b0[index], p[index]}
#elif MI_ATTN_BLOCKS == 2
#define MI_ATTN_VALUES(index) {b0[index], b1[index], p[index]}
#elif MI_ATTN_BLOCKS == 3
#define MI_ATTN_VALUES(index) {b0[index], b1[index], b2[index], p[index]}
#elif MI_ATTN_BLOCKS == 4
#define MI_ATTN_VALUES(index) {b0[index], b1[index], b2[index], b3[index], p[index]}
#else
#error Unsupported attention residual block count
#endif
    constexpr uint NS = MI_ATTN_BLOCKS + 1;
    uint row = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    size_t base = (size_t)row * H;
    float acc[NS * Q];
    for (uint i = 0; i < NS * Q; ++i) acc[i] = 0.0f;
#if defined(MI_ATTN_CACHE)
    static_assert(H % TG == 0, "cached attention residual requires full tiles");
    constexpr uint tiles = H / TG;
    float cached[tiles][NS];
    float queries[tiles][Q];
    for (uint tile = 0; tile < tiles; ++tile) {
        uint offset = tid + tile * TG;
        const float loaded[NS] = MI_ATTN_VALUES(base + offset);
        for (uint src = 0; src < NS; ++src) cached[tile][src] = loaded[src];
        for (uint qi = 0; qi < Q; ++qi) queries[tile][qi] = query[qi * H + offset];
    }
    for (uint tile = 0; tile < tiles; ++tile) {
        for (uint qi = 0; qi < Q; ++qi) {
            for (uint src = 0; src < NS; ++src) {
                acc[src * Q + qi] += cached[tile][src] * queries[tile][qi];
            }
        }
    }
#else
    for (uint h = tid; h < H; h += TG) {
        const float values[NS] = MI_ATTN_VALUES(base + h);
        for (uint qi = 0; qi < Q; ++qi) {
            float qv = query[qi * H + h];
            for (uint src = 0; src < NS; ++src) {
                acc[src * Q + qi] += values[src] * qv;
            }
        }
    }
#endif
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
#if defined(MI_ATTN_CACHE)
        const thread float* values = cached[h / TG];
#else
        const float values[NS] = MI_ATTN_VALUES(base + h);
#endif
        for (uint qi = 0; qi < Q; ++qi) {
            out[((size_t)row * Q + qi) * H + h] =
                w[qi] * values[0] + w[Q + qi] * values[1]
#if MI_ATTN_BLOCKS >= 2
                + w[2 * Q + qi] * values[2]
#endif
#if MI_ATTN_BLOCKS >= 3
                + w[3 * Q + qi] * values[3]
#endif
#if MI_ATTN_BLOCKS >= 4
                + w[4 * Q + qi] * values[4]
#endif
                ;
        }
    }
#undef MI_ATTN_VALUES
