// One group per 2048 logits. Find a top-k cutoff by radix selection, then
// compact in token order so the final stable sort resolves all ties by ID.
    const uint r = threadgroup_position_in_grid.y;
    const uint block = threadgroup_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint first = block * 2048u + tid * 8u;
    const auto row = x + size_t(r) * N;
    float values[8];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 8; ++i) {
        const float z = first + i < N ? float(row[first + i]) : -INFINITY;
        values[i] = metal::isfinite(z) ? z : -INFINITY;
    }
#ifdef MI_TOPK_MASS
    // Each SIMD group already owns 256 consecutive logits. Emit one
    // max/sum pair without another read or a threadgroup barrier.
    float high = -INFINITY;
    for (uint i = 0; i < 8; ++i) high = metal::max(high, values[i]);
    high = simd_max(high);
    float local = 0.0f;
    for (uint i = 0; i < 8; ++i) {
        if (metal::isfinite(values[i]))
            local += metal::fast::exp((values[i] - high) * params_f[0]);
    }
    const float total = simd_sum(local);
    if (lane == 0) {
        const size_t index = (size_t(r) * ((N + 2047u) / 2048u) + block) * 8 + sg;
        partials[2 * index] = high;
        partials[2 * index + 1] = total;
    }
#endif
    threadgroup MITopkScratch scratch;
    const uint2 slots = mi_topk_slots<8>(values, K, sg, lane, scratch);
    size_t dst = (size_t(r) * ((N + 2047u) / 2048u) + block) * K + slots.x;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 8; ++i) {
        if (slots.y & (1u << i)) {
            scores[dst] = -values[i];
            ids[dst++] = first + i;
        }
    }
