// One threadgroup per row. Every lane owns consecutive blocks, so the
// shared radix selector breaks ties in increasing absolute token order.
    const uint row = threadgroup_position_in_grid.y;
    const uint tid = thread_position_in_threadgroup.x;
    const uint n = uint(scores_shape[1]);
    const uint first = tid * ITEMS;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const size_t base = size_t(row) * (size_t(n) * 4 + TAIL);
    float values[ITEMS];
    uint count = 0;
    #pragma clang loop unroll(full)
    for (uint j = 0; j < ITEMS; ++j) {
        const uint i = first + j;
        const float s = i < n ? scores[size_t(row) * n + i] : -INFINITY;
        const bool valid = metal::isfinite(s) && s > -FLT_MAX;
        values[j] = valid ? s : -INFINITY;
        count += valid;
    }
    // Early causal rows often fit the budget. Count once, then bypass
    // all selection passes when every complete block can be retained.
    threadgroup uint valid_counts[GROUPS];
    count = simd_sum(count);
    if constexpr (GROUPS > 1) {
        if (lane == 0) valid_counts[sg] = count;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        count = simd_sum(lane < GROUPS ? valid_counts[lane] : 0u);
    }
    threadgroup MIRadixScratch<GROUPS> scratch;
    const uint bits = K >= count ? ~0u : mi_topk_slots<ITEMS>(values, K, sg, lane, scratch).y;
    #pragma clang loop unroll(full)
    for (uint j = 0; j < ITEMS; ++j) {
        const uint i = first + j;
        if (i < n) {
            const bool keep = ((bits >> j) & 1u) && metal::isfinite(values[j]);
            for (uint r = 0; r < 4; ++r) mask[base + 4 * i + r] = keep;
        }
    }
    if (tid < TAIL) mask[base + 4 * n + tid] = true;
