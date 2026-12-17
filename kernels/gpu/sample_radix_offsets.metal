// One threadgroup per digit. Each lane scans up to four adjacent blocks.
    constexpr uint ITEMS = (BLOCKS + 255) / 256;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const size_t bin = size_t(threadgroup_position_in_grid.y) * 256 + threadgroup_position_in_grid.x;
    const uint first = tid * ITEMS;
    uint before[ITEMS];
    uint n = 0;
    for (uint i = 0; i < ITEMS; ++i) {
        before[i] = n;
        if (first + i < BLOCKS) n += histogram[bin * BLOCKS + first + i];
    }
    threadgroup uint scratch[8];
    const uint prefix = mi_sample_scan(n, sg, lane, scratch);
    if (tid == 255) totals[bin] = prefix + n;
    for (uint i = 0; i < ITEMS; ++i) {
        if (first + i < BLOCKS) offsets[bin * BLOCKS + first + i] = prefix + before[i];
    }
