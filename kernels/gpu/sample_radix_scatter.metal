// Each pass permutes the previous IDs, preserving token order for ties.
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint block = threadgroup_position_in_grid.x;
    const uint row = threadgroup_position_in_grid.y;
    const uint i = block * 256 + tid;
    const size_t start = size_t(row) * N;
    threadgroup uint bases[256];
    threadgroup uint scratch[8];
    bases[tid] = mi_sample_scan(totals[size_t(row) * 256 + tid], sg, lane, scratch);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (i < N) {
        const uint rank = ranks[start + i];
        const uint digit = rank >> 8;
        const uint prior = offsets[(size_t(row) * 256 + digit) * BLOCKS + block];
        ids[start + bases[digit] + prior + (rank & 255u)] = PASS ? order[start + i] : i;
    }
