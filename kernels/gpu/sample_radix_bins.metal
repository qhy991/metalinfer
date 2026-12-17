// Stable counting sort on one byte of a score. A SIMD ballot
// per bit identifies all equal digits without contended atomic counters.
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint block = threadgroup_position_in_grid.x;
    const uint row = threadgroup_position_in_grid.y;
    const uint i = block * 256 + tid;
    const size_t start = size_t(row) * N;
    uint digit = 0;
    if (i < N) {
        const uint token = PASS ? order[start + i] : i;
        const uint key = mi_radix_key(x[start + token]);
        digit = (key >> (8 * PASS)) & 255u;
    }
    threadgroup uint counts[256][8];
    for (uint b = 0; b < 8; ++b) counts[tid][b] = 0;
    uint matching = uint(uint64_t(simd_ballot(i < N)));
    for (uint bit = 1; bit < 256; bit <<= 1) {
        const bool one = (digit & bit) != 0;
        const uint mask = uint(uint64_t(simd_ballot(one)));
        matching &= one ? mask : ~mask;
    }
    const uint local = popcount(matching & ((1u << lane) - 1u));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (i < N && local == 0) counts[digit][sg] = popcount(matching);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint total = 0;
    for (uint b = 0; b < 8; ++b) {
        const uint n = counts[tid][b];
        counts[tid][b] = total;
        total += n;
    }
    histogram[(size_t(row) * 256 + tid) * BLOCKS + block] = total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (i < N) ranks[start + i] = (digit << 8) | (counts[digit][sg] + local);
