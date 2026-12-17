// The scalar dependency between consecutive 32-rank blocks is intentional.
// A parallel tree scan can move the first token crossing the cutoff.
    const uint r = threadgroup_position_in_grid.y;
    const uint lane = thread_index_in_simdgroup;
    const size_t row = size_t(r) * GROUPS;
    float mass = 0.0f;
    for (uint i = 0; i < GROUPS; i += 32) {
        const uint j = i + lane;
        const float total = j < GROUPS ? sums[row + j] : 0.0f;
        float before = 0.0f;
        #pragma clang loop unroll(full)
        for (uint k = 0; k < 32; ++k) {
            if (lane == k) before = mass;
            mass += simd_shuffle(total, k);
        }
        if (j < GROUPS) prefix[row + j] = before;
    }
