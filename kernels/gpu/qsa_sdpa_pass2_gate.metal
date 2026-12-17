// Merge 32-way tiles of partial softmax states. Vector transposes need
// two rounds of threadgroup storage for a 256-wide head.
    const uint head = threadgroup_position_in_grid.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const size_t first = size_t(head) * BLOCKS;
    threadgroup float4 tile[32][32];

    float maximum = Limits<float>::finite_min;
    for (uint i = lane; i < BLOCKS; i += 32) maximum = max(maximum, maxs[first + i]);
    maximum = simd_max(maximum);

    float total = 0.0f;
    float4 result[2] = {};
    for (uint b = 0; b < BLOCKS; b += 32) {
        const size_t index = first + b + lane;
        const float weight = fast::exp(maxs[index] - maximum);
        total += weight * sums[index];
        const float factor = simd_shuffle(weight, sg);
        const size_t at = (first + b + sg) * 256 + lane * 8;
        for (uint j = 0; j < 8; ++j)
            result[j / 4][j % 4] += factor * float(partials[at + j]);
    }
    total = simd_sum(total);

    for (uint i = 0; i < 2; ++i) {
        tile[lane][sg] = result[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        result[i] = simd_sum(tile[sg][lane]);
        if (i == 0) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0) {
        const size_t dst = size_t(head) * 256 + sg * 8;
        const size_t gate = size_t(head) * 512 + 256 + sg * 8;
        for (uint j = 0; j < 8; ++j) {
            const bfloat y = total == 0.0f ? bfloat(0) : bfloat(result[j / 4][j % 4] / total);
            out[dst + j] = y * mi_bf16_sigmoid(q_proj[gate + j]);
        }
    }
