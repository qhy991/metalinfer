// Merge FP32 online-softmax partials without a second pass over the pages.
// A single SIMD group handles each (batch, head). A zero mass marks an
// empty stripe, including all stripes when the context is empty.
    constexpr uint WIDTH = HEAD_DIM / 32;
    const uint lane = thread_index_in_simdgroup;
    const size_t head = size_t(threadgroup_position_in_grid.y) * HQ
                      + threadgroup_position_in_grid.x;
    const device float* row = partials + head * PARTS * (HEAD_DIM + 2);
    float peak = -INFINITY;
    for (uint p = lane; p < PARTS; p += 32) peak = max(peak, row[p]);
    peak = simd_max(peak);
    float denom = 0.0f;
    float acc[WIDTH] = {};
    for (uint p = 0; p < PARTS; ++p) {
        const float mass = row[PARTS + p];
        if (mass == 0.0f) continue;
        const float w = metal::exp(row[p] - peak);
        denom = fma(mass, w, denom);
        const device float* src = row + 2 * PARTS + p * HEAD_DIM + lane * WIDTH;
        for (uint i = 0; i < WIDTH; ++i) acc[i] = fma(w, src[i], acc[i]);
    }
    const float inv = denom > 0.0f ? 1.0f / denom : 0.0f;
    for (uint i = 0; i < WIDTH; ++i) {
        out[head * HEAD_DIM + lane * WIDTH + i] = T(acc[i] * inv);
    }
