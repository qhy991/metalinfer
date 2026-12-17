// The learned correction affects selection only. Normalization uses
// the uncorrected FP32 sigmoid scores of the chosen experts.
    constexpr uint WIDTH = (NE + 31) / 32;
    const uint lane = thread_index_in_simdgroup;
    const uint row = threadgroup_position_in_grid.y;
    float values[WIDTH], probs[WIDTH];
    for (uint j = 0; j < WIDTH; ++j) {
        const uint i = j * 32 + lane;
        const float x = i < NE ? float(logits[size_t(row) * NE + i]) : 0.0f;
        const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
        probs[j] = x < 0.0f ? y : 1.0f - y;
        values[j] = i < NE ? probs[j] + correction[i] : -INFINITY;
    }
    float score = 0.0f;
    float total = 0.0f;
    for (uint rank = 0; rank < K; ++rank) {
        float best;
        const uint winner = mi_router_pop<NE>(values, lane, best);
        const float probability = simd_shuffle(probs[min(winner / 32, WIDTH - 1)], ushort(winner % 32));
        // MLX sums these short rows in rank order. The lookup already
        // broadcasts each score to all lanes, so no SIMD sum is needed.
        total += probability;
        if (lane == rank) {
            indices[size_t(row) * K + rank] = winner;
            score = probability;
        }
    }
    if (lane < K) scores[size_t(row) * K + lane] = (score / (total + 1e-20f)) * scale[0];
