// One SIMD group per row. Select finite logits in descending order,
// breaking exact ties by ascending expert ID. Softmax over the selected
// logits equals the renormalized probabilities of those experts.
    constexpr uint WIDTH = (NE + 31) / 32;
    const uint lane = thread_index_in_simdgroup;
    const uint row = threadgroup_position_in_grid.y;
    float values[WIDTH];
    for (uint j = 0; j < WIDTH; ++j) {
        uint i = j * 32 + lane;
        values[j] = i < NE ? float(logits[size_t(row) * NE + i]) : -INFINITY;
    }
    float first = 0.0f;
    float numerator = 0.0f;
    float partial = 0.0f;
    for (uint rank = 0; rank < K; ++rank) {
        float best;
        const uint winner = mi_router_pop<NE>(values, lane, best);
        if (rank == 0) first = best;
        // Match MLX softmax_single_row: four adjacent exponents per
        // lane, then SIMD sum and one reciprocal for the whole row.
        const float probability = metal::fast::exp(best - first);
        if (lane == rank / 4) partial += probability;
        if (lane == rank) {
            indices[size_t(row) * K + rank] = winner;
            numerator = probability;
        }
    }
    const float inv = 1.0f / simd_sum(partial);
    if (lane < K) scores[size_t(row) * K + lane] = bfloat(numerator * inv);
