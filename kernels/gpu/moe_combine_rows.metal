    const uint j = thread_position_in_grid.x * VEC;
    const uint t = thread_position_in_grid.y;
    if (j >= HD) {
        return;
    }
    float acc[VEC];
    for (int e = 0; e < VEC; ++e) {
        acc[e] = 0.0f;
    }
    for (int k = 0; k < TOPK; ++k) {
        const uint pair = t * TOPK + k;
        float w = weights[pair];
        if (HAS_S2) {
            const float s2 = static_cast<float>(gs[inds[pair]]) * static_cast<float>(c[0]);
            w = w * s2;
        }
        const size_t offset = (size_t)pair * HD + j;
        for (int e = 0; e < VEC; ++e) {
            const float prod = static_cast<float>(z[offset + e]) * w;
            acc[e] = acc[e] + prod;
        }
    }
    device T* o = out + (size_t)t * HD + j;
    for (int e = 0; e < VEC; ++e) {
        o[e] = static_cast<T>(acc[e]);
    }
