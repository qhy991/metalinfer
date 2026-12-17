// H3 layouts from h3-metal (MIT, see NOTICE). Keep MLX's BF16 rounding
// before the norm weight multiplication and again before FP32 rotation.
// Four contiguous dimensions per lane, one SIMD group per head.
    constexpr uint D = 128;
    constexpr uint HALF = ROPE_HALF;
    const uint head = threadgroup_position_in_grid.x * 4 + simdgroup_index_in_threadgroup;
    const uint row = threadgroup_position_in_grid.y;
    if (head >= uint(HEADS) || row >= uint(SEQ)) return;
    const uint start = thread_index_in_simdgroup * 4;
    const size_t offset = (size_t(row) * HEADS + head) * D;
    const size_t q_base = GROUPED ? offset * 3 : (size_t(row) * HEADS * 3 + head) * D;
    const uint stride = GROUPED ? D : HEADS * D;
    float2 raw[4];
    float2 squares = 0.0f;
    for (uint i = 0; i < 4; ++i) {
        const size_t at = q_base + start + i;
        raw[i] = float2(float(qkv[at]), float(qkv[at + stride]));
        squares += raw[i] * raw[i];
        value[offset + start + i] = qkv[at + 2 * stride];
    }
    const float2 inv = metal::precise::rsqrt(simd_sum(squares) / float(D) + eps[0]);
    for (uint i = 0; i < 4; ++i) {
        const uint c = start + i;
        const bfloat q = bfloat(raw[i].x * inv.x) * q_weight[c];
        const bfloat k = bfloat(raw[i].y * inv.y) * k_weight[c];
        float2 y = float2(float(q), float(k));
        // Keep the shuffle uniform even for partial rotations. HALF is a
        // multiple of four, so the partner occupies the same register.
        const uint partner = c < HALF ? c + HALF : c - HALF;
        const float2 other = simd_shuffle(y, ushort(partner / 4));
        if (c < 2 * HALF) {
            const size_t idx = size_t(row) * HALF + c % HALF;
            const float cosine = float(rope_cos[idx]);
            const float sine = float(rope_sin[idx]);
            y = c < HALF ? y * cosine - other * sine : y * cosine + other * sine;
        }
        query[offset + c] = bfloat(y.x);
        key[offset + c] = bfloat(y.y);
    }
