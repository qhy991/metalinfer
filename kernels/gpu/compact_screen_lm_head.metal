// One BF16 hidden vector. Each SIMD group processes TM vocabulary rows.
// For each row, place the first 32 bits of every eight-code packet in
// one contiguous plane and append the remaining 0 or 8 bits per packet.
// The input sums and L2 norms for groups of 64 are shared across all rows.
    constexpr uint G = H / 64;
    constexpr uint WORDS = H * BITS / 32;
    constexpr uint MASK = (1u << BITS) - 1u;
    const uint lane = thread_index_in_simdgroup;
    const uint first = (thread_position_in_grid.x / 32) * TM;
    if (first >= V) return;
    const uint g = min(lane, G - 1);
    const float sx = lane < G ? sums[g] : 0.0f;
    const float nx = lane < G ? norms[g] : 0.0f;
    float sc[TM], acc[TM], bound[TM];
    #pragma unroll
    for (uint j = 0; j < TM; ++j) {
        uint i = min(first + j, uint(V - 1)) * G + g;
        sc[j] = float(scales[i]);
        acc[j] = float(biases[i]) * sx;
        bound[j] = float(errors[i]) * nx;
    }
    #pragma unroll
    for (uint t = 0; t < H / 256; ++t) {
        const uint p = t * 32 + lane;
        const device bfloat4* vec = (const device bfloat4*)(x + p * 8);
        const float4 x0 = float4(vec[0]);
        const float4 x1 = float4(vec[1]);
        #pragma unroll
        for (uint j = 0; j < TM; ++j) {
            const device uint* row = codes + min(first + j, uint(V - 1)) * WORDS;
            const uint lo = row[p];
            uint hi = 0;
            if constexpr (BITS == 5) hi = ((const device uchar*)(row + H / 8))[p];
            float q[8];
            #pragma unroll
            for (uint k = 0; k < 8; ++k) {
                const uint off = k * BITS;
                uint word = off < 32 ? lo >> off : hi >> (off - 32);
                if (off < 32 && off + BITS > 32) word |= hi << (32 - off);
                q[k] = float(word & MASK);
            }
            const float d = dot(x0, float4(q[0], q[1], q[2], q[3]))
                          + dot(x1, float4(q[4], q[5], q[6], q[7]));
            acc[j] += d * simd_shuffle(sc[j], p / 8);
        }
    }
    #pragma unroll
    for (uint j = 0; j < TM; ++j) {
        const float score = simd_sum(acc[j]);
        const float radius = simd_sum(bound[j]);
        if (lane == 0 && first + j < V) {
            estimate[first + j] = score;
            upper[first + j] = score + radius;
        }
    }
