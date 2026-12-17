// Selected BF16 and 128x128 block-scaled E4M3 expert projections.
// Match expanding weights to BF16 before the GEMV. Each lane processes
// four consecutive channels and reuses the weights for up to four hits.
template <uint K, uint N, uint TopK, uint Tile, bool SwiGLU, bool FP8, bool Direct,
          bool Vectorized = false>
struct MIExpertGemv {
    static_assert(K % 128 == 0 && N % 128 == 0 && 128 % Tile == 0, "invalid expert tile");

    template <typename W, typename S>
    static inline float4 weights(W w, S scales, size_t group) {
        if constexpr (FP8 && Vectorized) {
            // Work on two independent 16-bit fields in each word. Shift
            // E4M3 into the half exponent and mantissa, moving the sign
            // separately. A carry from magnitude 127 encodes NaN.
            constexpr uint mask = 0x007f007fu;
            constexpr uint sign = 0x00800080u;
            const uint bytes = as_type<uint>(uchar4(w[0], w[1], w[2], w[3]));
            const uint2 split = uint2(bytes, bytes >> 8);
            const uint2 magnitude = split & mask;
            const uint2 nan = (magnitude + 0x00010001u) & sign;
            const uint2 halves = ((magnitude | nan) << 7) | ((split & sign) << 8);
            const half4 h = as_type<half4>(halves).xzyw * half(256.0f);
            return float4(bfloat4(float4(h) * scales[group]));
        }
        float4 values;
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            if constexpr (FP8)
                values[i] = float(bfloat(EtDequantize<8>{}(w[i]) * scales[group]));
            else
                values[i] = float(w[i]);
        }
        return values;
    }

    template <uint Pairs, typename X, typename W, typename S>
    static inline void project(X x, W weight, S scales, W up, S up_scales, device bfloat* y,
                               uint expert, uint4 pairs, uint first, uint lane) {
        const size_t row = size_t(expert) * N + first;
        const size_t base = row * K;
        const size_t scale_base = (row / 128) * (K / 128);
        float2 acc[Pairs][Tile] = {};
        for (uint block = 0; block < K / 128; ++block) {
            const uint col = block * 128 + lane * 4;
            float4 input[Pairs];
            #pragma unroll
            for (uint p = 0; p < Pairs; ++p) {
                const uint i = SwiGLU ? pairs[p] / TopK : pairs[p];
                const size_t at = size_t(i) * K + col;
                for (uint t = 0; t < 4; ++t) input[p][t] = float(x[at + t]);
            }
            #pragma unroll
            for (uint r = 0; r < Tile; ++r) {
                const size_t at = base + r * K + col;
                const float4 w = weights(weight + at, scales, scale_base + block);
                float4 u;
                if constexpr (SwiGLU) u = weights(up + at, up_scales, scale_base + block);
                #pragma unroll
                for (uint p = 0; p < Pairs; ++p) {
                    for (uint t = 0; t < 4; ++t) {
                        acc[p][r].x += w[t] * input[p][t];
                        if constexpr (SwiGLU) acc[p][r].y += u[t] * input[p][t];
                    }
                }
            }
        }
        #pragma unroll
        for (uint p = 0; p < Pairs; ++p) {
            const size_t out = size_t(pairs[p]) * N + first;
            for (uint r = 0; r < Tile; ++r) {
                for (ushort step = 16; step; step >>= 1)
                    acc[p][r] += simd_shuffle_down(acc[p][r], step);
                if (lane == 0) {
                    const bfloat a = bfloat(acc[p][r].x);
                    if constexpr (SwiGLU) y[out + r] = (a * mi_bf16_sigmoid(a)) * bfloat(acc[p][r].y);
                    else y[out + r] = a;
                }
            }
        }
    }

    template <typename X, typename W, typename S, typename Routes>
    static inline void run(X x, W weight, S scales, W up, S up_scales, device bfloat* y,
                           Routes ids, uint experts, uint slot, uint first, uint lane) {
        const uint expert = ids[Direct ? slot : slot * 5];
        if (expert >= experts) {
            if constexpr (Direct) {
                if (lane == 0)
                    for (uint r = 0; r < Tile; ++r) y[size_t(slot) * N + first + r] = bfloat(0);
            }
            return;
        }
        if constexpr (Direct) {
            project<1>(x, weight, scales, up, up_scales, y, expert, uint4(slot), first, lane);
        } else {
            const auto route = ids + slot * 5 + 1;
            const uint4 pairs(route[0], route[1], route[2], route[3]);
            if (pairs.y == 0xFFFFFFFFu)
                project<1>(x, weight, scales, up, up_scales, y, expert, pairs, first, lane);
            else if (pairs.z == 0xFFFFFFFFu)
                project<2>(x, weight, scales, up, up_scales, y, expert, pairs, first, lane);
            else if (pairs.w == 0xFFFFFFFFu)
                project<3>(x, weight, scales, up, up_scales, y, expert, pairs, first, lane);
            else
                project<4>(x, weight, scales, up, up_scales, y, expert, pairs, first, lane);
        }
    }
};
