// Lossless group encoding. A group shares an 8-bit exponent base.
// Each weight stores sign and mantissa in one byte and a 4-bit
// exponent offset. Compact projections store a separate raw group bank.
// When the frozen source is retained, one byte per group suffices.
    const uint lane = thread_index_in_simdgroup;
    const uint first = thread_position_in_grid.y * TM;
    const uint r = thread_position_in_grid.z;
    // A narrow intermediate can leave too few SIMD groups to hide
    // latency. Assign one to the gate and a second to its up row.
    constexpr int P = SWIGLU && !SPLIT_PAIR ? 2 : 1;
    const uint side = SPLIT_PAIR ? simdgroup_index_in_threadgroup : 0;
    threadgroup bfloat up_value[1];
    constexpr int G = IN / 128;
#ifdef MI_BF16_SOURCE_FALLBACK
    constexpr uint raw = 255u;
#else
    constexpr uint raw = 256u;
#endif
    float acc[TM * P] = {};
    const device bfloat4* vec = (const device bfloat4*)(x + size_t(r) * IN);
    const device ushort* exps = (const device ushort*)exponent;
    for (int g = 0; g < G; ++g) {
        const float4 xv = float4(vec[g * 32 + lane]);
        #pragma unroll
        for (int t = 0; t < TM * P; ++t) {
            const uint row = SPLIT_PAIR ? first * 2 + side : first * P + t;
            if (!SPLIT_PAIR && row >= OUT * P) continue;
            const uint block = row * G + g;
            const uint word = block * 32 + lane;
            const uint base = descriptors[block];
            float4 w;
            if (base < raw) {
                const uint4 a = uint4(as_type<uchar4>(payload[word]));
                const uint4 e = (uint4(exps[word]) >> uint4(0,4,8,12)) & 15u;
                const uint4 packed = ((e + base) << 23) | ((a & 127u) << 16) | ((a & 128u) << 24);
                w = as_type<float4>(packed);
            } else {
#ifdef MI_BF16_SOURCE_FALLBACK
                const device bfloat* src = SWIGLU && (row & 1) ? up : weight;
                const uint group = SWIGLU ? (row / 2) * G + g : block;
                w = float4(((const device bfloat4*)src)[group * 32 + lane]);
#else
                const device bfloat4* plain = (const device bfloat4*)overflow;
                w = float4(plain[(base - 256u) * 32u + lane]);
#endif
            }
            for (uint k = 0; k < 4; ++k) acc[t] += xv[k] * w[k];
        }
    }
    for (int j = 0; j < TM; ++j) {
        for (int p = 0; p < P; ++p) {
            for (ushort d = 16; d; d >>= 1) acc[j * P + p] += simd_shuffle_down(acc[j * P + p], d);
        }
        if constexpr (SPLIT_PAIR) {
            if (side == 1 && lane == 0) up_value[0] = bfloat(acc[0]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (side == 0 && lane == 0 && first + j < OUT) {
            bfloat value = bfloat(acc[j * P]);
            if constexpr (SWIGLU) {
                // PyTorch SiLU rounds once after the nonlinear function.
                // MLX rounds the sigmoid before its product with the gate.
                if constexpr (FUSED_SILU) {
                    const float v = float(value);
                    value = bfloat(v / (1.0f + metal::precise::exp(-v)));
                } else {
                    value = value * mi_bf16_sigmoid(value);
                }
                if constexpr (SPLIT_PAIR) value *= up_value[0];
                else value *= bfloat(acc[j * P + 1]);
            }
            y[size_t(r) * OUT + first + j] = value;
        }
    }
