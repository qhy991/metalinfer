// Affine group-64 parameters are separate BF16 tensors in MLX.
// The input-sum and quantized dot convention follows MLX quantized.h.
template <typename Scales, typename Biases>
struct MIAffineQ4 {
    Scales scales;
    Biases biases;
    inline void operator+=(size_t offset) thread {
        scales += offset;
        biases += offset;
    }
    inline float2 operator[](size_t index) thread {
        return float2(float(scales[index]), float(biases[index]));
    }
};

template <typename S, typename B>
static inline MIAffineQ4<S, B> mi_affine_q4(S scales, B biases) {
    return {scales, biases};
}

// Shared ApxInf M=4 tile and capped SwiGLU epilogue. See NOTICE.
// Uses the quantization types in moe_slot_m4_lut.h.
template <typename T, int Bits, int Group, int K, int Out, int TopK, int XPer,
          bool Fast, bool Direct, bool FusedDot, bool SwiGLU, bool HasScale>
struct MIMoeTile {
    static constant constexpr uint per_word = 32 / Bits;
    static constant constexpr uint width = per_word * (Fast ? 2 : 1);
    static constant constexpr uint groups = (Out + 1) / 2;

    template <typename Weights>
    static inline void unpack(Weights w, thread float* block) {
        if constexpr (Group == 64) {
            for (uint j = 0; j < width; ++j)
                block[j] = float((w[j / 8] >> ((j % 8) * 4)) & 15u);
        } else if constexpr (Bits == 4) {
            for (uint i = 0; i < width / 8; ++i) {
                const uint packed = w[i];
                // The low 3 bits hold the E2M1 magnitude and bit 3 the sign.
                // Construct two signed FP16 values at once from opposite halves.
                #pragma unroll
                for (uint j = 0; j < 4; ++j) {
                    const uint bits = packed >> (4 * j);
                    const uint pair = ((bits & 0x00070007u) << 9) | ((bits & 0x00080008u) << 12);
                    const float2 values = float2(as_type<half2>(pair)) * 16384.0f;
                    block[8*i+j] = values.x;
                    block[8*i+j+4] = values.y;
                }
            }
        } else {
            for (uint i = 0; i < width / 4; ++i) {
                const uint packed = w[i];
                for (uint j = 0; j < 4; ++j) block[4*i+j] = EtDequantize<8>{}(uchar(packed >> (8*j)));
            }
        }
    }

    static inline T activate(float2 value, T scale, float gate_cap, float up_cap) {
        #pragma clang fp contract(off)
        const T gate = T(value.x), up = T(value.y);
        const float g = HasScale ? float(gate * scale) : float(gate);
        const float u = HasScale ? float(up * scale) : float(up);
        const float sy = 1.0f / (1.0f + metal::precise::exp(metal::abs(g)));
        const float sig = (g < 0) ? sy : 1.0f - sy;
        const float capped_gate = metal::precise::tanh(g / gate_cap) * gate_cap;
        const float capped_up = metal::precise::tanh(u / up_cap) * up_cap;
        return T((capped_gate * sig) * capped_up);
    }

    // Each lane owns whole chunks of one quantization group. K is a
    // multiple of Group, so even a short final SIMD block has no partial
    // lane. All lanes participate in the reduction after the loop.
    template <uint Pairs, typename Weights, typename Scales, typename Inputs>
    static inline void project(Weights w, Scales scales,
                               Inputs x, device T* out, uint4 pairs,
                               uint row, uint lane, T scale, float gate_cap, float up_cap) {
        // MLX rounds the group dot times its scale to F32 before adding it
        // to the lane accumulator. Contraction changes real NVFP4 outputs.
        #pragma clang fp contract(off)
        float2 result[Pairs];
        Inputs input[Pairs];
        for (uint p = 0; p < Pairs; ++p) {
            result[p] = 0.0f;
            const uint ix = XPer == 1 ? pairs[p] / TopK : pairs[p];
            input[p] = x + size_t(ix) * K;
        }
        for (uint k = lane * width; k < K; k += width * 32) {
            for (uint r = 0; r < 2; ++r) {
                if constexpr (Out % 2) {
                    if (row + r >= Out) continue;
                }
                const auto sc = scales[r * (K / Group) + k / Group];
                float factor, bias;
                if constexpr (Group == 64) {
                    factor = sc.x;
                    bias = sc.y;
                } else {
                    factor = et_dequantize_scale<float, Group>(sc);
                }
                float block[width];
                unpack(w + r * (K / per_word) + k / per_word, block);
                #pragma unroll
                for (uint p = 0; p < Pairs; ++p) {
                    auto src = input[p] + k;
                    float sum = 0;
                    if constexpr (Bits == 4) {
                        for (uint j = 0; j < width; j += 4) {
                            if constexpr (FusedDot && sizeof(T) == 2) {
                                // Normal BF16/FP16 times a 4-bit value fits
                                // in F32 before rounding the four-term sum.
                                float v = float(src[j]) * block[j];
                                v = fma(float(src[j+1]), block[j+1], v);
                                v = fma(float(src[j+2]), block[j+2], v);
                                sum += fma(float(src[j+3]), block[j+3], v);
                            } else {
                                sum += float(src[j]) * block[j] + float(src[j+1]) * block[j+1]
                                     + float(src[j+2]) * block[j+2] + float(src[j+3]) * block[j+3];
                            }
                        }
                    } else {
                        for (uint j = 0; j < width; ++j) sum += float(src[j]) * block[j];
                    }
                    if constexpr (Group == 64) {
                        float total = 0.0f;
                        for (uint j = 0; j < width; j += 4)
                            total += float(src[j]) + float(src[j+1]) + float(src[j+2]) + float(src[j+3]);
                        // Affine MLX rounds the bias term before the FMA.
                        result[p][r] += fma(factor, sum, bias * total);
                    } else {
                        result[p][r] += factor * sum;
                    }
                }
            }
        }
        for (uint p = 0; p < Pairs; ++p) {
            const float2 value = simd_sum(result[p]);
            if (lane == 0) {
                if constexpr (SwiGLU) {
                    out[size_t(pairs[p]) * (Out / 2) + row / 2] = activate(value, scale, gate_cap, up_cap);
                } else {
                    device T* dst = out + size_t(pairs[p]) * Out + row;
                    dst[0] = T(value.x);
                    if (row + 1 < Out) dst[1] = T(value.y);
                }
            }
        }
    }

    template <typename Weights, typename Scales, typename Inputs, typename Routes, typename Factors>
    static inline void run(Weights w, Scales scales, Inputs x,
                           Routes plan, device T* out, uint experts, uint index,
                           uint lane, Factors gs, float multiplier,
                           float gate_cap, float up_cap) {
        const uint slot = index / groups;
        const uint row = (index % groups) * 2;
        const uint e = plan[Direct ? slot : slot * 5];
        if (e >= experts) return;
        const size_t first = size_t(e) * Out + row;
        w += first * (K / per_word);
        scales += first * (K / Group);
        T scale = T(1);
        if constexpr (HasScale) scale = T(gs[e] * multiplier);
        if constexpr (Direct) {
            project<1>(w, scales, x, out, uint4(slot), row, lane, scale, gate_cap, up_cap);
        } else {
            auto route = plan + slot * 5 + 1;
            const uint4 pairs(route[0], route[1], route[2], route[3]);
            if (pairs.y == 0xFFFFFFFFu)
                project<1>(w, scales, x, out, pairs, row, lane, scale, gate_cap, up_cap);
            else if (pairs.z == 0xFFFFFFFFu)
                project<2>(w, scales, x, out, pairs, row, lane, scale, gate_cap, up_cap);
            else if (pairs.w == 0xFFFFFFFFu)
                project<3>(w, scales, x, out, pairs, row, lane, scale, gate_cap, up_cap);
            else
                project<4>(w, scales, x, out, pairs, row, lane, scale, gate_cap, up_cap);
        }
    }
};
