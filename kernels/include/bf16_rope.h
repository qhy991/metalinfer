// Four consecutive channels per SIMD lane. All lanes participate even
// when a partial rotary span leaves some channels untouched.
template<int ROT>
static inline bfloat mi_bf16_rope(float value, uint channel,
                                 device const float* coeff, size_t stride) {
    const float partner = simd_shuffle_xor(value, ROT / 8);
    if (channel >= ROT) return bfloat(value);
    const uint col = channel % (ROT / 2);
    const float cosine = coeff[col * stride];
    const float sine = coeff[(col + ROT / 2) * stride];
    return bfloat(channel < ROT / 2 ? fma(value, cosine, -partner * sine)
                                   : fma(partner, sine, value * cosine));
}
