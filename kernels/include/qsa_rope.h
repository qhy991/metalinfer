// One SIMD group normalizes a full 128- or 256-wide head. Each lane
// keeps four contiguous channels per 128-wide slice. Only the first
// 64 channels rotate, after rounding the scaled RMSNorm output to BF16.
template <uint WIDTH, typename X, typename W, typename Freq>
static inline void mi_qsa_rotate(X x, W scale, uint pos, Freq freq, float eps, uint lane,
                                 thread bfloat* result) {
    float values[WIDTH / 32];
    float square = 0.0f;
    for (uint b = 0; b < WIDTH / 128; ++b) {
        float sum = 0.0f;
        for (uint j = 0; j < 4; ++j) {
            const float v = float(x[b * 128 + lane * 4 + j]);
            values[4 * b + j] = v;
            sum += v * v;
        }
        square += simd_sum(sum);
    }
    const float inv = metal::precise::rsqrt(square / float(WIDTH) + eps);
    for (uint b = 0; b < WIDTH / 128; ++b) {
        for (uint j = 0; j < 4; ++j) {
            const uint d = b * 128 + lane * 4 + j;
            const bfloat v = bfloat(scale[d] * (values[4 * b + j] * inv));
            result[4 * b + j] = v;
            if (b == 0) {
                const float other = simd_shuffle_xor(float(v), 8);
                if (d < 64) {
#pragma clang fp contract(off)
                    const float angle = float(pos) * freq[d % 32];
                    const float c = metal::cos(angle);
                    const float s = metal::sin(angle);
                    result[j] = bfloat(d < 32 ? float(v) * c - other * s
                                             : other * s + float(v) * c);
                }
            }
        }
    }
}
