
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

#pragma clang fp contract(off)
inline bfloat16_t hc_exact_sigmoid_bf16(bfloat16_t x) {
    bfloat16_t y = bfloat16_t(1.0f) / (bfloat16_t(1.0f) + metal::precise::exp(metal::abs(x)));
    return (x < bfloat16_t(0.0f)) ? y : (bfloat16_t(1.0f) - y);
}

inline bfloat16_t hc_exact_silu_div4_bf16(bfloat16_t v) {
    bfloat16_t q = v / bfloat16_t(4.0f);
    return q * hc_exact_sigmoid_bf16(q);
}

inline bfloat16_t hc_exact_inj_div4_bf16(bfloat16_t v) {
    bfloat16_t q = v / bfloat16_t(4.0f);
    return bfloat16_t(2.0f) * hc_exact_sigmoid_bf16(q);
}

inline bfloat16_t hc_exact_stream_mean_bf16(
    bfloat16_t u0, bfloat16_t u1, bfloat16_t u2, bfloat16_t u3,
    bfloat16_t n0, bfloat16_t n1, bfloat16_t n2, bfloat16_t n3
) {
    bfloat16_t p0 = hc_exact_sigmoid_bf16(u0) * n0;
    bfloat16_t p1 = hc_exact_sigmoid_bf16(u1) * n1;
    bfloat16_t p2 = hc_exact_sigmoid_bf16(u2) * n2;
    bfloat16_t p3 = hc_exact_sigmoid_bf16(u3) * n3;
    bfloat16_t s = p0 + p1;
    s = s + p2;
    s = s + p3;
    return s * bfloat16_t(0.25f);
}
#pragma clang fp contract(on)

inline float hc_deq(uint word, uint j, uint bits, uint mask, float sc, float bi) {
    const uint shift = j * bits;
    const float q = float((word >> shift) & mask);
    return sc * q + bi;
}
