
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

#pragma clang fp contract(off)
inline bfloat16_t qsa_exact_sigmoid_bf16(bfloat16_t x) {
    bfloat16_t y = bfloat16_t(1.0f) / (bfloat16_t(1.0f) + metal::precise::exp(metal::abs(x)));
    return (x < bfloat16_t(0.0f)) ? y : (bfloat16_t(1.0f) - y);
}
#pragma clang fp contract(on)
