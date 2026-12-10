
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

struct fp8_e4m3 {
  operator float16_t() thread {
    uint16_t v = bits & 127;
    uint16_t sign_bit = ((uint16_t)((bits >> 7) & 1)) << 15;
    uint16_t u = (v << 7) | (((v + 1) >> 7) << 14) | sign_bit;
    half converted = as_type<half>(u);
    return converted * 256.0;
  }

  operator float() thread {
    return static_cast<float>(this->operator float16_t());
  }

  uint8_t bits;
};

struct fp8_e8m0 {
  operator float() thread {
    uint32_t out = (bits == 0 ? 0x400000 : (static_cast<uint32_t>(bits) << 23));
    return as_type<float>(out);
  }

  uint8_t bits;
};

inline float dequantize_e8m0(uint8_t s) {
  return float(*(thread fp8_e8m0*)(&s));
}

inline float dequantize_e4m3(uint8_t x) {
  return float(*(thread fp8_e4m3*)(&x));
}

inline float mxfp8_qdot8(
    const device uint8_t* w,
    const thread float* x_thread,
    float scale) {
  float accum = 0.0f;
  for (int i = 0; i < 8; i++) {
    accum += x_thread[i] * dequantize_e4m3(w[i]);
  }
  return scale * accum;
}

#pragma clang fp contract(off)
inline bfloat16_t mxfp8_exact_sigmoid_bf16(bfloat16_t x) {
  bfloat16_t y = bfloat16_t(1.0f) / (bfloat16_t(1.0f) + metal::precise::exp(metal::abs(x)));
  return (x < bfloat16_t(0.0f)) ? y : (bfloat16_t(1.0f) - y);
}

inline bfloat16_t mxfp8_exact_swiglu_bf16(bfloat16_t g, bfloat16_t u) {
  bfloat16_t silu_g = g * mxfp8_exact_sigmoid_bf16(g);
  return silu_g * u;
}

inline bfloat16_t moe_exact_combine_gate_bf16(bfloat16_t gate_val) {
  const float g = float(gate_val);
  const bfloat16_t e = bfloat16_t(1.0f + float(bfloat16_t(metal::precise::exp(metal::abs(g)))));
  const bfloat16_t y = bfloat16_t(metal::precise::divide(1.0f, float(e)));
  return g < 0.0f ? y : bfloat16_t(1.0f - float(y));
}

inline bfloat16_t moe_exact_combine_row_bf16(
    const threadgroup bfloat16_t* part,
    int row_offset,
    int rps,
    int top_k,
    const device bfloat16_t* scores,
    bfloat16_t shared_val,
    bfloat16_t gate_val) {
  bfloat16_t lane[8];
  for (int l = 0; l < 8; ++l) {
    lane[l] = bfloat16_t(0.0f);
  }
  for (int j = 0; j < top_k; ++j) {
    const bfloat16_t p = bfloat16_t(float(part[j * rps + row_offset]) * float(scores[j]));
    lane[j % 8] = bfloat16_t(float(p) + float(lane[j % 8]));
  }
  bfloat16_t acc = lane[0];
  for (int l = 1; l < 8; ++l) {
    acc = bfloat16_t(float(lane[l]) + float(acc));
  }
  const bfloat16_t s = moe_exact_combine_gate_bf16(gate_val);
  const bfloat16_t sh = bfloat16_t(float(s) * float(shared_val));
  return bfloat16_t(float(acc) + float(sh));
}
#pragma clang fp contract(on)
