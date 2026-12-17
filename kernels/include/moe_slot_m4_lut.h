struct et_fp4_e2m1 {
  uint8_t bits;
  operator half() thread {
    half converted = as_type<half>(ushort((bits & 7) << 9));
    converted *= 16384.0;
    return bits & 8 ? -converted : converted;
  }
  operator float() thread {
    return static_cast<float>(this->operator half());
  }
};

struct et_fp8_e4m3 {
  uint8_t bits;
  operator half() thread {
    uint16_t v = bits & 127;
    uint16_t sign_bit = ((uint16_t)((bits >> 7) & 1)) << 15;
    uint16_t u = (v << 7) | (((v + 1) >> 7) << 14) | sign_bit;
    half converted = as_type<half>(u);
    return converted * 256.0;
  }
  operator float() thread {
    return static_cast<float>(this->operator half());
  }
};

struct et_fp8_e8m0 {
  uint8_t bits;
  operator float() thread {
    uint32_t out = (bits == 0 ? 0x400000 : (static_cast<uint16_t>(bits) << 23));
    return as_type<float>(out);
  }
};

template <typename T, int group_size>
static inline T et_dequantize_scale(uint8_t s) {
  if constexpr (group_size == 16) {
    return T(*(thread et_fp8_e4m3*)(&s));
  } else {
    return T(*(thread et_fp8_e8m0*)(&s));
  }
}

template <int bits, typename U = float>
struct EtDequantize {
  U operator()(uint8_t x) thread {
    if constexpr (bits == 8) {
      return U(*(thread et_fp8_e4m3*)(&x));
    } else {
      return U(*(thread et_fp4_e2m1*)(&x));
    }
  }
};

template <typename U, int values_per_thread, int bits>
inline U et_qdot_dev(const device uint8_t* w, const thread U* x_thread, U scale) {
  U accum = 0;
  if constexpr (bits == 4) {
    const device uint16_t* ws = (const device uint16_t*)w;
    for (int i = 0; i < (values_per_thread / 4); i++) {
      accum +=
          (x_thread[4 * i] * EtDequantize<4>{}(ws[i]) +
           x_thread[4 * i + 1] * EtDequantize<4>{}(ws[i] >> 4) +
           x_thread[4 * i + 2] * EtDequantize<4>{}(ws[i] >> 8) +
           x_thread[4 * i + 3] * EtDequantize<4>{}(ws[i] >> 12));
    }
  } else {
    for (int i = 0; i < values_per_thread; i++) {
      accum += x_thread[i] * EtDequantize<8>{}(w[i]);
    }
  }
  return scale * accum;
}

template <typename U, int values_per_thread, int bits>
inline U et_qdot_safe_dev(const device uint8_t* w, const thread U* x_thread, U scale, int N) {
  U accum = 0;
  if constexpr (bits == 4) {
    const device uint16_t* ws = (const device uint16_t*)w;
    for (int i = 0; i < (N / 4); i++) {
      accum +=
          (x_thread[4 * i] * EtDequantize<4>{}(ws[i]) +
           x_thread[4 * i + 1] * EtDequantize<4>{}(ws[i] >> 4) +
           x_thread[4 * i + 2] * EtDequantize<4>{}(ws[i] >> 8) +
           x_thread[4 * i + 3] * EtDequantize<4>{}(ws[i] >> 12));
    }
  } else {
    for (int i = 0; i < N; i++) {
      accum += x_thread[i] * EtDequantize<8>{}(w[i]);
    }
  }
  return scale * accum;
}
