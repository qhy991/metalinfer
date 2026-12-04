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

constant float2 ET_E2M1B[256] = {
  float2(0.0f,0.0f),  float2(0.5f,0.0f),  float2(1.0f,0.0f),  float2(1.5f,0.0f),  float2(2.0f,0.0f),  float2(3.0f,0.0f),  float2(4.0f,0.0f),  float2(6.0f,0.0f),
  float2(-0.0f,0.0f),  float2(-0.5f,0.0f),  float2(-1.0f,0.0f),  float2(-1.5f,0.0f),  float2(-2.0f,0.0f),  float2(-3.0f,0.0f),  float2(-4.0f,0.0f),  float2(-6.0f,0.0f),
  float2(0.0f,0.5f),  float2(0.5f,0.5f),  float2(1.0f,0.5f),  float2(1.5f,0.5f),  float2(2.0f,0.5f),  float2(3.0f,0.5f),  float2(4.0f,0.5f),  float2(6.0f,0.5f),
  float2(-0.0f,0.5f),  float2(-0.5f,0.5f),  float2(-1.0f,0.5f),  float2(-1.5f,0.5f),  float2(-2.0f,0.5f),  float2(-3.0f,0.5f),  float2(-4.0f,0.5f),  float2(-6.0f,0.5f),
  float2(0.0f,1.0f),  float2(0.5f,1.0f),  float2(1.0f,1.0f),  float2(1.5f,1.0f),  float2(2.0f,1.0f),  float2(3.0f,1.0f),  float2(4.0f,1.0f),  float2(6.0f,1.0f),
  float2(-0.0f,1.0f),  float2(-0.5f,1.0f),  float2(-1.0f,1.0f),  float2(-1.5f,1.0f),  float2(-2.0f,1.0f),  float2(-3.0f,1.0f),  float2(-4.0f,1.0f),  float2(-6.0f,1.0f),
  float2(0.0f,1.5f),  float2(0.5f,1.5f),  float2(1.0f,1.5f),  float2(1.5f,1.5f),  float2(2.0f,1.5f),  float2(3.0f,1.5f),  float2(4.0f,1.5f),  float2(6.0f,1.5f),
  float2(-0.0f,1.5f),  float2(-0.5f,1.5f),  float2(-1.0f,1.5f),  float2(-1.5f,1.5f),  float2(-2.0f,1.5f),  float2(-3.0f,1.5f),  float2(-4.0f,1.5f),  float2(-6.0f,1.5f),
  float2(0.0f,2.0f),  float2(0.5f,2.0f),  float2(1.0f,2.0f),  float2(1.5f,2.0f),  float2(2.0f,2.0f),  float2(3.0f,2.0f),  float2(4.0f,2.0f),  float2(6.0f,2.0f),
  float2(-0.0f,2.0f),  float2(-0.5f,2.0f),  float2(-1.0f,2.0f),  float2(-1.5f,2.0f),  float2(-2.0f,2.0f),  float2(-3.0f,2.0f),  float2(-4.0f,2.0f),  float2(-6.0f,2.0f),
  float2(0.0f,3.0f),  float2(0.5f,3.0f),  float2(1.0f,3.0f),  float2(1.5f,3.0f),  float2(2.0f,3.0f),  float2(3.0f,3.0f),  float2(4.0f,3.0f),  float2(6.0f,3.0f),
  float2(-0.0f,3.0f),  float2(-0.5f,3.0f),  float2(-1.0f,3.0f),  float2(-1.5f,3.0f),  float2(-2.0f,3.0f),  float2(-3.0f,3.0f),  float2(-4.0f,3.0f),  float2(-6.0f,3.0f),
  float2(0.0f,4.0f),  float2(0.5f,4.0f),  float2(1.0f,4.0f),  float2(1.5f,4.0f),  float2(2.0f,4.0f),  float2(3.0f,4.0f),  float2(4.0f,4.0f),  float2(6.0f,4.0f),
  float2(-0.0f,4.0f),  float2(-0.5f,4.0f),  float2(-1.0f,4.0f),  float2(-1.5f,4.0f),  float2(-2.0f,4.0f),  float2(-3.0f,4.0f),  float2(-4.0f,4.0f),  float2(-6.0f,4.0f),
  float2(0.0f,6.0f),  float2(0.5f,6.0f),  float2(1.0f,6.0f),  float2(1.5f,6.0f),  float2(2.0f,6.0f),  float2(3.0f,6.0f),  float2(4.0f,6.0f),  float2(6.0f,6.0f),
  float2(-0.0f,6.0f),  float2(-0.5f,6.0f),  float2(-1.0f,6.0f),  float2(-1.5f,6.0f),  float2(-2.0f,6.0f),  float2(-3.0f,6.0f),  float2(-4.0f,6.0f),  float2(-6.0f,6.0f),
  float2(0.0f,-0.0f),  float2(0.5f,-0.0f),  float2(1.0f,-0.0f),  float2(1.5f,-0.0f),  float2(2.0f,-0.0f),  float2(3.0f,-0.0f),  float2(4.0f,-0.0f),  float2(6.0f,-0.0f),
  float2(-0.0f,-0.0f),  float2(-0.5f,-0.0f),  float2(-1.0f,-0.0f),  float2(-1.5f,-0.0f),  float2(-2.0f,-0.0f),  float2(-3.0f,-0.0f),  float2(-4.0f,-0.0f),  float2(-6.0f,-0.0f),
  float2(0.0f,-0.5f),  float2(0.5f,-0.5f),  float2(1.0f,-0.5f),  float2(1.5f,-0.5f),  float2(2.0f,-0.5f),  float2(3.0f,-0.5f),  float2(4.0f,-0.5f),  float2(6.0f,-0.5f),
  float2(-0.0f,-0.5f),  float2(-0.5f,-0.5f),  float2(-1.0f,-0.5f),  float2(-1.5f,-0.5f),  float2(-2.0f,-0.5f),  float2(-3.0f,-0.5f),  float2(-4.0f,-0.5f),  float2(-6.0f,-0.5f),
  float2(0.0f,-1.0f),  float2(0.5f,-1.0f),  float2(1.0f,-1.0f),  float2(1.5f,-1.0f),  float2(2.0f,-1.0f),  float2(3.0f,-1.0f),  float2(4.0f,-1.0f),  float2(6.0f,-1.0f),
  float2(-0.0f,-1.0f),  float2(-0.5f,-1.0f),  float2(-1.0f,-1.0f),  float2(-1.5f,-1.0f),  float2(-2.0f,-1.0f),  float2(-3.0f,-1.0f),  float2(-4.0f,-1.0f),  float2(-6.0f,-1.0f),
  float2(0.0f,-1.5f),  float2(0.5f,-1.5f),  float2(1.0f,-1.5f),  float2(1.5f,-1.5f),  float2(2.0f,-1.5f),  float2(3.0f,-1.5f),  float2(4.0f,-1.5f),  float2(6.0f,-1.5f),
  float2(-0.0f,-1.5f),  float2(-0.5f,-1.5f),  float2(-1.0f,-1.5f),  float2(-1.5f,-1.5f),  float2(-2.0f,-1.5f),  float2(-3.0f,-1.5f),  float2(-4.0f,-1.5f),  float2(-6.0f,-1.5f),
  float2(0.0f,-2.0f),  float2(0.5f,-2.0f),  float2(1.0f,-2.0f),  float2(1.5f,-2.0f),  float2(2.0f,-2.0f),  float2(3.0f,-2.0f),  float2(4.0f,-2.0f),  float2(6.0f,-2.0f),
  float2(-0.0f,-2.0f),  float2(-0.5f,-2.0f),  float2(-1.0f,-2.0f),  float2(-1.5f,-2.0f),  float2(-2.0f,-2.0f),  float2(-3.0f,-2.0f),  float2(-4.0f,-2.0f),  float2(-6.0f,-2.0f),
  float2(0.0f,-3.0f),  float2(0.5f,-3.0f),  float2(1.0f,-3.0f),  float2(1.5f,-3.0f),  float2(2.0f,-3.0f),  float2(3.0f,-3.0f),  float2(4.0f,-3.0f),  float2(6.0f,-3.0f),
  float2(-0.0f,-3.0f),  float2(-0.5f,-3.0f),  float2(-1.0f,-3.0f),  float2(-1.5f,-3.0f),  float2(-2.0f,-3.0f),  float2(-3.0f,-3.0f),  float2(-4.0f,-3.0f),  float2(-6.0f,-3.0f),
  float2(0.0f,-4.0f),  float2(0.5f,-4.0f),  float2(1.0f,-4.0f),  float2(1.5f,-4.0f),  float2(2.0f,-4.0f),  float2(3.0f,-4.0f),  float2(4.0f,-4.0f),  float2(6.0f,-4.0f),
  float2(-0.0f,-4.0f),  float2(-0.5f,-4.0f),  float2(-1.0f,-4.0f),  float2(-1.5f,-4.0f),  float2(-2.0f,-4.0f),  float2(-3.0f,-4.0f),  float2(-4.0f,-4.0f),  float2(-6.0f,-4.0f),
  float2(0.0f,-6.0f),  float2(0.5f,-6.0f),  float2(1.0f,-6.0f),  float2(1.5f,-6.0f),  float2(2.0f,-6.0f),  float2(3.0f,-6.0f),  float2(4.0f,-6.0f),  float2(6.0f,-6.0f),
  float2(-0.0f,-6.0f),  float2(-0.5f,-6.0f),  float2(-1.0f,-6.0f),  float2(-1.5f,-6.0f),  float2(-2.0f,-6.0f),  float2(-3.0f,-6.0f),  float2(-4.0f,-6.0f),  float2(-6.0f,-6.0f),
};

constant float ET_E4M3[256] = {
  0.000000000e+00f,  1.953125000e-03f,  3.906250000e-03f,  5.859375000e-03f,  7.812500000e-03f,  9.765625000e-03f,  1.171875000e-02f,  1.367187500e-02f,
  1.562500000e-02f,  1.757812500e-02f,  1.953125000e-02f,  2.148437500e-02f,  2.343750000e-02f,  2.539062500e-02f,  2.734375000e-02f,  2.929687500e-02f,
  3.125000000e-02f,  3.515625000e-02f,  3.906250000e-02f,  4.296875000e-02f,  4.687500000e-02f,  5.078125000e-02f,  5.468750000e-02f,  5.859375000e-02f,
  6.250000000e-02f,  7.031250000e-02f,  7.812500000e-02f,  8.593750000e-02f,  9.375000000e-02f,  1.015625000e-01f,  1.093750000e-01f,  1.171875000e-01f,
  1.250000000e-01f,  1.406250000e-01f,  1.562500000e-01f,  1.718750000e-01f,  1.875000000e-01f,  2.031250000e-01f,  2.187500000e-01f,  2.343750000e-01f,
  2.500000000e-01f,  2.812500000e-01f,  3.125000000e-01f,  3.437500000e-01f,  3.750000000e-01f,  4.062500000e-01f,  4.375000000e-01f,  4.687500000e-01f,
  5.000000000e-01f,  5.625000000e-01f,  6.250000000e-01f,  6.875000000e-01f,  7.500000000e-01f,  8.125000000e-01f,  8.750000000e-01f,  9.375000000e-01f,
  1.000000000e+00f,  1.125000000e+00f,  1.250000000e+00f,  1.375000000e+00f,  1.500000000e+00f,  1.625000000e+00f,  1.750000000e+00f,  1.875000000e+00f,
  2.000000000e+00f,  2.250000000e+00f,  2.500000000e+00f,  2.750000000e+00f,  3.000000000e+00f,  3.250000000e+00f,  3.500000000e+00f,  3.750000000e+00f,
  4.000000000e+00f,  4.500000000e+00f,  5.000000000e+00f,  5.500000000e+00f,  6.000000000e+00f,  6.500000000e+00f,  7.000000000e+00f,  7.500000000e+00f,
  8.000000000e+00f,  9.000000000e+00f,  1.000000000e+01f,  1.100000000e+01f,  1.200000000e+01f,  1.300000000e+01f,  1.400000000e+01f,  1.500000000e+01f,
  1.600000000e+01f,  1.800000000e+01f,  2.000000000e+01f,  2.200000000e+01f,  2.400000000e+01f,  2.600000000e+01f,  2.800000000e+01f,  3.000000000e+01f,
  3.200000000e+01f,  3.600000000e+01f,  4.000000000e+01f,  4.400000000e+01f,  4.800000000e+01f,  5.200000000e+01f,  5.600000000e+01f,  6.000000000e+01f,
  6.400000000e+01f,  7.200000000e+01f,  8.000000000e+01f,  8.800000000e+01f,  9.600000000e+01f,  1.040000000e+02f,  1.120000000e+02f,  1.200000000e+02f,
  1.280000000e+02f,  1.440000000e+02f,  1.600000000e+02f,  1.760000000e+02f,  1.920000000e+02f,  2.080000000e+02f,  2.240000000e+02f,  2.400000000e+02f,
  2.560000000e+02f,  2.880000000e+02f,  3.200000000e+02f,  3.520000000e+02f,  3.840000000e+02f,  4.160000000e+02f,  4.480000000e+02f,  0.000000000e+00f,
  -0.0f,  -1.953125000e-03f,  -3.906250000e-03f,  -5.859375000e-03f,  -7.812500000e-03f,  -9.765625000e-03f,  -1.171875000e-02f,  -1.367187500e-02f,
  -1.562500000e-02f,  -1.757812500e-02f,  -1.953125000e-02f,  -2.148437500e-02f,  -2.343750000e-02f,  -2.539062500e-02f,  -2.734375000e-02f,  -2.929687500e-02f,
  -3.125000000e-02f,  -3.515625000e-02f,  -3.906250000e-02f,  -4.296875000e-02f,  -4.687500000e-02f,  -5.078125000e-02f,  -5.468750000e-02f,  -5.859375000e-02f,
  -6.250000000e-02f,  -7.031250000e-02f,  -7.812500000e-02f,  -8.593750000e-02f,  -9.375000000e-02f,  -1.015625000e-01f,  -1.093750000e-01f,  -1.171875000e-01f,
  -1.250000000e-01f,  -1.406250000e-01f,  -1.562500000e-01f,  -1.718750000e-01f,  -1.875000000e-01f,  -2.031250000e-01f,  -2.187500000e-01f,  -2.343750000e-01f,
  -2.500000000e-01f,  -2.812500000e-01f,  -3.125000000e-01f,  -3.437500000e-01f,  -3.750000000e-01f,  -4.062500000e-01f,  -4.375000000e-01f,  -4.687500000e-01f,
  -5.000000000e-01f,  -5.625000000e-01f,  -6.250000000e-01f,  -6.875000000e-01f,  -7.500000000e-01f,  -8.125000000e-01f,  -8.750000000e-01f,  -9.375000000e-01f,
  -1.000000000e+00f,  -1.125000000e+00f,  -1.250000000e+00f,  -1.375000000e+00f,  -1.500000000e+00f,  -1.625000000e+00f,  -1.750000000e+00f,  -1.875000000e+00f,
  -2.000000000e+00f,  -2.250000000e+00f,  -2.500000000e+00f,  -2.750000000e+00f,  -3.000000000e+00f,  -3.250000000e+00f,  -3.500000000e+00f,  -3.750000000e+00f,
  -4.000000000e+00f,  -4.500000000e+00f,  -5.000000000e+00f,  -5.500000000e+00f,  -6.000000000e+00f,  -6.500000000e+00f,  -7.000000000e+00f,  -7.500000000e+00f,
  -8.000000000e+00f,  -9.000000000e+00f,  -1.000000000e+01f,  -1.100000000e+01f,  -1.200000000e+01f,  -1.300000000e+01f,  -1.400000000e+01f,  -1.500000000e+01f,
  -1.600000000e+01f,  -1.800000000e+01f,  -2.000000000e+01f,  -2.200000000e+01f,  -2.400000000e+01f,  -2.600000000e+01f,  -2.800000000e+01f,  -3.000000000e+01f,
  -3.200000000e+01f,  -3.600000000e+01f,  -4.000000000e+01f,  -4.400000000e+01f,  -4.800000000e+01f,  -5.200000000e+01f,  -5.600000000e+01f,  -6.000000000e+01f,
  -6.400000000e+01f,  -7.200000000e+01f,  -8.000000000e+01f,  -8.800000000e+01f,  -9.600000000e+01f,  -1.040000000e+02f,  -1.120000000e+02f,  -1.200000000e+02f,
  -1.280000000e+02f,  -1.440000000e+02f,  -1.600000000e+02f,  -1.760000000e+02f,  -1.920000000e+02f,  -2.080000000e+02f,  -2.240000000e+02f,  -2.400000000e+02f,
  -2.560000000e+02f,  -2.880000000e+02f,  -3.200000000e+02f,  -3.520000000e+02f,  -3.840000000e+02f,  -4.160000000e+02f,  -4.480000000e+02f,  0.000000000e+00f,
};
