    constexpr int NR = 4;
    const float thr = static_cast<float>(threshold[0]);
if (D_IS_SIMD) {
    const uint row = thread_position_in_grid.x / 32;
    const uint lane = thread_index_in_simdgroup;
    if (row >= NROWS) return;
    const uint h = row % HEADS;
    const uint bl = row / HEADS;
    const int base = int(bl / LROWS) * int(x_strides[0]) + int(bl % LROWS) * int(x_strides[1])
        + int(h) * int(x_strides[2]);
    const int sd = int(x_strides[3]);
    float xf[NR];
    for (int i = 0; i < NR; i++) {
      const float xv = static_cast<float>(x[base + int(lane * NR + i) * sd]);
      const float sv = SCALE_FULL ? static_cast<float>(scale[h * D + lane * NR + i])
                                  : static_cast<float>(scale[0]);
      xf[i] = xv * sv;
    }
    float sq[NR];
    for (int i = 0; i < NR; i++) {
      sq[i] = xf[i] * xf[i];
    }
    float total = 0.0f;
    for (int i = 0; i < NR; i++) {
      total = sq[i] + total;
    }
    total = simd_sum(total);
    const float nrm = metal::precise::sqrt(total);
    const float den = nrm + 1e-6f;
    const float qv = thr / den;
    const float m = metal::isnan(qv) ? qv : (qv < 1.0f ? qv : 1.0f);
    for (int i = 0; i < NR; i++) {
      const uint e = row * D + lane * NR + i;
      T o = static_cast<T>(xf[i] * m);
      if (HAS_TAU) {
        o = static_cast<T>(static_cast<float>(o) * tau[(row / HEADS) % LROWS]);
      }
      out[e] = o;
    }
} else {
    const uint row = thread_position_in_grid.x;
    if (row >= NROWS) return;
    const uint h = row % HEADS;
    const uint bl = row / HEADS;
    const int base = int(bl / LROWS) * int(x_strides[0]) + int(bl % LROWS) * int(x_strides[1])
        + int(h) * int(x_strides[2]);
    const int sd = int(x_strides[3]);
    float xf[D];
    for (int i = 0; i < D; i++) {
      const float xv = static_cast<float>(x[base + i * sd]);
      const float sv = SCALE_FULL ? static_cast<float>(scale[h * D + i])
                                  : static_cast<float>(scale[0]);
      xf[i] = xv * sv;
    }
    float sq[D];
    for (int i = 0; i < D; i++) {
      sq[i] = xf[i] * xf[i];
    }
    float total = 0.0f;
    for (int b = 0; b < D / NR; b++) {
      float vals[NR];
      for (int j = 0; j < NR; j++) {
        vals[j] = sq[b * NR + j];
      }
      for (int j = 0; j < NR; j++) {
        total = vals[j] + total;
      }
    }
    const float nrm = metal::precise::sqrt(total);
    const float den = nrm + 1e-6f;
    const float qv = thr / den;
    const float m = metal::isnan(qv) ? qv : (qv < 1.0f ? qv : 1.0f);
    for (int i = 0; i < D; i++) {
      const uint e = row * D + i;
      T o = static_cast<T>(xf[i] * m);
      if (HAS_TAU) {
        o = static_cast<T>(static_cast<float>(o) * tau[(row / HEADS) % LROWS]);
      }
      out[e] = o;
    }
}
