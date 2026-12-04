    constexpr int G = H / 64;
    constexpr int NIT = H / 256;
    const uint tg = threadgroup_position_in_grid.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const int base = (int(tg) * BM + int(sg)) * TM;
    threadgroup float tmax[BM][R];
    float acc[R][TM];
    float bnd[R][TM];
    float l1[R];
    for (int j = 0; j < R; j++) { l1[j] = 0; for (int m = 0; m < TM; m++) { acc[j][m] = 0; bnd[j][m] = 0; } }
    if constexpr (TM == 1) {
      const int row = min(base, V - 1);
      for (int it = 0; it < NIT; it++) {
        const int k0 = it * 256 + int(lane) * 8;
        const int g = k0 / 64;
        const uint2 q = *((const device uint2*)(wq + size_t(row) * (H / 4) + k0 / 4));
        const float s = static_cast<float>(sc[row * G + g]);
        const float b = static_cast<float>(bi[row * G + g]);
        const float e = static_cast<float>(err[row * G + g]);
        float qf[8];
        for (int t = 0; t < 4; t++) { qf[t] = float((q.x >> (8 * t)) & 0xffu); qf[4 + t] = float((q.y >> (8 * t)) & 0xffu); }
        for (int j = 0; j < R; j++) {
          const device vec<T, 4>* xp = (const device vec<T, 4>*)(x + j * H + k0);
          const float4 x0 = float4(xp[0]);
          const float4 x1 = float4(xp[1]);
          const float xs = (x0.x + x0.y) + (x0.z + x0.w) + (x1.x + x1.y) + (x1.z + x1.w);
          const float xa = (metal::abs(x0.x) + metal::abs(x0.y)) + (metal::abs(x0.z) + metal::abs(x0.w))
                         + (metal::abs(x1.x) + metal::abs(x1.y)) + (metal::abs(x1.z) + metal::abs(x1.w));
          l1[j] += xa;
          const float d = qf[0]*x0.x + qf[1]*x0.y + qf[2]*x0.z + qf[3]*x0.w
                        + qf[4]*x1.x + qf[5]*x1.y + qf[6]*x1.z + qf[7]*x1.w;
          acc[j][0] += s * d + b * xs;
          bnd[j][0] += e * xa;
        }
      }
    } else {
      for (int it = 0; it < NIT; it++) {
        const int k0 = it * 256 + int(lane) * 8;
        const int g = k0 / 64;
        float xv[R][8];
        float xs[R];
        float xa[R];
        for (int j = 0; j < R; j++) {
          xs[j] = 0; xa[j] = 0;
          for (int t = 0; t < 8; t++) {
            float v = static_cast<float>(x[j * H + k0 + t]);
            xv[j][t] = v; xs[j] += v; xa[j] += metal::abs(v);
          }
          l1[j] += xa[j];
        }
        for (int m = 0; m < TM; m++) {
          const int row = min(base + m, V - 1);
          const uint2 q = *((const device uint2*)(wq + size_t(row) * (H / 4) + k0 / 4));
          const float s = static_cast<float>(sc[row * G + g]);
          const float b = static_cast<float>(bi[row * G + g]);
          const float e = static_cast<float>(err[row * G + g]);
          float qf[8];
          for (int t = 0; t < 4; t++) { qf[t] = float((q.x >> (8 * t)) & 0xffu); qf[4 + t] = float((q.y >> (8 * t)) & 0xffu); }
          for (int j = 0; j < R; j++) {
            float d = 0;
            for (int t = 0; t < 8; t++) d += qf[t] * xv[j][t];
            acc[j][m] += s * d + b * xs[j];
            bnd[j][m] += e * xa[j];
          }
        }
      }
    }
    float lmax[R];
    for (int j = 0; j < R; j++) {
      const float tl1 = simd_sum(l1[j]);
      lmax[j] = -INFINITY;
      for (int m = 0; m < TM; m++) {
        const float a = simd_sum(acc[j][m]);
        const float B = simd_sum(bnd[j][m]) * (1.0f + 0x1p-14f) + ca[0] * tl1;
        const int row = base + m;
        const bool ok = row < VU;
        const float up = ok ? a + B : -INFINITY;
        const float lo = ok ? a - B : -INFINITY;
        if (lane == 0 && row < V) { upper[j * V + row] = up; }
        lmax[j] = metal::max(lmax[j], lo);
      }
    }
    if (lane == 0) { for (int j = 0; j < R; j++) tmax[sg][j] = lmax[j]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane < R) {
      float mx_ = -INFINITY;
      for (int s2 = 0; s2 < BM; s2++) mx_ = metal::max(mx_, tmax[s2][lane]);
      tgmax[lane * NTG + tg] = mx_;
    }
