    constexpr int SM = 8;
    constexpr int SN = 4;
    constexpr int TM = 4;
    constexpr int blockM = SM * TM;
    constexpr int n_iter = K / blockM;
    threadgroup float partner[SGS * SN * TN];
    const uint simd_lid = thread_index_in_simdgroup;
    const int thrM = int(simd_lid) / SN;
    const int thrN = int(simd_lid) % SN;
    const int sgi = int(simdgroup_index_in_threadgroup);
    const int half_ = sgi / SGS;
    const int lsg = sgi - half_ * SGS;
    const int sg = int(threadgroup_position_in_grid.x) * SGS + lsg;
    const int prow = int(threadgroup_position_in_grid.y);
    const int lcol = lsg * (SN * TN) + thrN * TN;
    const int p = prow / R;
    const int r_ = prow - p * R;
    const int b = 2 * p + half_;
    const int out_col = sg * (SN * TN) + thrN * TN;
        const device uint4* pp = (const device uint4*)(mat) + (size_t(b) * (N / 4) + sg) * (K / 64) * 32 + simd_lid;
    const device float* vecp = vec + size_t(b * R + r_) * K;
    thread float result[TN];
    for (int tn = 0; tn < TN; tn++) {
      result[tn] = 0;
    }
    constexpr int NJ = n_iter / 2;
    for (int j0 = 0; j0 < NJ; j0 += U) {
      thread uint4 wv[U];
      thread float vc[U][8];
      for (int u = 0; u < U; u++) {
        wv[u] = pp[(j0 + u) * 32];
        for (int v = 0; v < 8; v++) {
          vc[u][v] = vecp[thrM * TM + (2 * (j0 + u) + v / 4) * blockM + (v % 4)];
        }
      }
      for (int u = 0; u < U; u++) {
        for (int v = 0; v < 8; v++) {
          const uint wd = wv[u][v / 2];
          thread float inter[TN];
          inter[0] = (v % 2 == 0) ? as_type<float>(wd << 16) : as_type<float>(wd & 0xFFFF0000u);
          for (int tn = 0; tn < TN; tn++) {
            result[tn] += vc[u][v] * inter[tn];
          }
        }
      }
    }
    for (int tn = 0; tn < TN; tn++) {
      for (ushort sm = (SM / 2); sm >= 1; sm >>= 1) {
        result[tn] += simd_shuffle_down(result[tn], SN * sm);
      }
    }
    if (half_ == 1 && thrM == 0) {
      for (int tn = 0; tn < TN; tn++) {
        partner[lcol + tn] = result[tn];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (half_ == 0 && thrM == 0) {
      device float* outp = out + size_t(prow) * N + out_col;
      for (int tn = 0; tn < TN; tn++) {
        float s = 0.0f;
        s = s + result[tn];
        s = s + partner[lcol + tn];
        outp[tn] = static_cast<float>(static_cast<bfloat>(s));
      }
    }
