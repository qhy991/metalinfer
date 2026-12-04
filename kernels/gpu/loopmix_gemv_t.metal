    constexpr int SM = 8;
    constexpr int SN = 4;
    constexpr int TM = 4;
    constexpr int blockM = SM * TM;
    constexpr int n_iter = K / blockM;
    const uint simd_lid = thread_index_in_simdgroup;
    const int thrM = int(simd_lid) / SN;
    const int thrN = int(simd_lid) % SN;
    const int sg = int(threadgroup_position_in_grid.x) * SGS + int(simdgroup_index_in_threadgroup);
    const int row = int(threadgroup_position_in_grid.y);
    const int b = row / R;
    const int out_col = sg * (SN * TN) + thrN * TN;
    const device bfloat* matp = mat + size_t(b) * K * N + out_col;
    const device float* vecp = vec + size_t(row) * K;
    device float* outp = out + size_t(row) * N + out_col;

    thread float result[TN];
    for (int tn = 0; tn < TN; tn++) {
      result[tn] = 0;
    }
    int bm = thrM * TM;
    for (int i0 = 0; i0 < n_iter; i0 += U) {
      thread bfloat w[U][TM][TN];
      thread float vc[U][TM];
      for (int u = 0; u < U; u++) {
        for (int tm = 0; tm < TM; tm++) {
          const device bfloat* src = matp + size_t(bm + u * blockM + tm) * N;
          for (int tn = 0; tn < TN; tn++) {
            w[u][tm][tn] = src[tn];
          }
          vc[u][tm] = vecp[bm + u * blockM + tm];
        }
      }
      for (int u = 0; u < U; u++) {
        for (int tm = 0; tm < TM; tm++) {
          thread float inter[TN];
          for (int tn = 0; tn < TN; tn++) {
            inter[tn] = static_cast<float>(w[u][tm][tn]);
          }
          for (int tn = 0; tn < TN; tn++) {
            result[tn] += vc[u][tm] * inter[tn];
          }
        }
      }
      bm += U * blockM;
    }
    for (int tn = 0; tn < TN; tn++) {
      for (ushort sm = (SM / 2); sm >= 1; sm >>= 1) {
        result[tn] += simd_shuffle_down(result[tn], SN * sm);
      }
    }
    if (thrM == 0) {
      for (int tn = 0; tn < TN; tn++) {
        outp[tn] = result[tn];
      }
    }
