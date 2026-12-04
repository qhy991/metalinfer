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
    const int b = prow / R;
    const int jcol = sg * (SN * TN) + thrN * TN;
    const int out_col = half_ * HH + jcol;
    const device bfloat* matp = mat + size_t(b) * K * N + out_col;
    const device float* vecp = vec + size_t(prow) * K;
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
    if (half_ == 1 && thrM == 0) {
      for (int tn = 0; tn < TN; tn++) {
        partner[lcol + tn] = result[tn];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (half_ == 0 && thrM == 0) {
#pragma clang fp contract(off)
      const int L = int(x_shape[2]);
      const int ri = prow - b * R;
      const int bi = ri / L;
      const int li = ri - bi * L;
      for (int tn = 0; tn < TN; tn++) {
        const int ji = jcol + tn;
        const float gain = metal::precise::tanh(result[tn]);
        const float forget = metal::precise::tanh(partner[lcol + tn]);
        const float xv = x[b * int(x_strides[0]) + bi * int(x_strides[1]) + li * int(x_strides[2]) + ji * int(x_strides[3])];
        const float mv = msg[b * int(msg_strides[0]) + bi * int(msg_strides[1]) + li * int(msg_strides[2]) + ji * int(msg_strides[3])];
        const float a = 1.0f - forget;
        const float bx = a * xv;
        const float c = gain * mv;
        out[size_t(prow) * HH + ji] = bx + c;
      }
    }
