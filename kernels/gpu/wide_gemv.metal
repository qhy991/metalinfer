    constexpr int KL = 32;
    constexpr int UNR = 8;
    constexpr int n_v4 = K / 4;
    constexpr int n_main = n_v4 - n_v4 % (KL * UNR);
    const int k_lane = int(thread_index_in_simdgroup);
    const int row0 = (int(threadgroup_position_in_grid.x) * SGS
                      + int(simdgroup_index_in_threadgroup)) * RPS;
    const device vec<T, 4>* x4 = (const device vec<T, 4>*)xv;
    const device vec<T, 4>* w4[RPS];
    for (int r = 0; r < RPS; r++) {
      const int row = min(row0 + r, N - 1);
      w4[r] = (const device vec<T, 4>*)(mat + size_t(row) * K);
    }
    float result[RPS][V];
    for (int r = 0; r < RPS; r++) {
      for (int v = 0; v < V; v++) {
        result[r][v] = 0;
      }
    }
    for (int base = 0; base < n_main; base += KL * UNR) {
      vec<float, 4> wf[RPS][UNR];
      for (int r = 0; r < RPS; r++) {
        for (int i = 0; i < UNR; i++) {
          wf[r][i] = vec<float, 4>(w4[r][base + i * KL + k_lane]);
        }
      }
      for (int v = 0; v < V; v++) {
        float acc[RPS];
        for (int r = 0; r < RPS; r++) {
          acc[r] = 0;
        }
        for (int i = 0; i < UNR; i++) {
          const vec<float, 4> xf = vec<float, 4>(x4[v * n_v4 + base + i * KL + k_lane]);
          for (int r = 0; r < RPS; r++) {
            acc[r] += dot(wf[r][i], xf);
          }
        }
        for (int r = 0; r < RPS; r++) {
          result[r][v] += acc[r];
        }
      }
    }
    for (int idx = n_main + k_lane; idx < n_v4; idx += KL) {
      vec<float, 4> wf[RPS];
      for (int r = 0; r < RPS; r++) {
        wf[r] = vec<float, 4>(w4[r][idx]);
      }
      for (int v = 0; v < V; v++) {
        const vec<float, 4> xf = vec<float, 4>(x4[v * n_v4 + idx]);
        for (int r = 0; r < RPS; r++) {
          result[r][v] += dot(wf[r], xf);
        }
      }
    }
    for (int r = 0; r < RPS; r++) {
      for (int v = 0; v < V; v++) {
        for (ushort off = KL / 2; off >= 1; off >>= 1) {
          result[r][v] += simd_shuffle_down(result[r][v], off);
        }
      }
    }
    if (k_lane == 0) {
      for (int r = 0; r < RPS; r++) {
        if (row0 + r < N) {
          for (int v = 0; v < V; v++) {
            out[size_t(v) * N + row0 + r] = static_cast<T>(result[r][v]);
          }
        }
      }
    }
