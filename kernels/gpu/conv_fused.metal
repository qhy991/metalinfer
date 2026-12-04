    const uint c = thread_position_in_grid.x;
    const uint t = thread_position_in_grid.y;
    if (c >= C) return;
    const int ci = int(c);
    const int ti = int(t);
    const int L = int(x_shape[1]);
    const int xr = int(x_strides[1]);
    const int xc = int(x_strides[2]);
    float xv[K];
    for (int j = 0; j < K; j++) {
      const int r = ti + j;
      xv[j] = r == 0 ? s0[ci] : (r == 1 ? s1[ci] : (r == 2 ? s2[ci]
            : static_cast<float>(x[(r - (K - 1)) * xr + ci * xc])));
    }
    if (ti == 0) {
      xp[ci] = s0[ci];
      xp[C + ci] = s1[ci];
      xp[2 * C + ci] = s2[ci];
    }
    xp[size_t(ti + K - 1) * C + ci] = xv[K - 1];
#if DYN
    const int head = ci / D;
    const int dr = int(dyn_strides[1]);
    const int dc = int(dyn_strides[2]);
    const int wr = int(w_strides[0]);
    const int wc = int(w_strides[1]);
    const int db = ti * dr + head * K * dc;
    float acc = 0.0f;
    for (int lag = 0; lag < K; lag++) {
      const float tap = static_cast<float>(w[lag * wr + ci * wc])
                      + static_cast<float>(dyn[db + lag * dc]);
      const float term = xv[K - 1 - lag] * tap;
      acc = lag == 0 ? term : acc + term;
    }
    float o = acc + xv[K - 1];
    o = o * scale[0];
#else
    const int wr = int(w_strides[0]);
    const int wc = int(w_strides[1]);
    float acc = static_cast<float>(w[ci * wr]) * xv[0];
    for (int j = 1; j < K; j++) {
      const float p = static_cast<float>(w[ci * wr + j * wc]) * xv[j];
      acc = acc + p;
    }
    float o = static_cast<float>(static_cast<TW>(acc));
    o = o + xv[K - 1];
    o = o * scale[0];
#endif
    const TO ob = static_cast<TO>(o);
    const size_t oi = size_t(ti) * C + c;
#if MODE == 0
    out[oi] = ob;
#elif MODE == 1
    if (BOUNDARY) {
      out[oi] = static_cast<float>(ob);
    } else {
      const float hv = static_cast<float>(h[ti * int(h_strides[1]) + ci * int(h_strides[2])]);
      const float av = static_cast<float>(ob);
      out[oi] = hv + av;
    }
#else
    const float mv = static_cast<float>(ob);
    const float rv = res[oi];
    out[oi] = static_cast<TH>(rv + mv);
#endif
