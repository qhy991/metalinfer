    const uint c = thread_position_in_grid.x;
    const uint t = thread_position_in_grid.y;
    if (c >= C) return;
    const int L = int(x_shape[1]);
    const int ci = int(c);
    const int ti = int(t);
    const int xr = int(x_strides[1]);
    const int xc = int(x_strides[2]);
    const int sr = int(state_strides[1]);
    const int sc = int(state_strides[2]);
    const int wr = int(w_strides[0]);
    const int wc = int(w_strides[1]);
    float xv[K];
    for (int j = 0; j < K; j++) {
      const int r = ti + j;
      xv[j] = r < K - 1 ? static_cast<float>(state[r * sr + ci * sc])
                        : static_cast<float>(x[(r - (K - 1)) * xr + ci * xc]);
    }
    float acc = static_cast<float>(w[ci * wr]) * xv[0];
    for (int j = 1; j < K; j++) {
      const float p = static_cast<float>(w[ci * wr + j * wc]) * xv[j];
      acc = acc + p;
    }
    float o = static_cast<float>(static_cast<TW>(acc));
    o = o + xv[K - 1];
    o = o * scale[0];
    out[size_t(ti) * C + c] = static_cast<TO>(o);
    if (ti >= L - (K - 1)) {
      nstate[size_t(ti - (L - (K - 1))) * C + c] = xv[K - 1];
    }
