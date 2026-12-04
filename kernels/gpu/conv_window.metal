    const uint c = thread_position_in_grid.x;
    const uint r = thread_position_in_grid.y;
    if (c >= C) return;
    const uint o = r * C + c;
    if (r == 0) {
      out[o] = s0[c];
    } else if (r == 1) {
      out[o] = s1[c];
    } else if (r == 2) {
      out[o] = s2[c];
    } else {
      const int l = int(r) - 3;
      out[o] = static_cast<float>(x[l * int(x_strides[1]) + int(c) * int(x_strides[2])]);
    }
